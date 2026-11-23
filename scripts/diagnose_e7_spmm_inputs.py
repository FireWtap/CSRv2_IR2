"""Hold FP32 sparse-dense scoring fixed while varying active feature positions."""

import argparse
import hashlib
import logging
from pathlib import Path

import torch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from csrv2_repro import e7_profiling as e7
from diagnose_e7_sparse import int32_csr
from diagnose_e7_sparse_duplicates import select_csr_rows
from diagnose_e7_sparse_overlap import timed_score


def change_support(
    matrix: torch.Tensor, features: int, mode: str, generator: torch.Generator,
) -> torch.Tensor:
    """Preserve each row's weights and nnz while changing unique column indices."""
    pointers = matrix.crow_indices()
    columns = matrix.col_indices()
    if int((pointers[1:] - pointers[:-1]).max()) > 64:
        raise ValueError("Input has more than 64 nonzero features per row")
    if mode != "real":
        columns = torch.empty_like(columns)
        slots = torch.arange(64, device=matrix.device)
        for start in range(0, matrix.shape[0], 16_384):
            stop = min(start + 16_384, matrix.shape[0])
            counts = pointers[start + 1:stop + 1] - pointers[start:stop]
            keep = slots[None, :] < counts[:, None]
            if mode == "hot":
                chosen = slots.expand(stop - start, -1)
            else:
                # Rejection sampling gives unique uniform supports. Replacing
                # whole invalid rows avoids bias toward smaller feature IDs.
                chosen = torch.randint(features, keep.shape, device=matrix.device,
                                       generator=generator)
                chosen = chosen.masked_fill(~keep, features).sort(dim=1).values
                invalid = ((chosen[:, 1:] == chosen[:, :-1]) & keep[:, 1:]).any(dim=1)
                while invalid.any():
                    trial = torch.randint(features, (int(invalid.sum()), 64),
                                          device=matrix.device, generator=generator)
                    chosen[invalid] = trial.masked_fill(~keep[invalid], features).sort(dim=1).values
                    invalid = ((chosen[:, 1:] == chosen[:, :-1]) & keep[:, 1:]).any(dim=1)
            first, last = int(pointers[start]), int(pointers[stop])
            columns[first:last] = chosen[keep].to(columns.dtype)
    return torch.sparse_csr_tensor(
        pointers, columns, matrix.values(), size=(matrix.shape[0], features),
        check_invariants=True,
    )


def input_cases(queries: torch.Tensor, docs: list[torch.Tensor]) -> dict:
    """Pair four support distributions with one reused output and fixed queries."""
    corpus = int32_csr(e7.join_csr_rows(docs))
    docs.clear()
    queries = int32_csr(queries.to_sparse_csr())
    generator = torch.Generator(device=queries.device).manual_seed(42)
    cases = {"real": (corpus, queries)}
    for name, mode in (("extended", "real"), ("uniform", "uniform"), ("hot", "hot")):
        cases[name] = (
            change_support(corpus, 16_384, mode, generator),
            change_support(queries, 16_384, mode, generator),
        )
    document_ids = torch.linspace(0, corpus.shape[0] - 1, 64, device=corpus.device).long()
    selected = {name: select_csr_rows(pair[0], document_ids).to_dense() for name, pair in cases.items()}
    frequencies = {name: pair[0].col_indices().long().bincount(minlength=pair[0].shape[1])
                   for name, pair in cases.items()}
    output = corpus.values().new_zeros((corpus.shape[0], 512))
    checks, samples = [], []

    for index, start in enumerate((0, 2048, 3072, *range(0, queries.shape[0], 512))):
        row_ids = (torch.arange(512, device=queries.device) + start) % queries.shape[0]
        columns, products = {}, {}
        for name, (document, query) in cases.items():
            sparse_batch = select_csr_rows(query, row_ids)
            # Prepare [features, 512] contiguously outside every scoring timer.
            columns[name] = sparse_batch.to_dense().T.contiguous()
            counts = frequencies[name]
            products[name] = int(counts[sparse_batch.col_indices().long()].sum())
        if index == 0:
            real_reference = selected["real"] @ columns["real"]
            for name, (document, _) in cases.items():
                torch.addmm(output, document, columns[name], beta=0, out=output)
                expected = selected[name] @ columns[name]
                torch.testing.assert_close(output[document_ids], expected, atol=1e-6, rtol=1e-5)
                if name == "extended":
                    torch.testing.assert_close(expected, real_reference, atol=1e-6, rtol=1e-5)
                checks.append(dict(case=name, documents=64, queries=512))
            del real_reference, expected
            selected.clear()
        names = tuple(cases)
        shift = index % len(names)
        for name in names[shift:] + names[:shift]:
            document = cases[name][0]
            record = timed_score(
                lambda: torch.addmm(output, document, columns[name], beta=0, out=output)
            )
            samples.append(dict(case=name, query_start=start, warmup=index < 3,
                                matching_products=products[name], **record))
    return dict(
        documents=corpus.shape[0], query_batch_size=512, k=64, search_blocks=1,
        seed=42, hot_features=64, checks=checks, samples=samples,
        scoring_operation="torch.addmm(output, corpus_csr, query_columns, beta=0, out=output)",
        output_bytes=output.numel() * output.element_size(),
        cases={name: dict(features=d.shape[1], document_nnz=d._nnz(), query_nnz=q._nnz(),
                          document_weights_shared=d.values().data_ptr() == corpus.values().data_ptr(),
                          query_weights_shared=q.values().data_ptr() == queries.values().data_ptr())
               for name, (d, q) in cases.items()},
    )


@torch.inference_mode()
def main() -> None:
    """Load the saved 1M workload and write the controlled input diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    cfg = e7.load_config(parser.parse_args().config)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one A100 40 GB")
    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30:
        raise RuntimeError("This diagnostic requires one A100 40 GB")
    torch.set_float32_matmul_precision("highest")
    rows = e7.load_rows(cfg)
    vectors, _ = e7.load_cached(cfg, rows, e7.upstream_prompts(), Path(cfg["cache_root"]))
    _, indices, _ = next(e7.search_corpora(cfg, rows))
    if len(indices) != 1_000_000:
        raise ValueError("Expected the saved 1M-row corpus")
    spec = cfg["csrv2"]
    sae = SparseAutoEncoder.load(
        spec["model"], subfolder="3_SparseAutoEncoder", revision=spec["revision"],
    ).to(device="cuda", dtype=torch.float32).eval()
    result = dict(
        provenance=e7.provenance(cfg), cuda=torch.version.cuda, complete=False,
        manifest_sha256=hashlib.sha256(Path(cfg["manifest"]).read_bytes()).hexdigest(),
        corpus_indices_sha256=hashlib.sha256(indices.astype("<i8", copy=False)).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fp32_matmul_precision=torch.get_float32_matmul_precision(),
    )
    destination = e7.RESULTS / "E7" / "retrieval8_1m_spmm_inputs" / "diagnostic.json"
    try:
        queries, docs = e7.representation(
            vectors, "csrv2", 64, sae, 16_384, torch.device("cuda"), indices,
        )
        if len(queries) != 7_344:
            raise ValueError("Unexpected query count")
        result.update(input_cases(queries, docs))
        result["complete"] = all("error" not in sample for sample in result["samples"])
    finally:
        e7.write_json(destination, result)
        print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
