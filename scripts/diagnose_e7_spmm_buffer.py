"""Pair native sparse-dense scoring with an FP32 output buffer reused by addmm."""

import argparse
import hashlib
import logging
from pathlib import Path

import torch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from csrv2_repro import e7_profiling as e7
from diagnose_e7_sparse import int32_csr, query_batch
from diagnose_e7_sparse_duplicates import select_csr_rows
from diagnose_e7_sparse_overlap import timed_score


def buffer_cases(queries: torch.Tensor, docs: list[torch.Tensor]) -> dict:
    """Compare the same CSR product with native allocation and reusable output."""
    corpus = int32_csr(e7.join_csr_rows(docs))  # [1M, features].
    docs.clear()
    shape = (corpus.shape[0], 512)
    output = queries.new_zeros(shape)  # Allocate once before timing.

    def score(method: str, columns: torch.Tensor) -> torch.Tensor:
        """Produce [documents, 512] scores using the already prepared operands."""
        if method == "native":
            return torch.sparse.mm(corpus, columns)
        return torch.addmm(output, corpus, columns, beta=0, out=output)

    # Recheck all 512 query columns at 64 spread-out documents against dense
    # multiplication. A final zero batch detects scores left from earlier calls.
    document_ids = torch.linspace(0, corpus.shape[0] - 1, 64, device=queries.device).long()
    selected = select_csr_rows(corpus, document_ids).to_dense()
    checks = []
    for start in (0, 3072, None):
        batch = queries.new_zeros((512, queries.shape[1])) if start is None else query_batch(queries, start)
        columns = batch.T.contiguous()
        expected = selected @ columns
        for method in ("native", "reuse"):
            actual = score(method, columns)
            torch.testing.assert_close(actual[document_ids], expected, atol=1e-6, rtol=1e-5)
            checks.append(dict(query_start=start, method=method, documents=len(document_ids), queries=512))
            del actual
    del selected, expected
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    samples = []
    starts = (0, 2048, 3072, *range(0, len(queries), 512))
    for index, start in enumerate(starts):
        columns = query_batch(queries, start).T.contiguous()
        methods = ("native", "reuse") if index % 2 == 0 else ("reuse", "native")
        for method in methods:
            record = timed_score(lambda: score(method, columns))
            samples.append(dict(method=method, query_start=start, warmup=index < 3, **record))

    # Measure each method's total peak independently. The paired timing loop
    # keeps the reusable buffer resident during both methods.
    del output
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    columns = query_batch(queries, 0).T.contiguous()
    native_memory = timed_score(lambda: torch.sparse.mm(corpus, columns))
    torch.cuda.empty_cache()
    common_inputs = torch.cuda.memory_allocated()
    output = queries.new_zeros(shape)
    reuse_memory = timed_score(lambda: score("reuse", columns))
    return dict(
        search_blocks=1, documents=shape[0], query_batch_size=shape[1],
        output_bytes=output.numel() * output.element_size(),
        checks=checks, samples=samples,
        isolated_memory=dict(common_input_bytes=common_inputs,
                             native=native_memory, reuse=reuse_memory),
    )


@torch.inference_mode()
def main() -> None:
    """Load the cached E7 workload and save paired measurements after each width."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    cfg = e7.load_config(parser.parse_args().config)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible A100 40 GB")
    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30:
        raise RuntimeError("This diagnostic requires one A100 40 GB")
    torch.set_float32_matmul_precision("highest")
    rows = e7.load_rows(cfg)
    vectors, _ = e7.load_cached(cfg, rows, e7.upstream_prompts(), Path(cfg["cache_root"]))
    _, indices, _ = next(e7.search_corpora(cfg, rows))
    if len(indices) != 1_000_000:
        raise ValueError("Expected the existing 1M-row corpus")
    spec = cfg["csrv2"]
    sae = SparseAutoEncoder.load(
        spec["model"], subfolder="3_SparseAutoEncoder", revision=spec["revision"],
    ).to(device="cuda", dtype=torch.float32).eval()
    result = dict(
        provenance=e7.provenance(cfg), cuda=torch.version.cuda,
        manifest_sha256=hashlib.sha256(Path(cfg["manifest"]).read_bytes()).hexdigest(),
        corpus_indices_sha256=hashlib.sha256(indices.astype("<i8", copy=False)).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fp32_matmul_precision=torch.get_float32_matmul_precision(),
        complete=False, widths=[],
    )
    output = e7.RESULTS / "E7" / "retrieval8_1m_spmm_buffer" / "diagnostic.json"
    try:
        for width in (2, 16, 64):
            queries, docs = e7.representation(
                vectors, "csrv2", width, sae, 16_384, torch.device("cuda"), indices,
            )
            if len(queries) != 7_344:
                raise ValueError("Unexpected query count")
            print(f"spmm buffer k={width}", flush=True)
            result["widths"].append(dict(k=width, **buffer_cases(queries, docs)))
            e7.write_json(output, result)
            del queries, docs
        result["complete"] = True
    finally:
        e7.write_json(output, result)
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
