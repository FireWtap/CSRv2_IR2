"""Compare both native CSR multiplication orientations on one 1M-row block."""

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


def orientation_cases(
    queries: torch.Tensor, chunks: list[torch.Tensor], result: dict, destination: Path,
) -> None:
    """Save paired native scoring times, resource failures and untimed score checks."""
    documents = int32_csr(e7.join_csr_rows(chunks))  # [documents, features].
    chunks.clear()
    transposed = int32_csr(documents.transpose(0, 1).to_sparse_csr())
    methods = ("query_major", "document_major")
    selected_ids = torch.linspace(0, documents.shape[0] - 1, 64, device=queries.device).long()
    selected_docs = select_csr_rows(documents, selected_ids).to_dense()
    result.update(
        documents=documents.shape[0], features=documents.shape[1], k=64,
        search_blocks=1, query_batch_size=512, warmup_batches=3, measured_batches=15,
        index_dtype="int32", checks=[], samples=[],
        operations={"query_major": "torch.sparse.mm(Q_csr, Dt_csr)",
                    "document_major": "torch.sparse.mm(D_csr, Qt_csr)"},
        timer="synchronized wall clock, multiplication and output allocation only",
    )

    # Check all documents for four real queries, then an all-zero query batch.
    # Conversions and comparisons run outside every scoring timer.
    for start in (0, 3072, None):
        batch = queries.new_zeros((4, queries.shape[1])) if start is None else query_batch(queries, start, 4)
        q = int32_csr(batch.to_sparse_csr())
        qt = int32_csr(batch.transpose(0, 1).to_sparse_csr())
        expected = torch.sparse.mm(documents, batch.T.contiguous())
        for name in methods:
            actual = torch.sparse.mm(q, transposed) if name == "query_major" else torch.sparse.mm(documents, qt)
            actual = actual.to_dense()
            if name == "query_major":
                actual = actual.T
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            result["checks"].append(dict(method=name, query_start=start,
                                         documents=documents.shape[0], queries=4))
            del actual
        del expected, q, qt

    verified = set()
    for index, start in enumerate((0, 2048, 3072, *range(0, len(queries), 512))):
        batch = query_batch(queries, start)
        q = int32_csr(batch.to_sparse_csr())  # [512, features].
        qt = int32_csr(batch.transpose(0, 1).to_sparse_csr())  # [features, 512].
        products = int(transposed.crow_indices().diff().long()[q.col_indices().long()].sum())
        order = methods if index % 2 == 0 else methods[::-1]
        stored_counts = []
        for name in order:
            held = []

            def score() -> torch.Tensor:
                """Run one native product and retain the first success for an untimed check."""
                scores = torch.sparse.mm(q, transposed) if name == "query_major" else torch.sparse.mm(documents, qt)
                if name not in verified:
                    held.append(scores)
                return scores

            record = timed_score(score)
            result["samples"].append(dict(method=name, query_start=start, warmup=index < 3,
                                           matching_products=products, **record))
            if held:
                scores = held.pop()
                expected = selected_docs @ batch.T
                if name == "document_major":
                    actual = select_csr_rows(scores, selected_ids).to_dense()
                else:
                    actual = scores.to_dense()[:, selected_ids].T
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
                result["checks"].append(dict(method=name, query_start=start, documents=64, queries=512))
                verified.add(name)
                del scores, actual, expected
            if "stored_scores" in record:
                stored_counts.append(record["stored_scores"])
            print(f"{name} start={start} {record}", flush=True)
            # Preserve completed measurements even if a later CUDA call fails.
            e7.write_json(destination, result)
        if len(stored_counts) == 2 and stored_counts[0] != stored_counts[1]:
            raise AssertionError("The two orientations stored different numbers of scores")
    result["complete"] = True
    result["all_batches_succeeded"] = all("error" not in sample for sample in result["samples"])


@torch.inference_mode()
def main() -> None:
    """Load the unchanged cached E7 workload and save the one-block diagnostic."""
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
    destination = e7.RESULTS / "E7" / "retrieval8_1m_spgemm_orientation" / "diagnostic.json"
    try:
        queries, chunks = e7.representation(
            vectors, "csrv2", 64, sae, 16_384, torch.device("cuda"), indices,
        )
        if len(queries) != 7_344:
            raise ValueError("Unexpected query count")
        orientation_cases(queries, chunks, result, destination)
    finally:
        e7.write_json(destination, result)
        print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
