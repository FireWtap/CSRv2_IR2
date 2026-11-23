"""Paired scoring and one-block memory diagnostics for the E7 cached workload."""

import argparse
import hashlib
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import torch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from csrv2_repro import e7_profiling as e7


def int32_csr(tensor: torch.Tensor) -> torch.Tensor:
    """Keep FP32 values and prepare the index arrays expected by cuSPARSE."""
    return torch.sparse_csr_tensor(
        tensor.crow_indices().int(), tensor.col_indices().int(),
        tensor.values(), size=tensor.shape,
    )


def query_batch(queries: torch.Tensor, start: int, size: int = 512) -> torch.Tensor:
    """Take the specified query slice, wrapping through the recorded order."""
    indices = (torch.arange(size, device=queries.device) + start) % len(queries)
    return queries[indices]


def scoring_cases(queries: torch.Tensor, docs: list[torch.Tensor]) -> list[dict]:
    """Time three scorers over identical 512-query batches and all document blocks."""
    features = [block.transpose(0, 1).to_sparse_csr() for block in docs]
    features32 = [int32_csr(block) for block in features]
    variants = ("csr64", "csr32", "dense_output")

    def score(name: str, index: int, batch: torch.Tensor, sparse: torch.Tensor,
              sparse32: torch.Tensor) -> torch.Tensor:
        """Return native scores in [B,C] for CSR paths or [C,B] for dense output."""
        if name == "dense_output":
            return torch.sparse.mm(docs[index], batch.T)
        if name == "csr32":
            return torch.sparse.mm(sparse32, features32[index])
        return torch.sparse.mm(sparse, features[index])

    # Compare all scores for sampled queries across the entire corpus. Also
    # exercise native kernels with 512 queries on the first and partial last block.
    for size, indices in ((8, range(len(docs))), (512, (0, len(docs) - 1))):
        probe = query_batch(queries, 3072, size)
        sparse = probe.to_sparse_csr()
        sparse32 = int32_csr(sparse)
        for index in indices:
            expected = score("dense_output", index, probe, sparse, sparse32).T
            base = score("csr64", index, probe, sparse, sparse32).to_dense()
            candidate = score("csr32", index, probe, sparse, sparse32).to_dense()
            torch.testing.assert_close(base, expected, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(candidate, base, atol=1e-6, rtol=1e-5)
    del expected, base, candidate

    samples = {name: [] for name in variants}
    peaks = {name: [] for name in variants}
    for index in range(33):
        start_row = (index * 512) % len(queries)
        batch = query_batch(queries, start_row)
        sparse = batch.to_sparse_csr()
        sparse32 = int32_csr(sparse)
        # Rotate variants so each sees each position equally often.
        offset = index % len(variants)
        for name in variants[offset:] + variants[:offset]:
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for block_index in range(len(docs)):
                scores = score(name, block_index, batch, sparse, sparse32)
                del scores
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            if index >= 3:
                samples[name].append(elapsed)
                peaks[name].append(torch.cuda.max_memory_allocated() - before)
    return [
        dict(
            variant=name, samples_ms_per_batch=samples[name],
            peak_extra_pytorch_bytes=max(peaks[name]),
            output_layout="document_major_dense" if name == "dense_output" else "query_major_csr",
        )
        for name in variants
    ]


def single_block(queries: torch.Tensor, docs: list[torch.Tensor], variant: str,
                 result: dict) -> None:
    """Measure the two direct cuSPARSE algorithms in fresh processes."""
    from diagnose_e7_sparse_cuda import SpGemm, SpGemmError

    starts = (0, 3072, 7168)
    reference_queries = torch.cat([query_batch(queries, start, 4) for start in starts])
    reference = torch.cat([e7.score_block(block, reference_queries) for block in docs]).T
    corpus = int32_csr(e7.join_csr_rows(docs).transpose(0, 1).to_sparse_csr())
    docs.clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    with SpGemm(variant) as multiply:
        for index, start in enumerate(starts):
            batch = int32_csr(query_batch(queries, start).to_sparse_csr())
            attempt = dict(query_start=start, stage="scoring", workspace_bytes={})
            result["batches"].append(attempt)
            torch.cuda.synchronize()
            attempt["free_before_bytes"], attempt["device_bytes"] = torch.cuda.mem_get_info()
            torch.cuda.reset_peak_memory_stats()
            try:
                begin = time.perf_counter()
                scores = multiply(batch, corpus, attempt["workspace_bytes"])
                torch.cuda.synchronize()
                scored = time.perf_counter()
                attempt["scoring_ms"] = 1000 * (scored - begin)
                attempt["stored_scores"] = scores.values().numel()
                attempt["stage"] = "selection"
                top, ids = e7.padded_row_topk(scores, 10)
                torch.cuda.synchronize()
                attempt["search_ms"] = 1000 * (time.perf_counter() - begin)
                attempt["stage"] = "verification"
                expected = reference[4 * index:4 * (index + 1)]
                sample_ids = ids[:, :4].T
                expected_top = expected.topk(10, dim=1).values
                torch.testing.assert_close(top[:, :4].T, expected_top, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(expected.gather(1, sample_ids), expected_top,
                                           atol=1e-6, rtol=1e-5)
                if (ids.sort(dim=0).values.diff(dim=0) == 0).any():
                    raise AssertionError("Repeated document row in top-10")
                attempt["stage"] = "passed"
            except (torch.OutOfMemoryError, SpGemmError) as error:
                if isinstance(error, SpGemmError) and error.status not in (2, 11):
                    raise
                attempt["error"] = str(error)
                return
            finally:
                attempt["peak_pytorch_bytes"] = torch.cuda.max_memory_allocated()
            del batch, scores, top, ids


def orientation_search(
    score_blocks: Callable[[], Iterator[torch.Tensor]],
    reversed_product: bool,
    top_n: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select exact top-k after arranging scores as [queries, documents]."""
    candidates, ids = [], []
    offset = 0
    for scores in score_blocks():
        if reversed_product:
            scores = scores.transpose(0, 1).to_sparse_csr()
        best, local_ids = e7.padded_row_topk(scores, top_n)
        candidates.append(best)
        ids.append(local_ids + offset)
        offset += scores.shape[1]
        del scores
    values, positions = torch.cat(candidates).topk(min(top_n, offset), dim=0)
    return values, torch.cat(ids).gather(0, positions)


def orientation_cases(queries: torch.Tensor, docs: list[torch.Tensor]) -> dict:
    """Pair CSR multiplication orientations with and without result selection."""
    from diagnose_e7_sparse_cuda import SpGemm

    docs32 = [int32_csr(block) for block in docs]
    features = [int32_csr(block.transpose(0, 1).to_sparse_csr()) for block in docs]
    variants = ("query_major", "document_major")
    batches = []
    with SpGemm("default") as multiply:
        def score_blocks(batch: torch.Tensor, query_csr: torch.Tensor, query_transposed: torch.Tensor,
                         reversed_product: bool, workspace: list[dict]) -> Iterator[torch.Tensor]:
            """Yield scores one block at a time using preconverted int32 operands."""
            for document, feature in zip(docs32, features):
                buffers = {}
                workspace.append(buffers)
                if reversed_product:
                    yield multiply(document, query_transposed, buffers)
                else:
                    yield multiply(query_csr, feature, buffers)

        for round_index in range(32):
            start_row = (512 * round_index) % len(queries)
            batch = query_batch(queries, start_row)
            query_csr = int32_csr(batch.to_sparse_csr())
            query_transposed = int32_csr(batch.transpose(0, 1).to_sparse_csr())
            sample = dict(query_start=start_row, variants={})
            reference = None
            if round_index == 0:
                reference = torch.cat([e7.score_block(block, batch[:4]) for block in docs])
                expected_top = reference.topk(10, dim=0).values

            order = variants if round_index % 2 == 0 else variants[::-1]
            for name in order:
                workspace = []

                def scores() -> Iterator[torch.Tensor]:
                    """Score the current batch for the current orientation."""
                    return score_blocks(batch, query_csr, query_transposed,
                                        name == "document_major", workspace)

                record = {}
                for mode in ("scoring", "search"):
                    workspace.clear()
                    torch.cuda.synchronize()
                    resident = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    if mode == "scoring":
                        for block_scores in scores():
                            del block_scores
                    else:
                        best, ids = orientation_search(scores, name == "document_major")
                    torch.cuda.synchronize()
                    record[f"{mode}_ms"] = 1000 * (time.perf_counter() - start)
                    record[f"{mode}_extra_peak_bytes"] = torch.cuda.max_memory_allocated() - resident
                    if mode == "scoring":
                        record["max_workspace_bytes"] = max(row["work_estimation"] + row["compute"]
                                                            for row in workspace)
                        record["intermediate_products"] = sum(row["intermediate_products"] for row in workspace)
                    elif reference is not None:
                        torch.testing.assert_close(best[:, :4], expected_top, atol=1e-6, rtol=1e-5)
                        torch.testing.assert_close(reference.gather(0, ids[:, :4]), expected_top,
                                                   atol=1e-6, rtol=1e-5)
                        if (ids.sort(dim=0).values.diff(dim=0) == 0).any():
                            raise AssertionError(f"{name} returned duplicate document rows")
                    if mode == "search":
                        del best, ids
                sample["variants"][name] = record
            if round_index >= 2:
                batches.append(sample)
    return dict(algorithm="cusparse_default", index_dtype="int32",
                corpus_blocks=len(docs), verified_top10=True, batches=batches)


def native_operand_cases(queries: torch.Tensor, docs: list[torch.Tensor]) -> dict:
    """Pair native operand layouts at one block with identical normalized vectors."""
    from diagnose_e7_sparse_overlap import timed_score

    documents = int32_csr(e7.join_csr_rows(docs))
    docs.clear()
    transposed = documents.transpose(0, 1)  # CSC view [features, documents].
    feature_rows = int32_csr(transposed.to_sparse_csr())
    coo_documents = documents.to_sparse_coo().coalesce()
    methods = ("csr_sparse", "csr_dense_view", "csr_dense_contiguous",
               "coo_dense_contiguous", "dense_csc")

    def operands(batch: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Prepare all input layouts before starting any scoring timer."""
        dense_rhs = batch.T.contiguous()  # [features, 512], queries contiguous per feature.
        return {
            "csr_sparse": (int32_csr(batch.to_sparse_csr()), feature_rows),
            "csr_dense_view": (documents, batch.T),
            "csr_dense_contiguous": (documents, dense_rhs),
            "coo_dense_contiguous": (coo_documents, dense_rhs),
            "dense_csc": (batch, transposed),
        }

    def score(name: str, pair: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Run one native matrix multiplication, with output allocation included."""
        if name == "dense_csc":
            return torch.mm(*pair)
        return torch.sparse.mm(*pair)

    checks, samples = [], []
    for start in (0, 3072):
        batch = query_batch(queries, start, 4)
        expected = torch.sparse.mm(documents, batch.T).T
        for name, pair in operands(batch).items():
            actual = score(name, pair)
            if actual.layout != torch.strided:
                actual = actual.to_dense()
            if name not in ("csr_sparse", "dense_csc"):
                actual = actual.T
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            checks.append(dict(query_start=start, method=name, queries=4))
        del actual, expected, pair

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    layout = {}
    starts = (0, 2048, 3072, *range(0, len(queries), 512))
    for index, start in enumerate(starts):
        prepared = operands(query_batch(queries, start))
        if not layout:
            for name, pair in prepared.items():
                layout[name] = [
                    dict(shape=list(t.shape), layout=str(t.layout), dtype=str(t.dtype),
                         stride=list(t.stride()) if t.layout == torch.strided else None,
                         index_dtype=str(t.crow_indices().dtype) if t.layout == torch.sparse_csr else None)
                    for t in pair
                ]
        offset = index % len(methods)
        for name in methods[offset:] + methods[:offset]:
            record = timed_score(lambda: score(name, prepared[name]))
            samples.append(dict(method=name, query_start=start, warmup=index < 3, **record))
    return dict(search_blocks=1, documents=documents.shape[0], features=documents.shape[1],
                checks=checks, operands=layout, samples=samples)


@torch.inference_mode()
def main() -> None:
    """Load the original E7 workload and write one diagnostic result per process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variant",
        choices=("scoring", "orientation", "postings", "overlap", "posting_speed",
                 "duplicates", "operands", "default", "alg2"),
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = e7.load_config(args.config)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible A100 40 GB")
    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30:
        raise RuntimeError(f"Expected one A100 40 GB, got {gpu.name} ({gpu.total_memory} bytes)")
    torch.set_float32_matmul_precision("highest")
    if cfg["corpus_block_size"] != 16_384 or cfg["repeat_corpus_to"] != 1_000_000:
        raise ValueError("Use the main 16,384-row sweep config for document preparation")
    rows = e7.load_rows(cfg)
    vectors, _ = e7.load_cached(cfg, rows, e7.upstream_prompts(), Path(cfg["cache_root"]))
    if args.variant == "duplicates":
        from diagnose_e7_sparse_duplicates import duplicate_cases, duplicate_corpora

        indices, positions, corpora = duplicate_corpora(rows, 200_000, cfg["corpus_seed"])
    else:
        _, indices, _ = next(e7.search_corpora(cfg, rows))
    spec = cfg["csrv2"]
    sae = SparseAutoEncoder.load(
        spec["model"], subfolder="3_SparseAutoEncoder", revision=spec["revision"]
    ).to(device="cuda", dtype=torch.float32).eval()
    result = dict(
        variant=args.variant, provenance=e7.provenance(cfg),
        manifest_sha256=hashlib.sha256(Path(cfg["manifest"]).read_bytes()).hexdigest(),
        corpus_indices_sha256=hashlib.sha256(indices.astype("<i8", copy=False)).hexdigest(),
        cuda=torch.version.cuda, fp32_matmul_precision=torch.get_float32_matmul_precision(),
        documents=len(indices), query_batch_size=512, complete=False,
    )
    run_name = f"retrieval8_1m_sparse_diagnostics_{args.variant}"
    if args.variant == "duplicates":
        run_name = "retrieval8_200k_sparse_duplicate_control"
    output = e7.RESULTS / "E7" / run_name / "diagnostic.json"
    by_width = args.variant in (
        "scoring", "orientation", "postings", "overlap", "posting_speed", "operands",
    )
    result["widths" if by_width else "batches"] = []
    if args.variant == "duplicates":
        result["corpora"] = corpora
    try:
        widths = cfg["ks"] if args.variant == "scoring" else [2, 16, 64] if by_width else [64]
        for width in widths:
            queries, docs = e7.representation(
                vectors, "csrv2", width, sae, 16_384, torch.device("cuda"), indices,
            )
            if sum(len(block) for block in docs) != len(indices) or len(queries) != 7_344:
                raise ValueError("Unexpected E7 corpus or query count")
            print(f"{args.variant} k={width}", flush=True)
            if args.variant == "scoring":
                result["widths"].append(dict(k=width, variants=scoring_cases(queries, docs)))
                e7.write_json(output, result)
            elif args.variant == "orientation":
                result["widths"].append(dict(k=width, **orientation_cases(queries, docs)))
                e7.write_json(output, result)
            elif args.variant == "postings":
                from diagnose_e7_postings import posting_cases

                postings = int32_csr(e7.join_csr_rows(docs).transpose(0, 1).to_sparse_csr())
                result["widths"].append(posting_cases(queries, docs, postings, width, query_batch))
                del postings
                e7.write_json(output, result)
            elif args.variant == "overlap":
                from diagnose_e7_sparse_overlap import overlap_cases

                postings = int32_csr(e7.join_csr_rows(docs).transpose(0, 1).to_sparse_csr())
                result["widths"].append(overlap_cases(queries, docs, postings, width, query_batch))
                del postings
                e7.write_json(output, result)
            elif args.variant == "posting_speed":
                from diagnose_e7_posting_speed import posting_speed_cases

                postings = int32_csr(e7.join_csr_rows(docs).transpose(0, 1).to_sparse_csr())
                result["widths"].append(posting_speed_cases(queries, docs, postings, width, query_batch))
                del postings
                e7.write_json(output, result)
            elif args.variant == "duplicates":
                result.update(duplicate_cases(queries, docs, positions, int32_csr, query_batch))
            elif args.variant == "operands":
                result["widths"].append(dict(k=width, **native_operand_cases(queries, docs)))
                e7.write_json(output, result)
            else:
                result["k"] = width
                result["search_blocks"] = 1
                single_block(queries, docs, args.variant, result)
            del queries, docs
        result["complete"] = True
    finally:
        e7.write_json(output, result)
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
