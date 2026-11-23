"""One-block exact CSRv2 scoring with FP32 posting-list accumulation."""

import time
from collections.abc import Callable
from statistics import median

import torch

from csrv2_repro import e7_profiling as e7


def query_features(batch: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack prepared nonnegative queries into feature IDs and FP32 weights."""
    weights, ids = batch.topk(width, dim=1)
    return ids.to(torch.int32), weights


def verify_top10(scores: torch.Tensor, reference: torch.Tensor) -> None:
    """Check scores and ordered top-10 values on sampled queries, allowing tied IDs."""
    torch.testing.assert_close(scores[:len(reference)], reference, atol=1e-6, rtol=1e-5)
    actual, ids = scores.topk(10, dim=1)
    expected = reference.topk(10, dim=1).values
    torch.testing.assert_close(actual[:len(reference)], expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(reference.gather(1, ids[:len(reference)]), expected,
                               atol=1e-6, rtol=1e-5)


def posting_cases(
    queries: torch.Tensor, docs: list[torch.Tensor], postings: torch.Tensor,
    width: int, query_batch: Callable[[torch.Tensor, int], torch.Tensor],
) -> dict:
    """Measure one full score matrix and validate the previous difficult query batches."""
    from diagnose_e7_posting_kernel import score_postings

    documents = sum(len(block) for block in docs)
    starts = (0, 3072, 7168)
    checks = []
    for start in starts:
        batch = query_batch(queries, start)
        ids, weights = query_features(batch, width)
        reference = torch.cat([e7.score_block(block, batch[:4]) for block in docs]).T
        scores = score_postings(postings, ids, weights, documents)
        verify_top10(scores, reference)
        checks.append(dict(query_start=start, verified_queries=len(reference)))
        del reference, scores
    docs.clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    samples = []
    variants = ("postings", "csr") if width < 64 else ("postings",)
    for round_index in range(32):
        start = (round_index * 512) % len(queries)
        batch = query_batch(queries, start)
        ids, weights = query_features(batch, width)
        query_csr = batch.to_sparse_csr()
        order = variants if round_index % 2 == 0 else variants[::-1]
        for name in order:
            torch.cuda.synchronize()
            resident = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            before = time.perf_counter()
            if name == "postings":
                scores = score_postings(postings, ids, weights, documents)
            else:
                scores = torch.sparse.mm(query_csr, postings)
            torch.cuda.synchronize()
            scoring_ms = 1000 * (time.perf_counter() - before)
            peak = torch.cuda.max_memory_allocated()
            del scores
            if round_index >= 2:
                samples.append(dict(query_start=start, variant=name, scoring_ms=scoring_ms,
                                    peak_pytorch_bytes=peak, extra_peak_bytes=peak - resident))
    return dict(k=width, checks=checks, samples=samples, search_blocks=1,
                score_output_bytes=512 * documents * 4,
                median_scoring_ms={
                    name: median(row["scoring_ms"] for row in samples if row["variant"] == name)
                    for name in variants
                })
