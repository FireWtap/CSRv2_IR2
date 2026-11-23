"""Hold the vectors' widths fixed and vary the overlap that sparse scoring sees."""

import time
from collections.abc import Callable

import torch

from csrv2_repro import e7_profiling as e7
from diagnose_e7_postings import query_features


def contributed_products(
    counts: torch.Tensor, features: torch.Tensor, weights: torch.Tensor,
) -> int:
    """Count one intermediate product for each matching nonzero feature."""
    return int((counts[features] * (weights != 0)).sum().item())


def timed_score(score: Callable[[], torch.Tensor]) -> dict:
    """Measure a complete multiplication and report recoverable resource failures."""
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    try:
        start = time.perf_counter()
        result = score()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        stored = result._nnz() if result.layout != torch.strided else None
        return dict(scoring_ms=elapsed, stored_scores=stored,
                    peak_pytorch_bytes=torch.cuda.max_memory_allocated(),
                    extra_peak_bytes=torch.cuda.max_memory_allocated() - resident)
    except RuntimeError as exc:
        message = e7.search_resource_error(exc)
        if message is None:
            raise
        error = dict(error=message, peak_pytorch_bytes=torch.cuda.max_memory_allocated())
    torch.cuda.empty_cache()
    return error


def overlap_cases(
    queries: torch.Tensor, documents: list[torch.Tensor], corpus: torch.Tensor,
    width: int, query_batch: Callable[[torch.Tensor, int], torch.Tensor],
) -> dict:
    """Measure all scorers with real and permuted features at one block."""
    from diagnose_e7_posting_kernel import score_postings

    count = corpus.shape[1]
    frequencies = corpus.crow_indices().diff().long()
    permutations = {
        f"permute_{seed}": torch.randperm(
            queries.shape[1], generator=torch.Generator().manual_seed(seed)
        ).to(queries.device, dtype=torch.int32)
        for seed in (42, 43)
    }
    starts = (0, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168)
    samples, checks = [], []
    for method in ("postings", "csr", "coo"):
        matrix = corpus.to_sparse_coo().coalesce() if method == "coo" else corpus
        for round_index, start in enumerate(starts):
            batch = query_batch(queries, start)
            features, weights = query_features(batch, width)
            order = ("real", *permutations)
            offset = round_index % len(order)
            for workload in order[offset:] + order[:offset]:
                ids = features if workload == "real" else permutations[workload][features]
                dense = torch.zeros_like(batch).scatter_(1, ids.long(), weights)

                def prepare(query: torch.Tensor) -> torch.Tensor:
                    """Move a prepared query to the operand layout used by this scorer."""
                    if method == "coo":
                        return query.to_sparse_coo().coalesce()
                    sparse = query.to_sparse_csr()
                    return torch.sparse_csr_tensor(
                        sparse.crow_indices().int(), sparse.col_indices().int(),
                        sparse.values(), size=query.shape,
                    )

                if start == starts[0]:
                    reference = torch.cat([e7.score_block(block, dense[:4]) for block in documents]).T
                    if method == "postings":
                        verified = score_postings(corpus, ids[:4], weights[:4], count)
                    else:
                        verified = torch.sparse.mm(prepare(dense[:4]), matrix).to_dense()
                    torch.testing.assert_close(verified, reference, atol=1e-6, rtol=1e-5)
                    checks.append(dict(method=method, workload=workload, queries=4))
                    del reference, verified

                products = contributed_products(frequencies, ids, weights)
                if method == "postings":
                    record = timed_score(lambda: score_postings(corpus, ids, weights, count))
                else:
                    operand = prepare(dense)
                    record = timed_score(lambda: torch.sparse.mm(operand, matrix))
                samples.append(dict(method=method, workload=workload, query_start=start,
                                    products=products, warmup=round_index == 0, **record))
        del matrix
        torch.cuda.empty_cache()
    return dict(k=width, search_blocks=1, checks=checks, samples=samples)
