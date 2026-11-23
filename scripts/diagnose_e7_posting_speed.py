"""Pair exact FP32 posting-list schedulers on the E7 one-block workload."""

from collections.abc import Callable
from statistics import median

import torch

from csrv2_repro import e7_profiling as e7
from diagnose_e7_posting_kernel import add_postings, score_postings
from diagnose_e7_postings import query_features, verify_top10
from diagnose_e7_sparse_overlap import timed_score


STRIPES = 8
HEAD_FEATURES = 64
METHODS = ("postings", "striped", "head64", "zero_fill")


def dense_head(
    postings: torch.Tensor, size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack the most frequent feature rows as [head features, documents]."""
    offsets = postings.crow_indices()
    features = offsets.diff().argsort(descending=True, stable=True)[:size]
    excluded = torch.zeros(len(offsets) - 1, dtype=torch.bool, device=offsets.device)
    excluded[features] = True
    bounds = torch.stack((offsets[features], offsets[features + 1]), dim=1).tolist()
    dense = postings.values().new_zeros((len(features), postings.shape[1]))
    for row, (start, stop) in enumerate(bounds):
        docs = postings.col_indices()[start:stop].long()
        dense[row, docs] = postings.values()[start:stop]
    return features, excluded, dense


def posting_speed_cases(
    queries: torch.Tensor, docs: list[torch.Tensor], postings: torch.Tensor,
    width: int, query_batch: Callable[[torch.Tensor, int], torch.Tensor],
) -> dict:
    """Time the same real query batches with one block and strict FP32 scoring."""
    documents = postings.shape[1]
    head, excluded, dense = dense_head(postings, HEAD_FEATURES)
    lengths = postings.crow_indices().diff()
    probes = (0, 2048, 3072, 7168)
    references = {}
    for start in probes:
        sample = query_batch(queries, start)[:4]
        references[start] = torch.cat([e7.score_block(block, sample) for block in docs]).T
    docs.clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    def initialize(method: str, batch: torch.Tensor) -> torch.Tensor:
        """Materialize a score buffer or the dense head's scores."""
        if method == "head64":
            return batch.index_select(1, head) @ dense
        return batch.new_zeros((len(batch), documents))

    def accumulate(
        method: str, ids: torch.Tensor, weights: torch.Tensor, scores: torch.Tensor,
    ) -> None:
        """Add every sparse contribution missing from the initial score buffer."""
        if method != "zero_fill":
            add_postings(postings, ids, weights, scores,
                         stripes=1 if method == "postings" else STRIPES,
                         excluded=excluded if method == "head64" else None)

    def score(
        method: str, batch: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
    ) -> torch.Tensor:
        """Return [queries, documents] scores or the isolated zero-fill control."""
        if method == "postings":
            return score_postings(postings, ids, weights, documents)
        scores = initialize(method, batch)
        accumulate(method, ids, weights, scores)
        return scores

    checks, samples, phases = [], [], []
    for start, expected in references.items():
        batch = query_batch(queries, start)
        ids, weights = query_features(batch, width)
        for method in METHODS[:-1]:
            scores = score(method, batch, ids, weights)
            verify_top10(scores[:len(expected)], expected)
            del scores
            checks.append(dict(query_start=start, method=method, queries=len(expected)))
    del references

    # Separate samples for CUDA markers. Head preparation and tail updates sum
    # to the GPU-side scoring duration; the wall-clock loop stays unmarked.
    for start in probes:
        batch = query_batch(queries, start)
        ids, weights = query_features(batch, width)
        for method in METHODS[:-1]:
            begin, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            begin.record()
            scores = initialize(method, batch)
            middle.record()
            accumulate(method, ids, weights, scores)
            end.record()
            end.synchronize()
            del scores
            phases.append(dict(query_start=start, method=method,
                               initialize_ms=begin.elapsed_time(middle),
                               accumulate_ms=middle.elapsed_time(end)))

    starts = (*probes, *range(0, len(queries), 512))
    for index, start in enumerate(starts):
        batch = query_batch(queries, start)
        ids, weights = query_features(batch, width)
        active_lengths = lengths[ids.long()] * (weights != 0)
        total = int(active_lengths.sum())
        head_products = int((active_lengths * excluded[ids.long()]).sum())
        longest = int(active_lengths.max())
        offset = index % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            record = timed_score(lambda: score(method, batch, ids, weights))
            samples.append(dict(query_start=start, method=method, warmup=index < len(probes),
                                matching_products=total, head_products=head_products,
                                longest_posting_list=longest, **record))
    medians = {}
    for method in METHODS:
        times = [
            row["scoring_ms"] for row in samples
            if row["method"] == method and not row["warmup"] and "scoring_ms" in row
        ]
        medians[method] = median(times) if times else None
    return dict(
        k=width, search_blocks=1, stripes=STRIPES, head_features=head.tolist(),
        score_output_bytes=512 * documents * postings.values().element_size(),
        checks=checks, phase_samples=phases, samples=samples, median_scoring_ms=medians,
    )
