"""Triton kernel for the E7 exact posting-list diagnostic."""

import torch
import triton
import triton.language as tl


@triton.jit
def accumulate_postings(offsets, doc_ids, doc_weights, features, query_weights, scores,
                        excluded, documents: tl.constexpr, width: tl.constexpr,
                        tile: tl.constexpr, stripes: tl.constexpr,
                        exclude_features: tl.constexpr):
    """Accumulate one stripe of a query feature's postings into its score row."""
    query = tl.program_id(0)
    slot = query * width + tl.program_id(1)
    weight = tl.load(query_weights + slot)
    feature = tl.load(features + slot)
    if exclude_features:
        weight = tl.where(tl.load(excluded + feature), 0.0, weight)
    if weight != 0:
        first = tl.load(offsets + feature)
        last = tl.load(offsets + feature + 1)
        lanes = tl.arange(0, tile)
        stripe_start = first + tl.program_id(2) * tile
        for start in range(stripe_start, last, tile * stripes):
            position = start + lanes
            valid = position < last
            doc = tl.load(doc_ids + position, mask=valid, other=0)
            value = tl.load(doc_weights + position, mask=valid, other=0)
            tl.atomic_add(scores + query * documents + doc, weight * value, mask=valid,
                          sem="relaxed")


def score_postings(postings: torch.Tensor, features: torch.Tensor, weights: torch.Tensor,
                   documents: int) -> torch.Tensor:
    """Score [queries, documents], charging buffer initialization to scoring."""
    scores = torch.zeros((len(features), documents), device=weights.device, dtype=torch.float32)
    add_postings(postings, features, weights, scores)
    return scores


def add_postings(
    postings: torch.Tensor, features: torch.Tensor, weights: torch.Tensor,
    scores: torch.Tensor, stripes: int = 1, excluded: torch.Tensor | None = None,
) -> None:
    """Add FP32 contributions to a contiguous [queries, documents] score matrix."""
    batch, width = features.shape
    accumulate_postings[(batch, width, stripes)](
        postings.crow_indices(), postings.col_indices(), postings.values(),
        features, weights, scores, features if excluded is None else excluded,
        scores.shape[1], width, 128, stripes, excluded is not None,
    )
