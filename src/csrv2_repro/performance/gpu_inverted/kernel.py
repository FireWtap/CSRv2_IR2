"""Exact Triton posting accumulation; see SOURCE.json for algorithm provenance.

Only queried feature lists are visited. Atomic FP32 sums may change rounding
order; correctness is numerical, not a claim of bitwise reproducibility.
"""

import triton
import triton.language as tl


@triton.jit
def posting_scores(
    offsets,
    document_ids,
    document_weights,
    query_ids,
    query_weights,
    output,
    documents: tl.constexpr,
    features: tl.constexpr,
    slots: tl.constexpr,
    block: tl.constexpr,
):
    """Assign one GPU program to each query/feature and process its list in tiles."""
    query = tl.program_id(0).to(tl.int64)
    slot = tl.program_id(1)
    feature = tl.load(query_ids + query * slots + slot)
    if feature < 0 or feature >= features:
        return
    weight = tl.load(query_weights + query * slots + slot)
    begin = tl.load(offsets + feature)
    end = tl.load(offsets + feature + 1)
    lanes = tl.arange(0, block)
    for start in range(begin, end, block):
        positions = start + lanes
        valid = positions < end
        ids = tl.load(document_ids + positions, mask=valid, other=0).to(tl.int64)
        values = tl.load(document_weights + positions, mask=valid, other=0.0)
        tl.atomic_add(output + query * documents + ids, weight * values, mask=valid, sem="relaxed")


def accumulate_postings(index, queries, scores) -> None:
    """Launch the same unpruned kernel at every sparsity level, including variable nnz."""
    posting_scores[(queries.ids.shape[0], queries.ids.shape[1])](
        index.offsets,
        index.ids,
        index.weights,
        queries.ids,
        queries.weights,
        scores,
        documents=index.shape[0],
        features=index.shape[1],
        slots=queries.ids.shape[1],
        block=128,
    )


@triton.jit
def partitioned_posting_scores(
    offsets,
    document_ids,
    document_weights,
    query_ids,
    query_weights,
    output,
    documents: tl.constexpr,
    features: tl.constexpr,
    slots: tl.constexpr,
    block: tl.constexpr,
    partitions: tl.constexpr,
):
    """Split each list's tiles across a fixed number of independent GPU programs."""
    query = tl.program_id(0).to(tl.int64)
    slot = tl.program_id(1)
    partition = tl.program_id(2)
    feature = tl.load(query_ids + query * slots + slot)
    if feature < 0 or feature >= features:
        return
    begin = tl.load(offsets + feature)
    end = tl.load(offsets + feature + 1)
    first = begin + partition * block
    if first >= end:
        return
    weight = tl.load(query_weights + query * slots + slot)
    lanes = tl.arange(0, block)
    # Program p handles tiles p, p+partitions, ...; no tile is skipped or duplicated.
    for start in range(first, end, block * partitions):
        positions = start + lanes
        valid = positions < end
        ids = tl.load(document_ids + positions, mask=valid, other=0).to(tl.int64)
        values = tl.load(document_weights + positions, mask=valid, other=0.0)
        tl.atomic_add(output + query * documents + ids, weight * values, mask=valid, sem="relaxed")
