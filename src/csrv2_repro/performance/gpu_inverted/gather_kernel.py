"""Original Triton implementation of the document-owned accumulation strategy.

Inspired by highk.cuh's simple register accumulator, not its query-dependent
preparation/selection paths. No author code is imported or modified.
"""

import triton
import triton.language as tl


@triton.jit
def document_scores(
    document_ids,
    document_weights,
    feature_queries,
    output,
    documents: tl.constexpr,
    batch: tl.constexpr,
    slots: tl.constexpr,
):
    """Accumulate four document rows against 128 queries, then store each score once."""
    rows = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    queries = tl.program_id(1) * 128 + tl.arange(0, 128)
    accumulator = tl.full((4, 128), 0, tl.float32)
    for slot in range(slots):
        feature = tl.load(document_ids + rows * slots + slot, rows < documents, other=-1)
        weight = tl.load(document_weights + rows * slots + slot, rows < documents, other=0.0)
        valid = (feature[:, None] >= 0) & (queries[None, :] < batch)
        values = tl.load(
            feature_queries + feature[:, None].to(tl.int64) * batch + queries[None, :],
            mask=valid,
            other=0.0,
        )
        accumulator = tl.fma(weight[:, None], values, accumulator)
    tl.store(
        output + rows[:, None] * batch + queries[None, :],
        accumulator,
        mask=(rows[:, None] < documents) & (queries[None, :] < batch),
    )
