"""Experimental list partitioning; does not replace the validated default backend."""

import torch

from .index import Index, Queries, initialize

PARTITIONS = 8
BLOCK = 128


def score(index: Index, queries: Queries) -> torch.Tensor:
    """Time allocation, zeroing and all online partition work as one scoring call."""
    if index.device.type != "cuda":
        raise RuntimeError("Partitioned scoring requires CUDA")
    from .kernel import partitioned_posting_scores

    scores = initialize(index, queries)
    # Offsets were built from documents only. No query-dependent plan is built off-timer.
    partitioned_posting_scores[(queries.ids.shape[0], queries.ids.shape[1], PARTITIONS)](
        index.offsets,
        index.ids,
        index.weights,
        queries.ids,
        queries.weights,
        scores,
        documents=index.shape[0],
        features=index.shape[1],
        slots=queries.ids.shape[1],
        block=BLOCK,
        partitions=PARTITIONS,
    )
    return scores
