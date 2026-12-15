"""Document-only blocked postings; exact GPU scoring with local shared accumulators."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from .index import Queries, build_index

TILE = 1024


class BlockedIndex(NamedTuple):
    """Posting ranges [H,T+1], IDs/weights [nnz], original [N,H] shape and tile size."""

    ranges: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    shape: tuple[int, int]
    tile: int

    def storage_bytes(self) -> int:
        """Count index payload without allocator overhead or score buffers."""
        return sum(x.numel() * x.element_size() for x in (self.ranges, self.ids, self.weights))


def prepare_documents(documents: torch.Tensor, tile: int = TILE) -> BlockedIndex:
    """Build feature/tile posting boundaries from documents alone, without dense features."""
    if tile != TILE:
        raise ValueError(f"This fixed shared-memory kernel requires tile={TILE}")
    index = build_index(documents, device="cpu")
    if index.ids.numel() >= 2**31:
        raise ValueError("Blocked posting offsets exceed int32")
    tiles = (index.shape[0] + tile - 1) // tile
    boundaries = np.arange(tiles + 1, dtype=np.int64) * tile
    ranges = np.empty((index.shape[1], tiles + 1), dtype=np.int32)
    ids, offsets = index.ids.numpy(), index.offsets.numpy()
    for feature in range(index.shape[1]):
        begin, end = offsets[feature : feature + 2]
        # CSC preserves ascending original document IDs; no query data is used.
        ranges[feature] = begin + np.searchsorted(ids[begin:end], boundaries)
    device = documents.device
    return BlockedIndex(
        torch.from_numpy(ranges).to(device),
        index.ids.to(device),
        index.weights.to(device),
        index.shape,
        tile,
    )


@lru_cache(maxsize=1)
def load_backend():
    """Build lazily before timing without registering a global sparse override."""
    from torch.utils.cpp_extension import load

    return load(
        name="csrv2_blocked_postings",
        sources=[str(Path(__file__).with_suffix(".cu"))],
        extra_cuda_cflags=["-O3", "-lineinfo"],
        verbose=False,
    )


def score(index: BlockedIndex, queries: Queries) -> torch.Tensor:
    """Allocate [B,N]; match live query features and accumulate locally inside the kernel."""
    if queries.features != index.shape[1] or queries.ids.device != index.ids.device:
        raise ValueError("Query/index feature width or device differs")
    if index.ids.device.type != "cuda":
        raise RuntimeError("Blocked scoring requires CUDA; no CPU timing fallback")
    return load_backend().score(
        index.ranges, index.ids, index.weights, queries.ids, queries.weights, index.shape[0]
    )


def fixtures(device: torch.device) -> list[dict]:
    """Check tile boundaries, partial final tile, signed/zero queries and tied top-10."""
    from .index import prepare_queries

    results = []
    generator = torch.Generator().manual_seed(31)
    for k in (2, 62):
        docs = torch.zeros((2 * TILE + 13, 131))
        q = torch.zeros((37, 131))
        for matrix in (docs, q):
            ids = torch.rand(matrix.shape, generator=generator).argsort(1)[:, :k]
            matrix.scatter_(1, ids, torch.rand(ids.shape, generator=generator))
            matrix[:, 0] = 0.2  # A list spans every document tile.
        docs[0] = 0
        docs[TILE] = docs[TILE - 1]
        docs[TILE + 1].neg_()
        q[0] = 0
        index = prepare_documents(docs.to_sparse_csr().to(device))
        docs = docs.to(device)
        for name, query in (
            ("initial", q),
            ("changed", q.roll(1, 1)),
            ("signed", -q),
            ("zeros", q * 0),
        ):
            query = query.to(device)
            actual = score(index, prepare_queries(query))
            expected = query @ docs.T
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            best, ids = actual.topk(10, dim=1)
            torch.testing.assert_close(best, expected.topk(10, dim=1).values, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(expected.gather(1, ids), best, atol=2e-5, rtol=2e-5)
            results.append(dict(k=k, variant=name, passed=True))
    empty = prepare_documents(torch.zeros((TILE + 3, 11), device=device).to_sparse_csr())
    actual = score(empty, prepare_queries(torch.ones((3, 11), device=device)))
    torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0, rtol=0)
    return results + [dict(variant="empty_index", passed=True)]
