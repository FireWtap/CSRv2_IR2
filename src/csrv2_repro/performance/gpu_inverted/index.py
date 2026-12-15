"""Shared document posting lists and query packing for indexed GPU backends."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from scipy import sparse


class Queries(NamedTuple):
    """Padded active coordinates [B,L], weights [B,L], and original feature width."""

    ids: torch.Tensor
    weights: torch.Tensor
    features: int


class Index:
    """Hold immutable document postings; construction never accepts query information."""

    def __init__(
        self,
        offsets: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        shape: tuple[int, int],
    ):
        """Store feature offsets [H+1] and contiguous posting IDs/weights [nnz]."""
        self.offsets, self.ids, self.weights = offsets, ids, weights
        self.shape = shape  # [N documents, H features], even though storage is column-oriented.
        self.device = weights.device

    def storage_bytes(self) -> int:
        """Count actual index payload, independently of allocator/workspace memory."""
        return sum(x.numel() * x.element_size() for x in (self.offsets, self.ids, self.weights))


def build_index(documents: sparse.csr_matrix | torch.Tensor, device=None) -> Index:
    """Transpose sparse document storage into feature lists, without a dense intermediate."""
    if isinstance(documents, torch.Tensor):
        if documents.layout != torch.sparse_csr or documents.dtype != torch.float32:
            raise ValueError("Expected FP32 CSR documents, never a dense corpus")
        device = device or documents.device
        documents = sparse.csr_matrix(
            (
                documents.values().detach().cpu().numpy(),
                documents.col_indices().cpu().numpy(),
                documents.crow_indices().cpu().numpy(),
            ),
            shape=tuple(documents.shape),
        )
    if not sparse.isspmatrix_csr(documents) or documents.dtype != np.float32:
        raise ValueError("Expected FP32 CSR documents")
    documents.check_format(full_check=True)
    if (
        min(documents.shape) <= 0
        or max(documents.shape) >= 2**31
        or not documents.has_canonical_format
        or not np.isfinite(documents.data).all()
    ):
        raise ValueError("Invalid canonical document matrix")
    # CSC column f is exactly the list of documents containing feature f.
    columns = documents.tocsc(copy=True)
    columns.eliminate_zeros()
    device = torch.device(device or "cpu")
    return Index(
        torch.from_numpy(columns.indptr.astype(np.int64)).to(device),
        torch.from_numpy(columns.indices.astype(np.int32)).to(device),
        torch.from_numpy(columns.data.copy()).to(device),
        tuple(documents.shape),
    )


def prepare_queries(queries: torch.Tensor) -> Queries:
    """Pack actual nonzeros without truncation; all-zero queries retain one masked slot."""
    if queries.ndim != 2 or queries.dtype != torch.float32 or queries.shape[0] == 0:
        raise ValueError("Expected nonempty FP32 [B,H] query matrix")
    csr = queries.to_sparse_csr()
    counts = csr.crow_indices().diff()
    width = max(1, int(counts.max().item()))
    slots = torch.arange(width, device=queries.device)
    positions = csr.crow_indices()[:-1, None] + slots
    valid = slots < counts[:, None]
    ids = torch.full((len(counts), width), -1, dtype=torch.int32, device=queries.device)
    weights = torch.zeros_like(ids, dtype=torch.float32)
    if csr.values().numel():
        positions = positions.clamp_max(csr.values().numel() - 1)
        ids.copy_(csr.col_indices()[positions].to(torch.int32).masked_fill(~valid, -1))
        weights.copy_(csr.values()[positions].masked_fill(~valid, 0))
    return Queries(ids, weights, queries.shape[1])
