"""Experimental document-owned SpMM: document-only packing, no output atomics."""

from typing import NamedTuple

import torch


class Documents(NamedTuple):
    """Padded document coordinates/weights [N,L], retaining the full feature width."""

    ids: torch.Tensor
    weights: torch.Tensor
    features: int


def prepare_documents(documents: torch.Tensor, device: torch.device) -> Documents:
    """Pack CPU CSR rows without looking at queries or discarding any nonzero."""
    if documents.layout != torch.sparse_csr or documents.dtype != torch.float32:
        raise ValueError("Expected FP32 CSR documents")
    if documents.device.type != "cpu" or min(documents.shape) <= 0:
        raise ValueError("Expected nonempty CPU CSR document shape")
    counts = documents.crow_indices().diff()
    width = max(1, int(counts.max().item()))
    valid = torch.arange(width)[None, :] < counts[:, None]
    positions = documents.crow_indices()[:-1, None] + torch.arange(width)[None, :]
    ids = torch.full(valid.shape, -1, dtype=torch.int32)
    weights = torch.zeros(valid.shape, dtype=torch.float32)
    ids[valid] = documents.col_indices()[positions[valid]].to(torch.int32)
    weights[valid] = documents.values()[positions[valid]]
    return Documents(ids.to(device), weights.to(device), documents.shape[1])


def score(documents: Documents, feature_queries: torch.Tensor) -> torch.Tensor:
    """Write [N,B] once from document rows and contiguous dense queries [H,B]."""
    if feature_queries.device.type != "cuda" or not feature_queries.is_contiguous():
        raise ValueError("Expected contiguous CUDA [H,B] queries")
    if feature_queries.dtype != torch.float32 or feature_queries.shape[0] != documents.features:
        raise ValueError("Query feature width/dtype mismatch")
    from .gather_kernel import document_scores

    rows, slots = documents.ids.shape
    batch = feature_queries.shape[1]
    # Every valid [document,query] output has one owner, including all-zero rows.
    output = torch.empty((rows, batch), device=feature_queries.device, dtype=torch.float32)
    document_scores[((rows + 3) // 4, (batch + 127) // 128)](
        documents.ids,
        documents.weights,
        feature_queries,
        output,
        documents=rows,
        batch=batch,
        slots=slots,
        num_warps=4,
    )
    return output
