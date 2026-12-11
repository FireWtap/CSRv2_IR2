"""Canonical document posting lists, sparse persistence and the GPU scoring adapter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, NamedTuple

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


def file_hash(path: Path) -> str:
    """Hash persisted bytes without loading a whole index into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_index(index: Index, root: Path, identity: dict) -> None:
    """Commit document arrays plus caller-provided model/manifest identity atomically."""
    root.mkdir(parents=True, exist_ok=True)
    if (root / "metadata.json").exists():
        raise FileExistsError(root)
    temporary = root / "index.tmp.npz"
    np.savez(
        temporary,
        offsets=index.offsets.cpu().numpy(),
        ids=index.ids.cpu().numpy(),
        weights=index.weights.cpu().numpy(),
        shape=np.array(index.shape, dtype=np.int64),
    )
    path = root / "index.npz"
    temporary.replace(path)
    metadata = dict(schema_version=1, identity=identity, sha256=file_hash(path))
    temporary = root / "metadata.tmp"
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(root / "metadata.json")


def load_index(root: Path, identity: dict, device="cpu") -> Index:
    """Verify identity, bytes and posting bounds before allowing index reuse."""
    metadata = json.loads((root / "metadata.json").read_text())
    path = root / "index.npz"
    if metadata["identity"] != identity or metadata["sha256"] != file_hash(path):
        raise ValueError("Index identity or checksum differs")
    with np.load(path, allow_pickle=False) as arrays:
        offsets, ids, weights, shape = (arrays[k] for k in ("offsets", "ids", "weights", "shape"))
        if (
            shape.shape != (2,)
            or shape.dtype != np.int64
            or min(shape) <= 0
            or max(shape) >= 2**31
            or offsets.dtype != np.int64
            or ids.dtype != np.int32
            or weights.dtype != np.float32
            or offsets.shape != (shape[1] + 1,)
            or ids.ndim != 1
            or weights.shape != ids.shape
            or offsets[0] != 0
            or offsets[-1] != len(ids)
            or (np.diff(offsets) < 0).any()
            or (ids < 0).any()
            or (ids >= shape[0]).any()
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Invalid index arrays")
        matrix = sparse.csc_matrix((weights, ids, offsets), shape=tuple(shape))
        matrix.check_format(full_check=True)
        if not matrix.has_canonical_format:
            raise ValueError("Duplicate or unordered document postings")
        return Index(
            *(torch.from_numpy(x.copy()).to(device) for x in (offsets, ids, weights)),
            tuple(int(x) for x in shape),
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


def initialize(index: Index, queries: Queries) -> torch.Tensor:
    """Allocate and zero dense scores [B,N]; this work belongs inside scoring time."""
    if queries.features != index.shape[1] or queries.ids.device != index.device:
        raise ValueError("Query/index width or device differs")
    return torch.zeros(
        (queries.ids.shape[0], index.shape[0]), device=index.device, dtype=torch.float32
    )


def accumulate(index: Index, queries: Queries, scores: torch.Tensor) -> None:
    """Add every matching posting contribution on GPU, without pruning or top-10."""
    if index.device.type != "cuda":
        raise RuntimeError("gpu_inverted requires CUDA; no CPU timing fallback")
    from .kernel import accumulate_postings

    accumulate_postings(index, queries, scores)


def score(index: Index, queries: Queries, phase: Callable | None = None) -> torch.Tensor:
    """Compute exact dot products, charging both zero-initialization and accumulation."""
    if phase is None:
        scores = initialize(index, queries)
        accumulate(index, queries, scores)
    else:
        scores = phase("initialization", initialize, index, queries)
        phase("accumulation", accumulate, index, queries, scores)
    return scores
