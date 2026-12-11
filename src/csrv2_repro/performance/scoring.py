"""Explicit dense/native sparse scorers; importing this module never loads custom CUDA.

Dense/SpGEMM outputs are [B,C]; SpMM/custom outputs are [C,B], unchanged from
their operators. Any conversion needed for selection is charged to selection.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import torch

from . import gpu_inverted, gpusparse
from .gpu_inverted import blocked, gather, gather_vector
from .gpu_inverted.index import Queries

METHODS = (
    "qwen_dense",
    "mrl",
    "native_spmm",
    "native_spgemm",
    "csrv2_kernel",
    "gpu_inverted",
    "gpu_gather",
    "gpu_gather_vector",
    "gpu_blocked",
    "gpusparse",
)


def csr32(tensor: torch.Tensor) -> torch.Tensor:
    """Canonicalize sparse input and use cuSPARSE-compatible int32 indices."""
    tensor = tensor.to_sparse_csr()
    return torch.sparse_csr_tensor(
        tensor.crow_indices().int(),
        tensor.col_indices().int(),
        tensor.values(),
        size=tensor.shape,
    )


def author_sources() -> dict:
    """Verify the unchanged attachment without importing or compiling its extension."""
    root = Path(__file__).with_name("csrv2_sparse_mm")
    source = json.loads((root / "SOURCE.json").read_text())
    for name, expected in source["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"CSRv2 kernel source was changed: {name}")
    return source


def load_author_backend():
    """Load the global operator override only inside an isolated CSRv2 worker."""
    author_sources()
    if not torch.cuda.is_available():
        raise RuntimeError("csrv2_kernel requires CUDA; no native fallback is substituted")
    return importlib.import_module("csrv2_repro.performance.csrv2_sparse_mm")


def prepare_blocks(blocks: list[torch.Tensor], method: str) -> list:
    """Prepare corpus layouts outside query timers; retain logical [C,F] or [F,C]."""
    if method == "gpusparse":
        return [gpusparse.prepare_documents(block) for block in blocks]
    if method == "gpu_inverted":
        return [gpu_inverted.build_index(block) for block in blocks]
    if method == "gpu_blocked":
        return [blocked.prepare_documents(block) for block in blocks]
    if method in ("gpu_gather", "gpu_gather_vector"):
        return [gather.prepare_documents(block.cpu(), block.device) for block in blocks]
    if method == "native_spgemm":
        return [csr32(block.transpose(0, 1)) for block in blocks]  # [H,C]
    if method in ("csrv2_kernel", "native_spmm"):
        return [csr32(block) for block in blocks]  # [C,H]
    return blocks


def prepare_query(batch: torch.Tensor, method: str) -> torch.Tensor | Queries:
    """Prepare the query operand [B,F] or [F,B]; charged to complete search."""
    if method in ("gpu_inverted", "gpu_blocked", "gpusparse"):
        return gpu_inverted.prepare_queries(batch)
    if method == "native_spgemm":
        return csr32(batch)
    if method == "csrv2_kernel":
        return csr32(batch.T)
    if method in ("native_spmm", "gpu_gather", "gpu_gather_vector"):
        return batch.T.contiguous()  # [H,B], the verified fast SpMM layout.
    return batch


def score(block, query, method: str, markers=None, block_index: int = 0) -> torch.Tensor:
    """Produce native-layout dot products, including allocation but no output conversion."""
    if method == "gpu_gather":
        return gather.score(block, query)
    if method == "gpu_gather_vector":
        return gather_vector.score(block, query)
    if method == "gpu_blocked":
        return blocked.score(block, query)
    if method in ("gpu_inverted", "gpusparse"):
        phase = None
        if markers is not None:

            def phase(name, fn, *args):
                """Nest index phases inside the complete backend event interval."""
                return markers.call(f"{name}:{block_index}", fn, *args)

        backend = gpusparse if method == "gpusparse" else gpu_inverted
        return backend.score(block, query, phase)
    if method in ("qwen_dense", "mrl"):
        return query @ block.T
    if method == "native_spgemm":
        return torch.sparse.mm(query, block)
    if method in ("native_spmm", "csrv2_kernel"):
        return torch.sparse.mm(block, query)
    raise ValueError(f"Unknown scorer: {method}")


def document_major(method: str) -> bool:
    """Identify native outputs with document rows [C,B], avoiding forced transposes."""
    return method in ("native_spmm", "csrv2_kernel", "gpu_gather", "gpu_gather_vector")


def storage_bytes(tensor) -> int:
    """Count logical payload bytes, separately from allocator peak/workspace memory."""
    if isinstance(tensor, (gpu_inverted.Index, blocked.BlockedIndex, gpusparse.Index)):
        return tensor.storage_bytes()
    if isinstance(tensor, gather.Documents):
        return sum(x.numel() * x.element_size() for x in (tensor.ids, tensor.weights))
    parts = (
        (tensor,)
        if tensor.layout == torch.strided
        else (tensor.values(), tensor.col_indices(), tensor.crow_indices())
    )
    return sum(part.numel() * part.element_size() for part in parts)
