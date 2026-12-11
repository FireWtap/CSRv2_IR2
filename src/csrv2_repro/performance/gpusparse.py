"""Adapter to the pinned, unchanged GPUSparse index builder and Triton scorer.

Document indexing is offline. Scoring includes allocating/zeroing [B,N] and
the official accumulation kernel; our shared runner owns exact top-10/timing.
Importing this adapter never imports Triton or changes a PyTorch operator.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, NamedTuple

import numpy as np
import torch
from scipy import sparse

from .gpu_inverted.index import Queries

REVISION = "92bb87b36f10e78ab39c81e9db2412dbb7a3b650"
UPSTREAM = Path(__file__).resolve().parents[3] / "third_party/GPUSparse/src"
FILES = {
    "gpu_inverted_index.py": "06c78c3a8a2f76049f311ec3bed53d5847b575e14d2b7a32fa19aa73207b30bd",
    "triton_kernel.py": "ef298aba741b6fe86a31021369b808549fa465c7011444cb98770808bcf79fd0",
}
BLOCK_PL = 128  # Official default, fixed across models and all k values.


class Index(NamedTuple):
    """Keep the official posting arrays and logical [N,H] shape for the shared runner."""

    postings: Any
    shape: tuple[int, int]

    def storage_bytes(self) -> int:
        """Count every official index array, including padding and auxiliary metadata."""
        return sum(
            value.numel() * value.element_size()
            for value in (
                self.postings.doc_ids,
                self.postings.scores,
                self.postings.offsets,
                self.postings.lengths,
                self.postings.padded_lengths,
                self.postings.max_scores,
            )
        )


def source_info() -> dict:
    """Verify imported upstream bytes before construction; never hash inside a timed call."""
    for filename, expected in FILES.items():
        path = UPSTREAM / filename
        if not path.is_file():
            raise RuntimeError(
                "Initialize GPUSparse: git submodule update --init third_party/GPUSparse"
            )
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Changed pinned GPUSparse source: {filename}")
    return dict(
        repository="https://github.com/ashutoshuiuc/gpu-sparse",
        revision=REVISION,
        files=FILES.copy(),
        kernel="_fast_scatter_add_kernel",
        block_pl=BLOCK_PL,
        preparation="Document-only upstream builder; query matching is online",
        query_packing_source_sha256=hashlib.sha256(
            Path(__file__).with_name("gpu_inverted").joinpath("index.py").read_bytes()
        ).hexdigest(),
        scoring="Output allocation/zeroing + unchanged GPUSparse accumulation",
        selection="Shared PyTorch exact top-10; excluded from scoring scope",
    )


@lru_cache(maxsize=2)
def load_upstream(name: str) -> ModuleType:
    """Load only the required official module without adding a generic src to sys.path."""
    source_info()
    if name not in ("gpu_inverted_index", "triton_kernel"):
        raise ValueError(f"Unsupported GPUSparse module: {name}")
    module_name = f"_csrv2_gpusparse_{name}"
    spec = importlib.util.spec_from_file_location(module_name, UPSTREAM / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # Required by the upstream dataclass decorator.
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def prepare_documents(documents: torch.Tensor) -> Index:
    """Feed canonical CSR rows to the official list builder without densifying [N,H]."""
    if documents.layout != torch.sparse_csr or documents.dtype != torch.float32:
        raise ValueError("GPUSparse expects FP32 CSR documents")
    if min(documents.shape) <= 0 or max(documents.shape) >= 2**31:
        raise ValueError("GPUSparse needs nonempty dimensions fitting int32 document/feature IDs")
    matrix = sparse.csr_matrix(
        (
            documents.values().detach().cpu().numpy(),
            documents.col_indices().cpu().numpy(),
            documents.crow_indices().cpu().numpy(),
        ),
        shape=tuple(documents.shape),
    )
    matrix.check_format(full_check=True)
    if not matrix.has_canonical_format or not np.isfinite(matrix.data).all():
        raise ValueError("GPUSparse expects canonical, finite CSR documents")
    # Views avoid a second Python number per coordinate. Upstream accepts iterables.
    ids, weights = [], []
    for start, end in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        ids.append(matrix.indices[start:end])
        weights.append(matrix.data[start:end])
    postings = load_upstream("gpu_inverted_index").build_gpu_inverted_index(
        ids, weights, documents.shape[1], device=documents.device
    )
    return Index(postings, tuple(documents.shape))


def initialize(index: Index, queries: Queries) -> torch.Tensor:
    """Allocate and zero FP32 scores [B,N] inside the scoring interval."""
    return torch.zeros(
        (queries.ids.shape[0], index.shape[0]), device=index.postings.device, dtype=torch.float32
    )


def query_width_examples(counts: np.ndarray, batch_size: int, rounds: int) -> dict[int, int]:
    """Find one batch start per live packing width, so every JIT shape warms before timing."""
    examples = {}
    offsets = np.arange(batch_size)
    for index in range(rounds):
        start = index * batch_size % len(counts)
        width = max(1, int(counts[(offsets + start) % len(counts)].max()))
        examples.setdefault(width, start)
    return examples


def accumulate(index: Index, queries: Queries, output: torch.Tensor) -> None:
    """Launch the official query/feature kernel, with no pruning or fallback kernel."""
    postings = index.postings
    load_upstream("triton_kernel")._fast_scatter_add_kernel[queries.ids.shape](
        postings.doc_ids,
        postings.scores,
        postings.offsets,
        postings.lengths,
        queries.ids,
        queries.weights,
        output,
        postings.num_docs,
        queries.ids.shape[1],
        postings.vocab_size,
        BLOCK_PL=BLOCK_PL,
    )


def score(index: Index, queries: Queries, phase: Callable | None = None) -> torch.Tensor:
    """Compute complete [B,N] scores; optional nested phases never include selection."""
    if index.postings.device.type != "cuda":
        raise RuntimeError("GPUSparse scoring requires CUDA; no CPU fallback is substituted")
    if queries.features != index.shape[1] or queries.ids.device != index.postings.device:
        raise ValueError("GPUSparse query/index feature width or device differs")
    if phase is None:
        output = initialize(index, queries)
        accumulate(index, queries, output)
    else:
        output = phase("initialization", initialize, index, queries)
        phase("accumulation", accumulate, index, queries, output)
    return output


def fixtures(device: torch.device) -> list[dict]:
    """Gate GPU runs with live-query, wide-query, zero, signed, tie and partial-block checks."""
    from . import measurement, scoring

    if device.type != "cuda":
        raise RuntimeError("GPUSparse GPU fixtures require CUDA")
    generator = torch.Generator(device=device).manual_seed(42)
    docs = torch.randint(0, 4, (41, 137), generator=generator, device=device).float()
    docs[torch.rand(docs.shape, generator=generator, device=device) < 0.8] = 0
    docs[8:24] = docs[1].clone()  # Ties at the top-10 cutoff.
    docs[:, -1] = 0
    queries = torch.randint(1, 4, (17, 137), generator=generator, device=device).float()
    queries[0] = 0
    queries[1] = 0
    queries[1, -1] = 1  # Active query feature with an empty document list.
    results = []
    for block_size in (11, 41):
        blocks = scoring.prepare_blocks(
            [
                docs[start : start + block_size].to_sparse_csr()
                for start in range(0, 41, block_size)
            ],
            "gpusparse",
        )
        for variant, batch in (
            ("wide", queries),
            ("changed", queries.roll(1, 1)),
            ("signed", -queries),
        ):
            expected = batch @ docs.T
            best, ids = measurement.execute(blocks, batch, "gpusparse", "dense_topk", 10, "search")
            torch.testing.assert_close(
                best.T, expected.topk(10, dim=1).values, atol=2e-5, rtol=2e-5
            )
            torch.testing.assert_close(expected.gather(1, ids.T), best.T, atol=2e-5, rtol=2e-5)
            if (ids.sort(dim=0).values.diff(dim=0) == 0).any():
                raise AssertionError("Duplicate GPUSparse top-10 IDs")
            results.append(dict(passed=True, block_size=block_size, variant=variant))
    packed = scoring.prepare_query(queries, "gpusparse")
    # Check that our score/selector split agrees with the untouched upstream wrapper.
    block = prepare_documents(docs.to_sparse_csr())
    best, ids = load_upstream("triton_kernel").triton_fused_score(
        block.postings, packed.ids, packed.weights, top_k=10, block_pl=BLOCK_PL
    )
    reference = queries @ docs.T
    torch.testing.assert_close(best, reference.topk(10, dim=1).values, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(reference.gather(1, ids), best, atol=2e-5, rtol=2e-5)
    empty = prepare_documents(torch.zeros_like(docs).to_sparse_csr())
    torch.testing.assert_close(score(empty, packed), torch.zeros_like(reference), atol=0, rtol=0)
    return results + [
        dict(passed=True, variant="official_wrapper"),
        dict(passed=True, variant="empty_index"),
    ]
