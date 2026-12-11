"""Vectorized CUDA candidate: the same document-only packing and exact FP32 scores."""

from functools import lru_cache
from pathlib import Path

import torch

from .gather import Documents


@lru_cache(maxsize=1)
def load_backend():
    """Compile lazily before timing; never replace any PyTorch sparse operator."""
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_suffix(".cu")
    return load(
        name="csrv2_document_vector",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-lineinfo"],
        verbose=False,
    )


def score(documents: Documents, feature_queries: torch.Tensor) -> torch.Tensor:
    """Allocate dense [N,512] and accumulate four adjacent FP32 queries per thread."""
    if feature_queries.ndim != 2 or feature_queries.shape != (documents.features, 512):
        raise ValueError("Vectorized gather requires queries [features,512]")
    if feature_queries.dtype != torch.float32 or not feature_queries.is_contiguous():
        raise ValueError("Expected contiguous FP32 queries")
    if feature_queries.device.type != "cuda":
        raise ValueError("Vectorized gather requires CUDA queries")
    return load_backend().score(documents.ids, documents.weights, feature_queries)
