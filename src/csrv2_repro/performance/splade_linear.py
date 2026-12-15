"""Samuele's frozen SPLADE-style latent head on cached original Qwen vectors."""

from __future__ import annotations

import json
import tarfile

import numpy as np
import torch
from safetensors.torch import load
from torch.nn import functional as F

from . import data, linear


class Head(torch.nn.Module):
    """Apply the exported projection, log1p(ReLU), then positive TopK without L2 normalization."""

    def __init__(self, tensors: dict[str, torch.Tensor]):
        """Register inference weights; no optimizer, decoder or training state is loaded."""
        super().__init__()
        self.register_buffer("weight", tensors["weight"])
        self.register_buffer("bias", tensors["bias"])

    def forward(self, inputs: torch.Tensor, k: int) -> torch.Tensor:
        """Map [rows,D] to [rows,H], preserving the latent feature IDs after TopK."""
        if type(k) is not int or not 1 <= k <= self.weight.shape[0]:
            raise ValueError("Invalid SPLADE-linear sparsity")
        codes = F.linear(inputs, self.weight, self.bias).relu().log1p()
        values, ids = codes.topk(k, dim=1)
        return torch.zeros_like(codes).scatter(1, ids, values)


def load_head(cfg: dict, device: torch.device) -> tuple[Head, dict, dict]:
    """Verify the published whole-bundle hash before reading safe tensors, never pickle or extract."""
    spec = cfg["linear"]
    path = data.path_value(spec["archive"])
    if data.digest(path) != spec["archive_sha256"]:
        raise ValueError("Changed Samuele handoff archive")
    with tarfile.open(path) as archive:
        payloads = {}
        for suffix in (
            "linear_splade/head.safetensors",
            "linear_splade/metadata.json",
            "canaries.safetensors",
        ):
            members = [
                m
                for m in archive.getmembers()
                if m.isfile() and (m.name == suffix or m.name.endswith("/" + suffix))
            ]
            if len(members) != 1:
                raise ValueError(f"Missing or ambiguous handoff member: {suffix}")
            payloads[suffix] = archive.extractfile(members[0]).read()
    meta = json.loads(payloads["linear_splade/metadata.json"])
    if (
        meta["name"] != "linear_splade"
        or meta["input_dim"] != cfg["embedding_dim"]
        or meta["output_dim"] != spec["hidden_dim"]
        or meta["similarity"] != "dot_product"
        or meta["checkpoint_sha256"] != spec["original_checkpoint_sha256"]
        or meta["inference_sha256"] != spec["sha256"]
    ):
        raise ValueError("SPLADE-linear checkpoint identity differs")
    import hashlib

    payload = payloads["linear_splade/head.safetensors"]
    if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
        raise ValueError("Changed SPLADE-linear inference weights")
    tensors = load(payload)
    if set(tensors) != {"weight", "bias"}:
        raise ValueError("Unexpected SPLADE-linear parameters")
    for key, shape in (
        ("weight", (spec["hidden_dim"], cfg["embedding_dim"])),
        ("bias", (spec["hidden_dim"],)),
    ):
        if (
            tuple(tensors[key].shape) != shape
            or tensors[key].dtype != torch.float32
            or not torch.isfinite(tensors[key]).all()
        ):
            raise ValueError(f"Invalid SPLADE-linear {key}")
    head = Head(tensors).to(device).eval()
    return head, meta, load(payloads["canaries.safetensors"])


@torch.inference_mode()
def representation(cfg: dict, rows: list[dict], k: int, device: torch.device) -> tuple:
    """Project cached [N,D] chunks outside timing; return raw-dot queries and one CSR corpus."""
    head, meta, samples = load_head(cfg, device)
    inputs = samples["inputs"].to(device)
    checked = []
    for budget in cfg["ks"]:
        codes = head(inputs, budget)
        expected = samples[f"linear_splade_k{budget}_scores"].to(device)
        torch.testing.assert_close(codes[:8] @ codes[8:].T, expected, rtol=1e-5, atol=1e-6)
        checked.append(budget)
    vectors, paths = data.load_vectors(cfg, rows, ("dense",))
    linear.check_inputs(vectors)
    prepared = {}
    for role in data.ROLES:
        chunks = []
        array = vectors["dense", role]
        for start in range(0, len(array), cfg["prepare_batch_size"]):
            batch = torch.from_numpy(
                np.array(array[start : start + cfg["prepare_batch_size"]], copy=True, order="C")
            ).to(device)
            codes = head(batch, k)
            if not torch.isfinite(codes).all():
                raise ValueError("Nonfinite SPLADE-linear codes")
            chunks.append(codes.to_sparse_csr() if role == "document" else codes)
        prepared[role] = data.join_csr_rows(chunks) if role == "document" else torch.cat(chunks)
    paths.append(str(data.path_value(cfg["linear"]["archive"])))
    return (
        prepared["query"],
        [prepared["document"]],
        paths,
        dict(
            metadata=meta,
            canaries=dict(passed=True, ks=checked),
            similarity="dot",
            normalization="none",
        ),
    )
