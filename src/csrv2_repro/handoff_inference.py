"""Portable inference for the three frozen heads; only torch and safetensors required.

Input: fp32, L2-normalized original Qwen3-Embedding-4B vectors, shape [N, 2560].
Sparse coordinates retain their original indices. No backbone or training is included.
"""

from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


class FrozenHead(nn.Module):
    def __init__(self, kind, tensors):
        super().__init__()
        if kind not in {"csrv2_linear", "linear_mrl", "linear_splade"}:
            raise ValueError(f"Unknown head: {kind}")
        self.kind = kind
        required = {"weight"}
        if kind == "csrv2_linear":
            required |= {"pre_bias", "latent_bias"}
        elif kind == "linear_splade":
            required.add("bias")
        if set(tensors) != required:
            raise ValueError("Unexpected inference tensor keys")
        for name, value in tensors.items():
            self.register_buffer(name, value)
        self.hidden_dim, self.input_dim = self.weight.shape

    def forward(self, features, max_active_dims=None):
        x = features["sentence_embedding"] if isinstance(features, dict) else features
        k = max_active_dims
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= self.hidden_dim:
            raise ValueError("k must be an integer within the representation width")
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Expected [N, {self.input_dim}] input")
        if self.kind == "csrv2_linear":
            z = F.linear(x - self.pre_bias, self.weight, self.latent_bias)
            values, indices = z.topk(k, dim=-1)
            z = F.relu(torch.zeros_like(z).scatter(-1, indices, values))
        elif self.kind == "linear_mrl":
            z = F.linear(x, self.weight)
            z = F.pad(z[:, :k], (0, self.hidden_dim - k))
        else:
            z = torch.log1p(F.relu(F.linear(x, self.weight, self.bias)))
            values, indices = z.topk(k, dim=-1)
            z = torch.zeros_like(z).scatter(-1, indices, values)
        return {"sentence_embedding": z} if isinstance(features, dict) else z

    @torch.inference_mode()
    def encode(self, x, k):
        """Return fixed-width codes; MRL's trailing zero columns may be omitted."""
        return self(x, max_active_dims=k)

    @torch.inference_mode()
    def similarity(self, queries, documents):
        if self.kind == "linear_splade":
            return queries @ documents.T
        return F.normalize(queries, dim=-1) @ F.normalize(documents, dim=-1).T


def load_head(folder, device="cpu"):
    """Load one exported model directory, verifying the tensor-file checksum."""
    import hashlib

    folder = Path(folder)
    metadata = json.loads((folder / "metadata.json").read_text())
    path = folder / "head.safetensors"
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    if checksum != metadata["inference_sha256"]:
        raise ValueError("Inference checkpoint checksum mismatch")
    return FrozenHead(metadata["name"], load_file(path)).to(device).eval()
