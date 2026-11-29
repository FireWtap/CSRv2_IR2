"""SPLADE-style objective on pooled frozen vectors; coordinates are latent, not lexical."""

import torch
from torch import nn
from torch.nn import functional as F


def prune(z, k=None):
    """Keep at most k nonnegative coordinates, without normalization or renumbering."""
    if k is None:
        return z
    if not isinstance(k, int) or not 1 <= k <= z.shape[1]:
        raise ValueError("invalid sparsity budget")
    values, indices = z.topk(k, dim=1)
    return torch.zeros_like(z).scatter(1, indices, values)


class SpladeAdapter(nn.Module):
    def __init__(self, input_dim=2560, output_dim=10240):
        super().__init__()
        self.hidden_dim = output_dim
        self.projection = nn.Linear(input_dim, output_dim, bias=True)
        # PyTorch's default weight initialization; no random intercept on unit vectors.
        nn.init.zeros_(self.projection.bias)

    def forward(self, features, max_active_dims=None):
        x = features["sentence_embedding"] if isinstance(features, dict) else features
        z = torch.log1p(F.relu(self.projection(x)))
        z = prune(z, max_active_dims)
        return {"sentence_embedding": z} if isinstance(features, dict) else z


def flops(z):
    return z.abs().mean(dim=0).square().sum()


def contrastive_loss(q, d, positives):
    """Dot-product multi-positive CE, matching E10's mean-positive convention.

    No cosine normalization or temperature scaling. Reduces to original SPLADE's
    ranking loss when there is a single positive and the same candidate set.
    """
    if (
        positives.dtype != torch.bool
        or positives.shape != (len(q), len(d))
        or not positives.any(dim=1).all()
    ):
        raise ValueError("invalid positive mask")
    logp = F.log_softmax(q @ d.T, dim=1)
    return -(logp * positives).sum(1).div(positives.sum(1)).mean()


def sparse_loss(q, d, positives, lambda_q, lambda_d):
    rank, rq, rd = contrastive_loss(q, d, positives), flops(q), flops(d)
    return rank + lambda_q * rq + lambda_d * rd, (rank, rq, rd)


def regularization_scale(step, warmup_steps):
    if step < 0 or warmup_steps < 0:
        raise ValueError("negative scheduler input")
    return min(1.0, step / warmup_steps) ** 2 if warmup_steps else 1.0


def dot_similarity(a, b):
    return a @ b.T
