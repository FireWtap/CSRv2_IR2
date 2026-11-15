"""D-022: released text-loss semantics with safe TopK and many-to-many labels.

Keep the literal-equation implementation separate. Use the actual upstream
normalized_mse; extend label_based_cl's equality mask to query-group membership.
"""

import torch
from torch.nn import functional as F

from .upstream_sae import VerifiedCSR, _topk_relu, upstream_modules


class AuthorCSR(VerifiedCSR):
    def top_k(self, x, topk=None):
        k = self.topk if topk is None else topk
        latents = _topk_relu(x, k)
        # Released trainer counts each of its k / 4k / k forward calls.
        if self.training:
            with torch.no_grad():
                active = (latents > 1e-5).any(dim=0)
                self.stats_last_nonzero.masked_fill_(active, 0).add_(1)
        auxiliary = torch.zeros_like(x)
        if self.auxk:
            dead = self.stats_last_nonzero > self.dead_threshold
            auxiliary = _topk_relu(x * dead.to(x.dtype), self.auxk)
        return latents, auxiliary


def author_contrastive(first, second, positives, keys):
    """Original two-view, cosine/0.2 loss; singleton and duplicate identities work.

    On scalar-label data this is numerically/gradient equivalent to label_based_cl.
    For our many-to-many data, shared query membership replaces label equality.
    Unlabeled items retain their own identity and have a self-view positive.
    """
    n = len(first)
    if first.shape != second.shape or len(keys) != n or n == 0:
        raise ValueError("invalid contrastive views or keys")
    if positives.shape != (n, n) or positives.dtype != torch.bool:
        raise ValueError("invalid positive mask")
    if not torch.equal(positives, positives.T) or positives.device != first.device:
        raise ValueError("positive mask must be symmetric and on the same device")
    # Row shuffling can place repeated appearances of one item in the same batch.
    identity_ids = {}
    ids = torch.tensor(
        [identity_ids.setdefault(tuple(key), len(identity_ids)) for key in keys],
        device=first.device,
    )
    same = positives | (ids[:, None] == ids[None, :])
    same = same.repeat(2, 2)
    z = F.normalize(torch.cat((first, second), dim=0), dim=-1)
    similarity = torch.exp(torch.einsum("if,jf->ij", z, z) / 0.2)
    pos_mask = same.float() - torch.eye(2 * n, device=z.device)
    neg_mask = (~same).float()
    pos = (similarity * pos_mask).sum(1).clamp(min=1e-8)
    neg = (similarity * neg_mask).sum(1).clamp(min=1e-8)
    return -torch.log(pos / (pos + neg)).mean()


def author_loss(model, batch, k, *, aux_coefficient=0.1, cl_coefficient=1.0):
    if torch.distributed.is_initialized():
        raise RuntimeError("author-loss wrapper supports one process")
    if k < 1 or 4 * k > model.encoder.out_features:
        raise ValueError("k and 4k must fit the latent capacity")
    x = batch["embeddings"].detach()
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite embeddings")
    model.topk = k
    _, _, z1, reconstruction, auxiliary = model(x)
    _, _, _, reconstruction_4k, _ = model(x, topk=4 * k)
    residual = x - reconstruction.detach() + model.pre_bias.detach()
    # Upstream nan_to_num(0) returns zero at zero variance but leaves NaN
    # gradients. Handle this degenerate corner before dividing, retaining its
    # finite-input semantics and exact original function for positive variance.
    variance = F.mse_loss(residual, residual.mean(0).expand_as(residual))
    auxiliary_loss = (
        upstream_modules()[1].normalized_mse(auxiliary, residual, F.mse_loss)
        if model.auxk and variance.item() > 0
        else auxiliary.sum() * 0
    )
    contrastive = z1.sum() * 0
    if cl_coefficient:
        _, _, z2, _, _ = model(x)
        contrastive = author_contrastive(z1, z2, batch["positive_mask"], batch["keys"])
    losses = dict(
        reconstruction=F.mse_loss(reconstruction, x),
        reconstruction_4k=F.mse_loss(reconstruction_4k, x),
        auxiliary=auxiliary_loss,
        supervised=contrastive,
    )
    losses["total"] = (
        losses["reconstruction"]
        + 0.125 * losses["reconstruction_4k"]
        + aux_coefficient * losses["auxiliary"]
        + cl_coefficient * losses["supervised"]
    )
    if not torch.isfinite(losses["total"]):
        raise FloatingPointError("nonfinite author objective")
    return losses
