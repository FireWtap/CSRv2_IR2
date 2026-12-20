"""Small independent checks before RQ2 GPU submissions."""

import pytest
import torch
from csrv2_repro.performance import rq2


@pytest.mark.parametrize("rep", ["native_mrl", *rq2.HEADS])
def test_projection_and_scoring(rep):
    g = torch.Generator().manual_seed(1227)

    def draw(*shape):
        return torch.randn(*shape, generator=g)

    x = draw(12, 72)
    w = dict(weight=draw(86, 72), pre_bias=draw(72), latent_bias=draw(86), bias=draw(86))
    for k in rq2.KS:
        z = rq2.encode(x, rep, w, k)
        if rep in ("native_mrl", "linear_mrl"):
            expected = (x if rep == "native_mrl" else x @ w["weight"].T)[:, :k]
        else:
            if rep == "linear_splade":
                logits = torch.log1p(torch.relu(x @ w["weight"].T + w["bias"]))
            else:
                logits = torch.relu((x - w["pre_bias"]) @ w["weight"].T + w["latent_bias"])
            cutoff = logits.sort(1, descending=True).values[:, k - 1 : k]
            expected = logits * (logits >= cutoff)
        if rep != "linear_splade":
            expected = expected / expected.norm(dim=1, keepdim=True).clamp(min=1e-12)
        torch.testing.assert_close(z, expected)
        torch.testing.assert_close(z[:4] @ z[4:].T, expected[:4] @ expected[4:].T)


def test_wrong_run_rejected(tmp_path):
    cfg = dict(
        representation="csrv2_linear",
        linear=dict(head_dir=str(tmp_path / "csrv2_linear_bs256_pat50"), metadata="unused"),
    )
    with pytest.raises(ValueError, match="Unverified"):
        rq2.load_head(cfg, torch.device("cpu"))
