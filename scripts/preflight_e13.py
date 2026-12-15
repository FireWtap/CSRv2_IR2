"""Validate actual E13 train-only sampling and small CPU gradients before submission."""

import json
import os
from pathlib import Path

import torch

from csrv2_repro.common import load_config, provenance, write_json
from csrv2_repro.e13_data import CONFIG, METHODS, load_rows, read, text_index
from csrv2_repro.e13_train import Supervision, make_model, objective


def main():
    cfg = load_config(CONFIG)
    root = Path(os.environ["E13"]) / "data"
    audit = json.loads(Path("results/E13/splits.json").read_bytes())["families"]
    result = dict(provenance=provenance(cfg), families={})
    small = dict(cfg, width=24, latent=64, csr_initial_k=8, csr_aux_k=8, budgets=[2, 4, 16, 24])
    for family in cfg["tasks"]:
        h = audit[family]["manifest_sha256"]
        manifest = read(root / family / "manifest.json", h)
        pool = Supervision()
        offset = 0
        for name in manifest["tasks"]:
            rows = load_rows(root, manifest, name, "train")
            if not rows:
                continue
            texts, idx = text_index(rows, family)
            pool.add(name, family, idx, offset, cfg["sts_threshold"])
            offset += len(texts)
        assert set(pool.appearances) == set(range(offset))
        stats = dict(
            manifest_sha256=h,
            train_vectors=offset,
            csr_rows=len(pool.appearances),
            anchors={n: len(v) for n, v in pool.pools.items()},
            methods={},
        )
        torch.manual_seed(cfg["seed"])
        vectors = torch.nn.functional.normalize(torch.randn(offset, small["width"]))
        for method in METHODS:
            csr = method == "csrv2_linear"
            steps = pool.steps(csr, cfg)
            n = 0
            seen = 0
            for batch in pool.batches(csr, cfg, 0):
                n += 1
                q, d = batch
                seen += len(q)
                if d is not None:
                    assert len(d) == len(set(d)) and min(d) >= 0 and max(d) < offset
                    assert pool.mask(q, d).any(1).all()
                if n == 1:
                    model = make_model(small, method)
                    loss = objective(
                        model, method, small, pool, vectors, batch, 0, steps * cfg["epochs"]
                    )["total"]
                    loss.backward()
                    assert torch.isfinite(loss) and all(
                        torch.isfinite(p.grad).all() for p in model.parameters()
                    )
                    assert sum(p.grad.norm().item() for p in model.parameters()) > 0
            assert n == steps and seen == (
                len(pool.appearances) if csr else sum(stats["anchors"].values())
            )
            stats["methods"][method] = dict(
                steps_per_epoch=n, steps=n * cfg["epochs"], finite_gradient=True
            )
        print(family, stats, flush=True)
        result["families"][family] = stats
    write_json(Path("results/E13/preflight.json"), result)


if __name__ == "__main__":
    main()
