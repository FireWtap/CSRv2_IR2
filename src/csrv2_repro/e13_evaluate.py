"""Score immutable E13 final checkpoints at the five Table 1 budgets."""

import json
import math

import numpy as np
import torch

from .e13_data import digest, fingerprint, task_for, write
from .e13_encode import cached, provenance, runtime
from .e13_train import make_model, run_dir


class Lookup:
    """MTEB requests integer row keys instead of raw text after encoding."""

    def __init__(self, x):
        self.x = x

    def encode(self, ids, **kwargs):
        return self.x[np.asarray(ids, dtype=np.int64)]

    def similarity(self, a, b):
        from sentence_transformers.util import cos_sim

        return cos_sim(torch.as_tensor(a), torch.as_tensor(b))


@torch.inference_mode()
def project(model, method, x, k):
    device = next(model.parameters()).device
    result = []
    for i in range(0, len(x), 1024):
        z = torch.as_tensor(x[i : i + 1024], device=device)
        if method == "linear_mrl":
            out = model(z)[:, :k]
        elif method == "linear_splade":
            out = model(z, max_active_dims=k)
        elif method == "csrv2_linear":
            out = model.encode(z, k=k)
        else:
            raise ValueError(method)
        if not torch.isfinite(out).all() or (out.count_nonzero(dim=1) > k).any():
            raise ValueError("invalid projection")
        result.append(out.cpu().numpy())
    return np.concatenate(result)


def score(task, family, meta, test, x, train=None, train_x=None):
    if family == "classification":
        # Explicit row offset separates independent train and test dictionaries.
        data = {
            "train": {"text": [r[0] for r in train], "label": [r[1] for r in train]},
            "test": {"text": [r[0] + len(train_x) for r in test], "label": [r[1] for r in test]},
        }
        model = Lookup(np.concatenate([train_x, x]))
        return task._evaluate_subset(model, data)["accuracy"]
    if family == "clustering":
        from datasets import Dataset

        # Restore attributes set by dataset_transform (e.g. StackExchange).
        task.max_fraction_of_documents_to_embed = meta["fraction"]
        task.max_document_to_embed = meta["maximum"]
        ds = Dataset.from_dict({"sentences": [r[0] for r in test], "labels": [r[1] for r in test]})
        return task._evaluate_subset(Lookup(x), ds)["v_measure"]
    if family == "reranking":
        data = [
            dict(query=str(q), positive=list(map(str, p)), negative=list(map(str, n)))
            for q, p, n in test
        ]
        return task._evaluate_subset(Lookup(x), data)["map"]
    # Compute only the requested MTEB cosine metrics, with bounded pair memory.
    from sklearn.metrics.pairwise import paired_cosine_distances
    from sklearn.metrics import average_precision_score
    from scipy.stats import spearmanr

    a, b, y = zip(*test, strict=True)
    scores = np.concatenate(
        [
            1 - paired_cosine_distances(x[list(a[i : i + 1024])], x[list(b[i : i + 1024])])
            for i in range(0, len(test), 1024)
        ]
    )
    if family == "pair_classification":
        return average_precision_score(y, scores)
    if family == "sts":
        # MTEB applies an increasing affine transform to gold values before ranking.
        return spearmanr(y, scores).statistic
    raise ValueError(family)


def evaluate(root, cfg, manifest, method, output):
    log = json.loads((output / "training.json").read_bytes())
    ckpt = output / "final.pth"
    if digest(ckpt) != log["checkpoint_sha256"]:
        raise ValueError("wrong checkpoint hash")
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    family = manifest["family"]
    info = saved["info"]
    if (
        info["manifest_sha256"] != fingerprint(manifest)
        or info["method"] != method
        or info["family"] != family
        or info["config"] != cfg
        or len(log["history"]) != cfg["epochs"]
        or saved["steps"] != cfg["epochs"] * info["steps_per_epoch"]
        or saved["steps"] != log["steps"]
    ):
        raise ValueError("wrong model, data or budget")
    model = make_model(cfg, method)
    model.load_state_dict(saved["model"], strict=True)
    model.eval().cuda()
    result = dict(
        provenance(cfg, manifest),
        family=family,
        method=method,
        metric=cfg["metrics"][family],
        checkpoint_sha256=log["checkpoint_sha256"],
        steps=saved["steps"],
        tasks={},
        protocol="grouped_holdout"
        if family in {"pair_classification", "clustering"}
        else "official_test",
    )
    for name, meta in manifest["tasks"].items():
        test, x, receipt = cached(root, manifest, name, "test", cfg)
        train = train_x = None
        if family == "classification":
            train, train_x, train_receipt = cached(root, manifest, name, "train", cfg)
            if info["train_sha256"][name] != train_receipt["vectors_sha256"]:
                raise ValueError("probe train source changed")
        row = {"test_vectors_sha256": receipt["vectors_sha256"], "scores": {}, "zero_vectors": {}}
        for k in cfg["budgets"]:
            task = task_for(name, cfg)
            z = project(model, method, x, k)
            probe = project(model, method, train_x, k) if train_x is not None else None
            value = float(score(task, family, meta, test, z, train, probe)) * 100
            if not math.isfinite(value):
                raise ValueError(f"undefined {name} score at {k}")
            row["scores"][str(k)] = value
            row["zero_vectors"][str(k)] = int((~z.any(axis=1)).sum())
            print(name, method, k, value, flush=True)
            del z, probe
        result["tasks"][name] = row
        write(output / "partial.json", result)
    result["means"] = {
        str(k): float(np.mean([r["scores"][str(k)] for r in result["tasks"].values()]))
        for k in cfg["budgets"]
    }
    write(output / "evaluation.json", result)
    print(result["means"], flush=True)


if __name__ == "__main__":
    root, cfg, manifest, method = runtime()
    evaluate(root, cfg, manifest, method, run_dir(root, manifest, method))
