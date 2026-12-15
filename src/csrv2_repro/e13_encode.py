"""Frozen E9-compatible encoding with separate, authenticated inputs per split."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .common import load_config, upstream_prompts
from .e13_data import CONFIG, digest, fingerprint, load_rows, read, text_index, write


def runtime():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=CONFIG)
    p.add_argument("family")
    p.add_argument("manifest_hash")
    p.add_argument("target")
    args = p.parse_args()
    root = Path(os.environ["E13"])
    cfg = load_config(args.config)
    manifest = read(root / "data" / args.family / "manifest.json", args.manifest_hash)
    if (
        manifest["family"] != args.family
        or list(manifest["tasks"]) != cfg["tasks"][args.family]
        or manifest["config_sha256"] != fingerprint(cfg)
    ):
        raise ValueError("unexpected task, config or split")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("expected GPU")
    return root, cfg, manifest, args.target


def provenance(cfg, manifest):
    return dict(
        git_commit=os.environ["TRAIN_COMMIT"],
        upstream_commit=os.environ["UPSTREAM_COMMIT"],
        slurm_job_id=os.environ["SLURM_JOB_ID"],
        config=cfg,
        manifest_sha256=fingerprint(manifest),
        gpu=torch.cuda.get_device_name(),
    )


def inputs(root, manifest, name, split):
    family = manifest["family"]
    rows = load_rows(root / "data", manifest, name, split)
    texts, indices = text_index(rows, family)
    if fingerprint(upstream_prompts()[name]) != manifest["tasks"][name]["prompt_sha256"]:
        raise ValueError("prompt changed")
    path = root / "cache" / fingerprint(manifest) / name / f"{split}.npy"
    return texts, indices, path


def cached(root, manifest, name, split, cfg):
    texts, rows, path = inputs(root, manifest, name, split)
    if not rows:
        return rows, None, None
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if (
        meta["texts_sha256"] != fingerprint(texts)
        or meta["vectors_sha256"] != digest(path)
        or meta["manifest_sha256"] != fingerprint(manifest)
        or meta["config"] != cfg
        or (meta["task"], meta["split"]) != (name, split)
    ):
        raise ValueError(f"unverified {path}")
    x = np.load(path, mmap_mode="c", allow_pickle=False)
    if x.shape != (len(texts), cfg["width"]) or x.dtype != np.float32:
        raise ValueError("wrong cache shape or dtype")
    return rows, x, meta


def verify_model(root, cfg):
    reference = json.loads(Path(cfg["model_checksums"]).read_bytes())
    for key in ("model", "revision"):
        if reference["dense_config"][key] != cfg[key]:
            raise ValueError(key)
    for name, h in reference["model_snapshot_files"].items():
        if digest(root / "qwen" / name) != h:
            raise ValueError(f"wrong backbone file {name}")


def encode(model, texts, name, cfg, dest):
    # Length sort within each chunk is handled by SentenceTransformer.
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npy")
    x = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.float32, shape=(len(texts), cfg["width"])
    )
    for role in (False, True):
        ids = [i for i, (doc, _) in enumerate(texts) if doc == role]
        for start in range(0, len(ids), 8192):
            ix = ids[start : start + 8192]
            y = model.encode(
                [texts[i][1] for i in ix],
                prompt=None if role else upstream_prompts()[name],
                batch_size=cfg["encode_batch"],
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            if (
                y.dtype != np.float32
                or not np.isfinite(y).all()
                or not np.allclose(np.linalg.norm(y, axis=1), 1, atol=1e-4)
            ):
                raise ValueError("bad frozen vectors")
            x[ix] = y
            print(name, dest.name, role, start + len(ix), len(ids), flush=True)
    x.flush()
    del x
    tmp.replace(dest)


def main():
    root, cfg, manifest, target = runtime()
    verify_model(root, cfg)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(root / "qwen"),
        device="cuda",
        local_files_only=True,
        model_kwargs={"torch_dtype": torch.float32},
        tokenizer_kwargs={"padding_side": "left"},
    )
    model.max_seq_length = cfg["max_seq_length"]
    if model.tokenizer.padding_side != "left" or next(model.parameters()).dtype != torch.float32:
        raise ValueError("backbone protocol mismatch")
    for pos in map(int, target.split(",")):
        name = list(manifest["tasks"])[pos]
        for split in ("train", "test"):
            texts, _, path = inputs(root, manifest, name, split)
            if not texts:
                continue
            if path.with_suffix(".json").exists():
                cached(root, manifest, name, split, cfg)
                continue
            encode(model, texts, name, cfg, path)
            write(
                path.with_suffix(".json"),
                dict(
                    provenance(cfg, manifest),
                    task=name,
                    split=split,
                    texts_sha256=fingerprint(texts),
                    vectors_sha256=digest(path),
                    vectors=len(texts),
                ),
            )


if __name__ == "__main__":
    main()
