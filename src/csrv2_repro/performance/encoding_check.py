"""Small real-checkpoint save/resume guard, run inside the full encoding allocation."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import data, encoding


def release_models() -> None:
    """Release cyclic model references before another guard pass loads its checkpoint."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_resume(cfg: dict) -> dict:
    """Compare uninterrupted and one-batch-interrupted artifacts on identical real texts."""
    start = time.perf_counter()
    rows = data.load_rows(cfg)
    count = cfg["encoding_batch_size"] + 1  # One full batch and one partial batch per role.
    sample = [row for role in data.ROLES for row in [r for r in rows if r["role"] == role][:count]]
    del rows
    root = data.path_value(cfg["artifact_dir"]).with_name(
        Path(cfg["artifact_dir"]).name + "_resume_check"
    )
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.jsonl"
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sample)
    if manifest.exists() and manifest.read_text() != content:
        raise ValueError("Existing resume-check sample differs")
    manifest.write_text(content)
    small = {**cfg, "manifest": str(manifest), "encoding_warmup": 0, "marker_pairs": 1}
    for key in (
        "manifest_sha256",
        "expected_documents",
        "expected_queries",
        "check_resume_on_start",
    ):
        small.pop(key, None)
    reference_cfg = {**small, "artifact_dir": str(root / "reference")}
    resumed_cfg = {**small, "artifact_dir": str(root / "resumed")}
    encoding.run(reference_cfg)
    release_models()
    if not (root / "resumed" / "metadata.json").exists():
        partial = encoding.run(resumed_cfg, batch_limit=1)
        if partial.get("complete"):
            raise AssertionError("Resume guard did not stop before artifact completion")
        release_models()
    encoding.run(resumed_cfg)
    release_models()
    reference, _ = data.load_vectors(
        {**reference_cfg, "embedding_source": "encoded"}, sample, tuple(cfg["encoding_models"])
    )
    resumed, _ = data.load_vectors(
        {**resumed_cfg, "embedding_source": "encoded"}, sample, tuple(cfg["encoding_models"])
    )
    errors = {}
    for key in reference:
        np.testing.assert_allclose(resumed[key], reference[key], atol=2e-5, rtol=2e-5)
        errors["/".join(key)] = float(np.max(np.abs(resumed[key] - reference[key])))
    result = dict(
        status="passed",
        wall_seconds=time.perf_counter() - start,
        texts_per_role={role: sum(r["role"] == role for r in sample) for role in data.ROLES},
        max_absolute_errors=errors,
        atol=2e-5,
        rtol=2e-5,
        artifacts=str(root),
    )
    encoding.save(root / "summary.json", result)
    print(f"Save/resume guard passed in {result['wall_seconds']:.1f}s: {errors}", flush=True)
    return result
