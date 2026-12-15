"""Selected CSRv2-linear head on cached original Qwen vectors; no backbone inference."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from safetensors.torch import load_file
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder
from torch.nn import functional as F

from . import data, measurement


def load_head(cfg: dict, device: torch.device) -> tuple[SparseAutoEncoder, dict]:
    """Verify portable inference tensors and copy the three parameters into the standard SAE."""
    spec = cfg["linear"]
    root = data.path_value(spec["head_dir"])
    for name, key in (("head.safetensors", "sha256"), ("metadata.json", "metadata_sha256")):
        if data.digest(root / name) != spec[key]:
            raise ValueError(f"Changed linear head file: {root / name}")
    meta = json.loads((root / "metadata.json").read_text())
    if (
        meta["name"] != "csrv2_linear"
        or meta["input_dim"] != cfg["embedding_dim"]
        or meta["output_dim"] != spec["hidden_dim"]
        or meta["similarity"] != "cosine"
        or meta["checkpoint_sha256"] != spec["original_checkpoint_sha256"]
    ):
        raise ValueError("Linear head identity differs from the selected reproduction")
    weights = load_file(root / "head.safetensors", device="cpu")
    if set(weights) != {"weight", "pre_bias", "latent_bias"}:
        raise ValueError("Unexpected portable linear head tensors")
    expected = {
        "weight": (spec["hidden_dim"], cfg["embedding_dim"]),
        "pre_bias": (cfg["embedding_dim"],),
        "latent_bias": (spec["hidden_dim"],),
    }
    for name, value in weights.items():
        if (
            value.shape != expected[name]
            or value.dtype != torch.float32
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid linear parameter: {name}")
    sae = (
        SparseAutoEncoder(
            input_dim=cfg["embedding_dim"],
            hidden_dim=spec["hidden_dim"],
            k=2,
            k_aux=0,
            normalize=False,
        )
        .to(device)
        .eval()
    )
    with torch.no_grad():
        sae.encoder.weight.copy_(weights["weight"])
        sae.pre_bias.copy_(weights["pre_bias"])
        sae.latent_bias.copy_(weights["latent_bias"])
    sae.requires_grad_(False)
    return sae, dict(metadata=meta, inference_sha256=spec["sha256"], head_dir=str(root))


@torch.inference_mode()
def verify_canaries(cfg: dict, sae: SparseAutoEncoder, device: torch.device) -> dict:
    """Compare all supplied cosine-score canaries and an independent projection formula."""
    spec = cfg["linear"]
    path = data.path_value(spec["head_dir"]) / "canaries.safetensors"
    if data.digest(path) != spec["canaries_sha256"]:
        raise ValueError("Changed exported canary vectors")
    samples = load_file(path, device=str(device))
    inputs = samples["inputs"]
    checked, error = [], 0.0
    for key, expected in samples.items():
        if not key.startswith("csrv2_linear_k"):
            continue
        k = int(key.removeprefix("csrv2_linear_k").removesuffix("_scores"))
        actual = sae({"sentence_embedding": inputs}, max_active_dims=k)["sentence_embedding"]
        pre = F.linear(inputs - sae.pre_bias, sae.encoder.weight, sae.latent_bias)
        values, ids = pre.topk(k, dim=1)
        reference = torch.zeros_like(pre).scatter(1, ids, values).relu()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        normalized = F.normalize(actual, dim=1)
        scores = normalized[:8] @ normalized[8:].T
        torch.testing.assert_close(scores, expected, rtol=1e-5, atol=1e-6)
        error = max(error, float((scores - expected).abs().max()))
        checked.append(k)
    if not set(cfg["ks"]).issubset(checked):
        raise ValueError("Missing canaries for requested inference budgets")
    return dict(
        passed=True,
        ks=sorted(checked),
        device=str(device),
        max_score_error=error,
        formula_exact=True,
        vectors=len(inputs),
    )


def check_inputs(vectors: dict) -> None:
    """Check the original-Qwen unit-vector contract without modifying cached inputs."""
    for role in data.ROLES:
        values = vectors["dense", role]
        sample = np.asarray(values[np.linspace(0, len(values) - 1, 16, dtype=int)])
        if values.dtype != np.float32 or sample.shape[1] != 2560:
            raise ValueError("Linear head requires original FP32 Qwen2560 vectors")
        np.testing.assert_allclose(np.linalg.norm(sample, axis=1), 1.0, atol=1e-5, rtol=1e-5)


def run(config: Path) -> None:
    """Prepare/check each k once, then use the unchanged timing and quality worker."""
    from . import benchmark

    cfg = data.load_config(config)
    benchmark.validate_config(cfg)
    if cfg.get("representation") != "csrv2_linear" or "qrels" not in cfg:
        raise ValueError("This entry point is only for the CSRv2-linear Pareto")
    root = data.RESULTS / "E7" / cfg["run_name"]
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    archive = root / "sources"
    archive.mkdir()
    package = Path(__file__).parent
    for path in package.glob("*.py"):
        shutil.copy2(path, archive / path.name)
    shutil.copy2(config, archive / config.name)
    state = dict(
        schema_version=2,
        experiment="benchmark",
        units="ms per query batch",
        status="benchmarking",
        protocol=cfg,
        provenance=data.provenance(cfg),
        source_sha256={p.name: data.digest(p) for p in package.glob("*.py")},
        cases=[],
    )
    deadline = float(os.environ.get("PERFORMANCE_DEADLINE", time.time() + cfg["max_seconds"]))
    measurement.save(root / "summary.json", state)
    try:
        for i, case in enumerate(benchmark.cases(cfg)):
            if time.time() >= deadline:
                raise RuntimeError("Budget exhausted before next linear case")
            path = root / f"case_{i:03d}.json"
            row = dict(case=case, status="initializing", file=path.name)
            state["cases"].append(row)
            measurement.save(root / "summary.json", state)
            print(
                f"Linear {i + 1}/{len(cfg['ks'])}: {case}; inline checks before measurement",
                flush=True,
            )
            case_start = time.perf_counter()
            benchmark.worker(cfg, case, path, False, False)
            result = json.loads(path.read_text())
            row.update(
                {
                    key: value
                    for key, value in result.items()
                    if key not in ("samples", "profile_samples")
                }
            )
            row["complete_case_seconds"] = time.perf_counter() - case_start
            if row["status"] != "complete":
                raise RuntimeError(f"Incomplete linear case: {path}")
            measurement.save(root / "summary.json", state)
            gc.collect()
            torch.cuda.empty_cache()
        state["quality"] = {
            benchmark.representation_name(cfg, row["case"]): row["quality"]
            for row in state["cases"]
        }
        state.update(status="complete", quality_expected=len(cfg["ks"]))
    except Exception as error:
        if state["cases"]:
            failed_path = root / state["cases"][-1]["file"]
            if failed_path.exists():
                result = json.loads(failed_path.read_text())
                state["cases"][-1].update(
                    {
                        key: value
                        for key, value in result.items()
                        if key not in ("samples", "profile_samples")
                    }
                )
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        measurement.save(root / "summary.json", state)


def main() -> None:
    """Check the selected CPU head or run the six inline-validated GPU cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--check-head", action="store_true")
    args = parser.parse_args()
    if args.check_head:
        torch.set_num_threads(4)
        cfg = data.load_config(args.config)
        sae, _ = load_head(cfg, torch.device("cpu"))
        print(json.dumps(verify_canaries(cfg, sae, torch.device("cpu"))), flush=True)
    else:
        run(args.config)


if __name__ == "__main__":
    main()
