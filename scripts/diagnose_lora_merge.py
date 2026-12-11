"""Compare base, unmerged and merged encoders without changing production artifacts."""

from __future__ import annotations

import argparse
import gc
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from peft.tuners.tuners_utils import BaseTunerLayer

from csrv2_repro.performance import data, encoding, measurement

CONDITIONS = ("base", "unmerged", "merged")
BATCHES, ROUNDS, WARMUP, SEED = 256, 3, 50, 42


def adapter_layers(model: torch.nn.Module) -> list:
    """Find actual adapter layers rather than assuming a PeftModel wrapper exists."""
    return [
        (name, layer) for name, layer in model.named_modules() if isinstance(layer, BaseTunerLayer)
    ]


@torch.no_grad()
def merge_lora(model: torch.nn.Module) -> int:
    """Merge through PEFT's checked API and replace wrappers with their base layers."""
    layers = adapter_layers(model)
    if not layers:
        raise ValueError("No LoRA layers loaded")
    for name, layer in layers:
        if (
            not hasattr(layer, "lora_A")
            or layer.merged
            or layer.disable_adapters
            or len(layer.active_adapters) != 1
        ):
            raise ValueError(f"Unexpected adapter state: {name}")
        layer.merge(safe_merge=True)
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, layer.get_base_layer())
    if adapter_layers(model):
        raise AssertionError("Adapter wrappers remain after merging")
    return len(layers)


@torch.inference_mode()
def check_output(actual: torch.Tensor, expected: torch.Tensor, sae, k: int) -> dict:
    """Check cached vectors, SAE projections and top-k scores, recording tied support changes."""
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    result = dict(
        embedding_max_error=float((actual - expected).abs().max()),
        minimum_cosine=float(torch.nn.functional.cosine_similarity(actual, expected).min()),
        sparse_max_error=0.0,
        sparse_support_changed_rows=0,
    )
    if sae is not None:
        expected_pre = sae.encode_pre_act(sae.preprocess(expected)[0])
        actual_pre = sae.encode_pre_act(sae.preprocess(actual)[0])
        torch.testing.assert_close(actual_pre, expected_pre, atol=2e-5, rtol=2e-5)
        ref = sae({"sentence_embedding": expected}, max_active_dims=k)["sentence_embedding"]
        out = sae({"sentence_embedding": actual}, max_active_dims=k)["sentence_embedding"]
        # Different coordinates at near-tied cutoffs are reported, not silently hidden.
        ids = out.topk(k, dim=1).indices
        selected = expected_pre.relu().gather(1, ids).sort(dim=1, descending=True).values
        torch.testing.assert_close(
            selected, expected_pre.relu().topk(k, dim=1).values, atol=2e-5, rtol=2e-5
        )
        result.update(
            sparse_max_error=float((out - ref).abs().max()),
            sparse_support_changed_rows=int(((out != 0) != (ref != 0)).any(dim=1).sum()),
        )
    return result


def paired_summary(samples: list[dict]) -> dict:
    """Bootstrap distinct paired batches after averaging their repeated measurements."""
    table = {name: {} for name in CONDITIONS}
    for row in samples:
        table[row["condition"]].setdefault(row["batch"], []).append(row["wall_ms"])
    keys = sorted(table["base"])
    if not keys or any(set(table[name]) != set(keys) for name in CONDITIONS):
        raise ValueError("Incomplete paired batches")
    if any(len(table[name][key]) != ROUNDS for name in CONDITIONS for key in keys):
        raise ValueError("Incomplete timing rounds")
    values = {name: np.array([np.mean(table[name][key]) for key in keys]) for name in CONDITIONS}
    indices = np.random.default_rng(SEED).integers(0, len(keys), (5000, len(keys)))
    comparisons = {}
    for left, right in (("unmerged", "merged"), ("unmerged", "base"), ("merged", "base")):
        delta = values[left] - values[right]
        comparisons[f"{left}_minus_{right}"] = dict(
            mean_ms=float(delta.mean()),
            ci95_ms=np.percentile(delta[indices].mean(1), [2.5, 97.5]).tolist(),
        )
    return dict(
        means_ms={name: float(x.mean()) for name, x in values.items()},
        paired_differences=comparisons,
        independent_units=len(keys),
        repeats_per_batch=ROUNDS,
        scope="Conditional on sampled original batches and this allocation; not a new measured 1M encoding time.",
    )


@torch.inference_mode()
def run(cfg: dict, output: Path) -> None:
    """Measure three counterbalanced condition blocks per round, one loaded model at a time."""
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_properties(device)
    if (
        torch.cuda.device_count() != 1
        or "A100" not in gpu.name
        or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30
    ):
        raise RuntimeError("Expected one A100 40 GB")
    torch.set_float32_matmul_precision("highest")
    if cfg["dtype"] != "float32" or cfg["max_seq_length"] != 512 or cfg["encoding_k"] != 2:
        raise ValueError("Diagnostic requires the original FP32/512-token/k2 protocol")
    deadline = float(os.environ.get("SLURM_JOB_END_TIME", time.time() + 3600)) - 90
    rows = data.load_rows(cfg)
    vectors, paths = data.load_vectors({**cfg, "embedding_source": "encoded"}, rows)
    docs = [row for row in rows if row["role"] == "document"]
    del rows
    if len({row["task"] for row in docs}) != 1 or cfg["encoding_batch_size"] != 8:
        raise ValueError("Diagnostic expects original single-task eight-document batches")
    rng = np.random.default_rng(SEED)
    starts = rng.choice(len(docs) // 8, BATCHES, replace=False) * 8
    inputs = [[row["text"] for row in docs[start : start + 8]] for start in starts]
    prompt = data.prompt_for(cfg, docs[0]["task"], "document")
    result = dict(
        status="running",
        protocol=dict(batches=BATCHES, rounds=ROUNDS, warmup=WARMUP, seed=SEED),
        config=cfg,
        provenance=data.provenance(cfg),
        input_files=paths,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        encoder_sha256=data.digest(Path(encoding.__file__)),
        gpu=gpu.name,
        matmul_precision=torch.get_float32_matmul_precision(),
        tf32=torch.backends.cuda.matmul.allow_tf32,
        selected_batches=[
            dict(start=int(s), ids=[row["id"] for row in docs[s : s + 8]]) for s in starts
        ],
        samples=[],
        blocks=[],
        correctness=[],
    )
    del docs
    path = output / "summary.json"
    measurement.save(path, result)
    try:
        for round_id in range(ROUNDS):
            order = CONDITIONS[round_id:] + CONDITIONS[:round_id]
            batch_order = rng.permutation(BATCHES)
            for condition in order:
                if time.time() >= deadline:
                    raise TimeoutError("Allocation deadline reached")
                name = "dense" if condition == "base" else "csrv2"
                start = time.perf_counter()
                loader = (
                    Path(os.environ.get("SCRATCH_ROOT", "outputs"))
                    / "e7"
                    / "lora_merge_diagnostic_loader"
                )
                backbone, sae = encoding.load_backbone(cfg, name, device, loader)
                load_seconds = time.perf_counter() - start
                layers = adapter_layers(backbone[0].auto_model)
                if (condition == "base" and layers) or (condition != "base" and not layers):
                    raise AssertionError("Wrong adapter state")
                if any(layer.merged or layer.disable_adapters for _, layer in layers):
                    raise AssertionError("Expected active, unmerged checkpoint adapters")
                start = time.perf_counter()
                merged_count = merge_lora(backbone[0].auto_model) if condition == "merged" else 0
                measurement.sync(device)
                block = dict(
                    round=round_id,
                    condition=condition,
                    load_seconds=load_seconds,
                    merge_seconds=time.perf_counter() - start,
                    loaded_adapter_layers=len(layers),
                    remaining_adapter_layers=len(adapter_layers(backbone[0].auto_model)),
                    merged_layers=merged_count,
                )
                del layers  # Do not retain removed LoRA weights in merged memory measurements.
                # Validate every sampled batch in the first round before timing that condition.
                for i in range(BATCHES if round_id == 0 else 1):
                    if time.time() >= deadline:
                        raise TimeoutError("Allocation deadline reached during correctness checks")
                    dense, _ = encoding.encode_batch(backbone, sae, inputs[i], prompt, cfg, device)
                    expected = torch.as_tensor(
                        np.array(vectors[name, "document"][starts[i] : starts[i] + 8]),
                        device=device,
                    )
                    checked = check_output(dense, expected, sae, cfg["encoding_k"])
                    result["correctness"].append(
                        dict(round=round_id, condition=condition, batch=i, **checked)
                    )
                    del dense, expected
                for _ in range(WARMUP):
                    dense, _ = encoding.encode_batch(backbone, sae, inputs[0], prompt, cfg, device)
                    del dense
                for i in batch_order:
                    if time.time() >= deadline:
                        raise TimeoutError("Allocation deadline reached")
                    dense, stats = encoding.encode_batch(
                        backbone, sae, inputs[i], prompt, cfg, device
                    )
                    result["samples"].append(
                        dict(round=round_id, condition=condition, batch=int(i), **stats)
                    )
                    del dense
                result["blocks"].append(block)
                measurement.save(path, result)
                print(f"Finished round {round_id + 1}/{ROUNDS}: {condition}", flush=True)
                del backbone, sae
                gc.collect()
                torch.cuda.empty_cache()
        result["paired"] = paired_summary(result["samples"])
        result["phases"] = {
            name: measurement.summarize([s for s in result["samples"] if s["condition"] == name])
            for name in CONDITIONS
        }
        result["per_round_wall_ms"] = {
            name: [
                float(
                    np.mean(
                        [
                            s["wall_ms"]
                            for s in result["samples"]
                            if s["condition"] == name and s["round"] == r
                        ]
                    )
                )
                for r in range(ROUNDS)
            ]
            for name in CONDITIONS
        }
        result["status"] = "complete"
        lines = [
            "| Condition | Wall ms/batch | Backbone ms | SAE ms | Peak GiB |",
            "|---|---:|---:|---:|---:|",
        ]
        for name in CONDITIONS:
            samples = [s for s in result["samples"] if s["condition"] == name]
            phases = result["phases"][name]
            lines.append(
                f"| {name} | {phases['wall_ms']['mean']:.3f} | {phases['model_forward_stream_ms']['mean']:.3f} | {phases.get('sae_stream_ms', {}).get('mean', 0):.3f} | {max(s['peak_allocated_bytes'] for s in samples) / 2**30:.2f} |"
            )
        (output / "table.md").write_text("\n".join(lines) + "\n")
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        measurement.save(path, result)


def main() -> None:
    """Run only the isolated diagnostic, with no model or vector writes to production paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/E7_encoding.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/E7/lora_merge_diagnostic"))
    args = parser.parse_args()
    run(data.load_config(args.config), args.output)


if __name__ == "__main__":
    main()
