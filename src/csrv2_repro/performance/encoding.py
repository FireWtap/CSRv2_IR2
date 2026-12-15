"""Pinned, resumable raw-text encoding with disk I/O outside measured forwards.

The journal commits a batch only after its array has been flushed. Resume may
repeat an interrupted batch but never a committed one. This is inference only.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, SparseEncoder
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from . import data, measurement
from .measurement import save


def model_snapshot(spec: dict) -> str:
    """Resolve an exact checkpoint locally, respecting Hugging Face offline settings."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        spec["model"],
        revision=spec["revision"],
        allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.bin"],
    )


def pinned_adapter(cfg: dict, root: Path) -> str:
    """Link unchanged adapter files and pin its base through a local config copy."""
    source = Path(model_snapshot(cfg["csrv2"]))
    base = model_snapshot(cfg["dense"])
    identity = hashlib.sha256(f"{source.resolve()}\n{base}".encode()).hexdigest()[:20]
    # Preflight can reuse the root before encoding_state exists. Never reuse another snapshot's links.
    target = root / "pinned_adapter" / identity
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.name == "adapter_config.json":
            continue
        link = target / path.name
        if link.is_symlink() or link.exists():
            if not link.is_symlink() or link.resolve() != path.resolve():
                raise ValueError(f"Adapter link differs from the pinned snapshot: {link}")
        else:
            link.symlink_to(path.resolve(), target_is_directory=path.is_dir())
    config = json.loads((source / "adapter_config.json").read_text())
    config.update(base_model_name_or_path=base, revision=None)
    save(target / "adapter_config.json", config)
    return str(target)


def adapter_layers(model: torch.nn.Module) -> list:
    """Find PEFT layers, including adapters attached directly through Transformers."""
    from peft.tuners.tuners_utils import BaseTunerLayer

    return [
        (name, layer) for name, layer in model.named_modules() if isinstance(layer, BaseTunerLayer)
    ]


@torch.no_grad()
def merge_lora(model: torch.nn.Module) -> int:
    """Use the tested checked merge and remove adapter wrappers before inference."""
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


def encoding_groups(cfg: dict, rows: list[dict], role: str) -> dict:
    """Keep role-row positions and per-row prompts, optionally preserving mixed order."""
    selected = [row for row in rows if row["role"] == role]
    prompts = {task: data.prompt_for(cfg, task, role) for task in {r["task"] for r in selected}}
    groups = defaultdict(list)
    for position, row in enumerate(selected):
        group = "__manifest__" if cfg.get("encoding_order", "task") == "manifest" else row["task"]
        groups[group].append((position, row["text"], prompts[row["task"]]))
    return groups


def batch_prompt(items: list[tuple]) -> str | list[str] | None:
    """Use a single canonical prompt where possible, or all mixed-batch instructions."""
    prompts = [item[2] for item in items]
    return prompts[0] if len(set(prompts)) == 1 else prompts


def load_backbone(cfg: dict, name: str, device: torch.device, root: Path) -> tuple:
    """Use the same pinned adapter/base loading fix as the NanoMSMARCO diagnostic."""
    kwargs = dict(
        device=str(device),
        model_kwargs={"torch_dtype": getattr(torch, cfg["dtype"])},
        tokenizer_kwargs={"padding_side": cfg["padding_side"]},
    )
    if name == "dense":
        backbone, sae = SentenceTransformer(model_snapshot(cfg[name]), **kwargs), None
    else:
        model = SparseEncoder(pinned_adapter(cfg, root), **kwargs)
        index, sae = next((i, m) for i, m in enumerate(model) if isinstance(m, SparseAutoEncoder))
        backbone = SentenceTransformer(modules=list(model)[:index], device=str(device))
    backbone.max_seq_length = cfg["max_seq_length"]
    if backbone.get_sentence_embedding_dimension() != cfg["embedding_dim"]:
        raise ValueError("Checkpoint width differs from embedding_dim")
    backbone.eval()
    if name == "csrv2" and cfg.get("merge_lora", False):
        # A tiny online equivalence gate precedes merge/warmup/timed corpus inference.
        texts = [
            "A short document for adapter equivalence.",
            "A second document with different length, words and punctuation: 42!",
        ]
        with torch.inference_mode():
            before = backbone.encode(
                texts, prompt="", batch_size=2, convert_to_tensor=True, show_progress_bar=False
            )
            measurement.sync(device)
            started = time.perf_counter()
            count = merge_lora(backbone[0].auto_model)
            measurement.sync(device)
            seconds = time.perf_counter() - started
            after = backbone.encode(
                texts, prompt="", batch_size=2, convert_to_tensor=True, show_progress_bar=False
            )
            torch.testing.assert_close(after, before, atol=2e-5, rtol=2e-5)
            backbone._performance_merge = dict(
                merged_layers=count,
                remaining_adapter_layers=0,
                merge_seconds=seconds,
                merged_unmerged_max_error=float((after - before).abs().max()),
            )
    return backbone.eval(), sae.eval() if sae is not None else None


def encode_batch(
    backbone,
    sae,
    texts: list[str],
    prompt: str | list[str] | None,
    cfg: dict,
    device: torch.device,
    marked: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Use canonical ST.encode; hooks measure model stream time without rewriting inference."""
    tokenize = backbone.tokenize
    tokenization_ms = 0.0
    token_counts = None
    sparse = None
    events, handles, forwards = [], [], []
    if marked and device.type == "cuda":
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        for event in events:
            event.record()

    def timed_tokenize(*args, **kwargs):
        """Measure tokenizer CPU wall time; do not add it to overlapping GPU intervals."""
        nonlocal tokenization_ms
        nonlocal token_counts
        start = time.perf_counter()
        result = tokenize(*args, **kwargs)
        tokenization_ms += 1000 * (time.perf_counter() - start)
        if isinstance(result, dict) and "attention_mask" in result:
            token_counts = result["attention_mask"].sum(dim=1).tolist()
        return result

    def before(_module, _inputs):
        """Mark after tokenization/device transfer, immediately before the first module."""
        forwards.append(1)
        events[0].record()

    def after(_module, _inputs, _output):
        """Mark after the final pooling/normalization module."""
        events[1].record()

    if marked:
        backbone.tokenize = timed_tokenize
    if events:
        handles = [
            backbone[0].register_forward_pre_hook(before),
            backbone[-1].register_forward_hook(after),
        ]
    measurement.sync(device)
    resident = None
    if device.type == "cuda":
        resident = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    try:
        if isinstance(prompt, list):
            if len(prompt) != len(texts):
                raise ValueError("Per-row prompt count differs from batch size")
            if any(
                getattr(module, "include_prompt", True) is False for module in backbone.modules()
            ):
                raise ValueError(
                    "Mixed per-row prompts require pooling that includes prompt tokens"
                )
            # Qwen last-token pooling is unchanged. Prefix construction is inside wall time.
            texts = [(instruction or "") + text for instruction, text in zip(prompt, texts)]
            prompt = ""
        dense = backbone.encode(
            texts,
            prompt=prompt or "",
            batch_size=cfg["encoding_batch_size"],
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        if sae is not None:
            if events:
                events[2].record()
            sparse = sae({"sentence_embedding": dense}, max_active_dims=cfg["encoding_k"])[
                "sentence_embedding"
            ]
            if events:
                events[3].record()
        measurement.sync(device)
        wall_ms = 1000 * (time.perf_counter() - start)
    finally:
        backbone.tokenize = tokenize
        for handle in handles:
            handle.remove()
    result = dict(wall_ms=wall_ms, texts=len(texts), marked=marked)
    if marked:
        result["tokenization_wall_ms"] = tokenization_ms
        if token_counts is not None and len(token_counts) == len(texts):
            result.update(
                encoded_tokens=sum(token_counts),
                texts_at_token_limit=sum(x >= cfg["max_seq_length"] for x in token_counts),
            )
    if events:
        if len(forwards) != 1:
            raise ValueError("Expected exactly one encoder forward per measured input batch")
        result["model_forward_stream_ms"] = events[0].elapsed_time(events[1])
        if sae is not None:
            result["sae_stream_ms"] = events[2].elapsed_time(events[3])
    if device.type == "cuda":
        result.update(
            resident_bytes=resident, peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
        )
    if dense.shape != (len(texts), cfg["embedding_dim"]) or not bool(torch.isfinite(dense).all()):
        raise ValueError("Invalid encoder output shape or values")
    if sparse is not None:
        # Correctness checks stay outside the timed interval and allocator peak read.
        if (
            sparse.shape != (len(texts), sae.hidden_dim)
            or not bool(torch.isfinite(sparse).all())
            or not bool((sparse >= 0).all())
            or bool(((sparse != 0).sum(dim=1) > cfg["encoding_k"]).any())
        ):
            raise ValueError("Invalid SAE output shape, values or active feature count")
    return dense, result


def read_journal(path: Path) -> list[dict]:
    """Recover committed batches, trimming only an incomplete final JSONL record."""
    if not path.exists():
        return []
    rows, valid_bytes = [], 0
    with path.open("rb") as stream:
        lines = stream.readlines()
    for index, line in enumerate(lines):
        if index == len(lines) - 1 and not line.endswith(b"\n"):
            break
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError("Corrupted completed encoding journal record") from None
        rows.append(row)
        valid_bytes += len(line)
    with path.open("r+b") as stream:
        stream.truncate(valid_bytes)
    return rows


@torch.inference_mode()
def verify_batch(
    backbone, sae, texts: list[str], prompt: str | list[str] | None, cfg: dict, device: torch.device
) -> dict:
    """Compare marked/plain encoding and the complete ST inference chain outside timers."""
    marked, stats = encode_batch(backbone, sae, texts, prompt, cfg, device, True)
    plain, _ = encode_batch(backbone, sae, texts, prompt, cfg, device, False)
    torch.testing.assert_close(marked, plain, atol=2e-5, rtol=2e-5)
    model = backbone if sae is None else SparseEncoder(modules=[*backbone, sae], device=str(device))
    options = (
        {}
        if sae is None
        else dict(convert_to_sparse_tensor=False, max_active_dims=cfg["encoding_k"])
    )
    if isinstance(prompt, list):
        # Keep identical batch padding. Single-text calls change absolute positions
        # for some left-padded models and are not an equivalent numerical reference.
        expected = model.encode(
            [(instruction or "") + text for text, instruction in zip(texts, prompt)],
            prompt="",
            batch_size=cfg["encoding_batch_size"],
            convert_to_tensor=True,
            show_progress_bar=False,
            **options,
        )
    else:
        expected = model.encode(
            texts,
            prompt=prompt or "",
            batch_size=cfg["encoding_batch_size"],
            convert_to_tensor=True,
            show_progress_bar=False,
            **options,
        )
    actual = (
        marked
        if sae is None
        else sae({"sentence_embedding": marked}, max_active_dims=cfg["encoding_k"])[
            "sentence_embedding"
        ]
    )
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    return dict(
        atol=2e-5,
        rtol=2e-5,
        marked_plain_max_error=float((marked - plain).abs().max()),
        canonical_max_error=float((actual - expected).abs().max()),
        **stats,
    )


def journal_progress(records: list[dict]) -> dict[str, int]:
    """Reject holes or repeated commits rather than silently misaligning vector rows."""
    progress = {}
    for row in records:
        if row["offset"] != progress.get(row["key"], 0) or row["stop"] <= row["offset"]:
            raise ValueError("Encoding journal has a gap or repeated batch")
        progress[row["key"]] = row["stop"]
    return progress


@torch.inference_mode()
def _run(cfg: dict, preflight: bool = False, batch_limit: int | None = None) -> dict:
    """Encode selected models incrementally or validate a small sample without large arrays."""
    models = cfg["encoding_models"]
    if cfg.get("encoding_order", "task") not in ("task", "manifest"):
        raise ValueError("encoding_order must be task or manifest")
    if type(cfg.get("merge_lora", False)) is not bool:
        raise ValueError("merge_lora must be a boolean")
    if (
        not models
        or len(set(models)) != len(models)
        or any(x not in data.MODELS for x in models)
        or cfg["dtype"] != "float32"
    ):
        raise ValueError("Select distinct dense/csrv2 encoding_models with FP32 output")
    for key in ("encoding_batch_size", "encoding_k", "marker_pairs"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(cfg["encoding_warmup"]) is not int or cfg["encoding_warmup"] < 0:
        raise ValueError("encoding_warmup must be nonnegative")
    if not 0 <= cfg["marker_overhead_limit"] < 1:
        raise ValueError("marker_overhead_limit must be a fraction in [0,1)")
    rows = data.load_rows(cfg)
    for role, key in (("document", "expected_documents"), ("query", "expected_queries")):
        if key in cfg and sum(row["role"] == role for row in rows) != cfg[key]:
            raise ValueError(f"Manifest size differs from {key}")
    root = data.path_value(cfg["artifact_dir"])
    root.mkdir(parents=True, exist_ok=True)  # Fail permissions before loading checkpoints.
    settings = data.artifact_settings(cfg, rows)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_float32_matmul_precision("highest")
    protocol = {
        key: cfg[key]
        for key in (
            "encoding_batch_size",
            "encoding_k",
            "encoding_warmup",
            "marker_pairs",
            "marker_overhead_limit",
        )
    }
    protocol["environment"] = dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        threads=torch.get_num_threads(),
        runner_sha256=data.digest(Path(__file__)),
    )
    state_path, journal = root / "encoding_state.json", root / "batches.jsonl"
    state = dict(settings=settings, protocol=protocol, calibration={}, profiles={})
    if not preflight:
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state["settings"] != settings or state["protocol"] != protocol:
                raise ValueError("Cannot resume with changed inputs, model or timing protocol")
        else:
            if any(root.glob("*_*.npy")) or journal.exists():
                raise ValueError("Existing arrays have no encoding state; refusing to overwrite")
            with (root / "manifest.jsonl").open("w") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            save(state_path, state)
    records = read_journal(journal) if not preflight else []
    progress = journal_progress(records)
    groups = {role: encoding_groups(cfg, rows, role) for role in data.ROLES}
    if not preflight:
        manifest = root / "manifest.jsonl"
        with manifest.open() as stream:
            if any(json.loads(next(stream, "null")) != row for row in rows) or next(stream, None):
                raise ValueError("Saved encoding manifest differs from the input")
        if (root / "metadata.json").exists():
            # Never re-hash and silently bless a corrupted previously completed artifact.
            data.load_vectors({**cfg, "embedding_source": "encoded"}, rows, tuple(models))
            return json.loads((root / "metadata.json").read_text())
        role_rows = {role: [r for r in rows if r["role"] == role] for role in data.ROLES}
        positions = {
            f"{name}/{role}/{task}": [item[0] for item in items]
            for name in models
            for role, tasks in groups.items()
            for task, items in tasks.items()
        }
        # Verify committed chunks before spending more GPU time on a resumed run.
        verified_arrays = {}
        for record in records:
            name, role, _task = record["key"].split("/", 2)
            if (name, role) not in verified_arrays:
                verified_arrays[name, role] = data.read_vectors(
                    root / f"{name}_{role}.npy", len(role_rows[role]), cfg["embedding_dim"]
                )
            array = verified_arrays[name, role]
            ids = positions[record["key"]][record["offset"] : record["stop"]]
            if hashlib.sha256(array[ids].tobytes()).hexdigest() != record["vectors_sha256"]:
                raise ValueError("Committed encoding chunk was changed")
    probes, arrays = {}, {}
    for name in models:
        if not preflight and all(
            progress.get(f"{name}/{role}/{task}", 0) == len(items)
            for role in groups
            for task, items in groups[role].items()
        ):
            continue
        backbone, sae = load_backbone(cfg, name, device, root)
        state.setdefault("model_preparation", {})[name] = getattr(
            backbone, "_performance_merge", {}
        )
        probes[name] = []
        if preflight and isinstance(backbone, SentenceTransformer):
            # Synthetic resource probe: a full batch actually reaching the token limit.
            texts = ["hello " * (2 * cfg["max_seq_length"])] * cfg["encoding_batch_size"]
            stats = verify_batch(backbone, sae, texts, None, cfg, device)
            if stats.get("texts_at_token_limit") != len(texts):
                raise ValueError("Resource probe did not reach max_seq_length")
            probes[name].append(dict(kind="token_limit_resource", **stats))
        for role, tasks in groups.items():
            output = None
            if not preflight:
                path = root / f"{name}_{role}.npy"
                shape = (sum(len(items) for items in tasks.values()), cfg["embedding_dim"])
                output = np.lib.format.open_memmap(
                    path, mode="r+" if path.exists() else "w+", dtype=np.float32, shape=shape
                )
                if output.shape != shape or output.dtype != np.float32:
                    raise ValueError(f"Unexpected existing array: {path}")
            for task, items in tasks.items():
                if preflight and len(items) > 2 * cfg["encoding_batch_size"]:
                    # Shortest/longest character lengths are a cheap proxy; test both
                    # overhead-sensitive short batches and memory-sensitive long batches.
                    ordered = sorted(items, key=lambda item: len(item[1]))
                    items = (
                        ordered[: cfg["encoding_batch_size"]]
                        + ordered[-cfg["encoding_batch_size"] :]
                    )
                key = f"{name}/{role}/{task}"
                offset = progress.get(key, 0)
                if offset == len(items):
                    continue
                prompt = batch_prompt(items[: cfg["encoding_batch_size"]])
                texts = [item[1] for item in items[: cfg["encoding_batch_size"]]]
                for _ in range(cfg["encoding_warmup"]):
                    dense, _ = encode_batch(backbone, sae, texts, prompt, cfg, device, False)
                    del dense
                if name not in state["calibration"]:
                    pairs = []
                    for i in range(cfg["marker_pairs"]):
                        pair = {}
                        for marked in (False, True) if i % 2 == 0 else (True, False):
                            dense, stats = encode_batch(
                                backbone, sae, texts, prompt, cfg, device, marked
                            )
                            pair["marked_ms" if marked else "plain_ms"] = stats["wall_ms"]
                            del dense
                        pairs.append(pair)
                    overhead = float(
                        np.median([p["marked_ms"] - p["plain_ms"] for p in pairs])
                        / np.median([p["plain_ms"] for p in pairs])
                    )
                    state["calibration"][name] = dict(
                        samples=pairs,
                        median_relative_overhead=overhead,
                        accepted=max(0.0, overhead) <= cfg["marker_overhead_limit"],
                    )
                    if not preflight:
                        save(state_path, state)
                marked = state["calibration"][name]["accepted"]
                if not preflight and not marked and key not in state["profiles"]:
                    # Phase probes stay separate if marking the full run costs too much.
                    profiles = []
                    for _ in range(2):
                        dense, stats = encode_batch(backbone, sae, texts, prompt, cfg, device, True)
                        profiles.append(stats)
                        del dense
                    state["profiles"][key] = profiles
                    save(state_path, state)
                stop_at = (
                    min(len(items), offset + 2 * cfg["encoding_batch_size"])
                    if preflight
                    else len(items)
                )
                for start in range(offset, stop_at, cfg["encoding_batch_size"]):
                    batch = items[start : min(start + cfg["encoding_batch_size"], stop_at)]
                    dense, stats = encode_batch(
                        backbone,
                        sae,
                        [x[1] for x in batch],
                        batch_prompt(batch),
                        cfg,
                        device,
                        True if preflight else marked,
                    )
                    record = dict(key=key, offset=start, stop=start + len(batch), **stats)
                    if preflight:
                        record["row_positions"] = [x[0] for x in batch]
                        record["output_check"] = verify_batch(
                            backbone, sae, [x[1] for x in batch], batch_prompt(batch), cfg, device
                        )
                        probes[name].append(record)
                    else:
                        # Flush vectors BEFORE committing the matching journal record.
                        values = dense.float().cpu().numpy()
                        output[[x[0] for x in batch]] = values
                        output.flush()
                        record["vectors_sha256"] = hashlib.sha256(values.tobytes()).hexdigest()
                        with journal.open("a") as stream:
                            stream.write(json.dumps(record) + "\n")
                            stream.flush()
                            os.fsync(stream.fileno())
                        records.append(record)
                    del dense
                    if not preflight and batch_limit is not None and len(records) >= batch_limit:
                        return dict(
                            status="checkpointed", complete=False, committed_batches=len(records)
                        )
                    if not preflight and (start // cfg["encoding_batch_size"]) % 1024 == 0:
                        print(
                            f"{key}: {start + len(batch)}/{len(items)} texts committed", flush=True
                        )
                if preflight and cfg["encoding_batch_size"] > 1:
                    stats = verify_batch(
                        backbone, sae, [items[0][1]], batch_prompt(items[:1]), cfg, device
                    )
                    probes[name].append(dict(kind="partial_batch", key=key, **stats))
            del output
        del backbone, sae
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if preflight:
        return dict(
            status="preflight_passed",
            settings=settings,
            calibration=state["calibration"],
            profile_samples=state["profiles"],
            model_preparation=state.get("model_preparation", {}),
            probes=probes,
            provenance=data.provenance(cfg),
        )
    progress = journal_progress(records)
    for name in models:
        for role in data.ROLES:
            for task, items in groups[role].items():
                count = len(items)
                if progress.get(f"{name}/{role}/{task}") != count:
                    raise ValueError("Cannot publish an incomplete artifact")
            path = root / f"{name}_{role}.npy"
            arrays[f"{name}/{role}"] = dict(file=path.name, sha256=data.digest(path))
    timings = {}
    for name in models:
        timings[name] = {}
        for role in data.ROLES:
            batches = [row for row in records if row["key"].startswith(f"{name}/{role}/")]
            seconds = sum(row["wall_ms"] for row in batches) / 1000
            count = sum(row["texts"] for row in batches)
            timings[name][role] = dict(
                texts=count,
                seconds=seconds,
                texts_per_second=count / seconds,
                statistics_ms=measurement.summarize(batches),
            )
    metadata = dict(
        schema_version=2,
        complete=True,
        settings=settings,
        arrays=arrays,
        manifest_sha256=data.digest(root / "manifest.jsonl"),
        journal=str(journal),
        measurements=timings,
        calibration=state["calibration"],
        model_preparation=state.get("model_preparation", {}),
        profile_samples=state["profiles"],
        provenance=data.provenance(cfg),
    )
    save(root / "metadata.json", metadata)
    return metadata


def run(cfg: dict, preflight: bool = False, batch_limit: int | None = None) -> dict:
    """Record closed invocation wall time including loading, disk writes and final checksums.

    batch_limit is used only by the startup resume check. Abrupt process kills
    cannot close a session; their elapsed time remains available in Slurm.
    """
    if batch_limit is not None and (type(batch_limit) is not int or batch_limit <= 0):
        raise ValueError("batch_limit must be a positive integer")
    root = data.path_value(cfg["artifact_dir"])
    if preflight or (root / "metadata.json").exists():
        return _run(cfg, preflight, batch_limit)
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    result = None
    try:
        result = _run(cfg, preflight, batch_limit)
        return result
    finally:
        if (root / "encoding_state.json").exists():
            session = dict(
                started_utc=started,
                ended_utc=datetime.now(timezone.utc).isoformat(),
                wall_seconds=time.perf_counter() - start,
                status="failed"
                if result is None
                else "complete"
                if result.get("complete")
                else "checkpointed",
                slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                config_sha256=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
            )
            path = root / "sessions.jsonl"
            sessions = read_journal(path)  # Recover a partial tail before appending a new session.
            with path.open("a") as stream:
                stream.write(json.dumps(session) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            if result is not None and result.get("complete"):
                sessions = [
                    x
                    for x in [*sessions, session]
                    if x["config_sha256"] == session["config_sha256"]
                ]
                result["pipeline_timing"] = dict(
                    logged_invocations_wall_seconds=sum(x["wall_seconds"] for x in sessions),
                    sessions=sessions,
                    scope="Includes input/model loading, warmups, calibration, inference, output writes and checksums; excludes startup guard and final timing-log publication. Abrupt kills require Slurm accounting.",
                )
                save(root / "metadata.json", result)


def main() -> None:
    """Run encoding or a bounded preflight; resume matching artifacts automatically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    cfg = data.load_config(args.config)
    if not args.preflight_only and cfg.get("check_resume_on_start", False):
        from .encoding_check import check_resume

        checked = check_resume(cfg)
        save(data.RESULTS / "E7" / cfg["run_name"] / "resume_check.json", checked)
    result = run(cfg, args.preflight_only)
    suffix = "_preflight" if args.preflight_only else ""
    save(data.RESULTS / "E7" / cfg["run_name"] / f"encoding{suffix}.json", result)


if __name__ == "__main__":
    main()
