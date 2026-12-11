"""Complete search, scoring and selection experiments over reusable vector artifacts.

Each case runs in a fresh process: the CSRv2 kernel registers a process-global
operator and retains GPU buffers. No native case can inherit that override.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from . import checks, data, measurement, quality, scoring, selection
from .measurement import save


def validate_config(cfg: dict, reproduction: bool = False) -> None:
    """Reject ambiguous methods and invalid dimensions before loading data or CUDA."""
    is_splade = cfg.get("representation") == "spladev3"
    is_linear = cfg.get("representation") == "csrv2_linear"
    if is_linear and (
        cfg["methods"] != ["native_spmm"]
        or cfg["embedding_dim"] != 2560
        or cfg["dtype"] != "float32"
        or cfg["scope"] not in ("scoring", "search")
        or cfg["corpus_block_sizes"] != [1000000]
        or cfg.get("repeat_corpus_to") is not None
    ):
        raise ValueError(
            "CSRv2-linear Pareto requires original FP32 Qwen vectors and one 1M SpMM block"
        )
    if is_splade and (
        cfg["methods"] not in (["native_spmm"], ["gpusparse"])
        or cfg["dtype"] != "float32"
        or cfg["embedding_dim"] != 30522
        or cfg.get("repeat_corpus_to") is not None
    ):
        raise ValueError("SPLADEv3 uses FP32 native_spmm or gpusparse with its original vocabulary")
    if "gpusparse" in cfg["methods"] and (
        cfg["selection_methods"] != ["dense_topk"]
        or cfg["scope"] not in ("scoring", "search")
        or "qrels" in cfg
    ):
        raise ValueError("GPUSparse uses shared dense_topk and saved canonical quality references")
    quality_methods = (
        {"native_spmm"} if is_splade or is_linear else {"qwen_dense", "mrl", "native_spmm"}
    )
    if "qrels" in cfg and (
        cfg["scope"] != "scoring"
        or cfg["corpus_block_sizes"] != [1000000]
        or cfg.get("repeat_corpus_to") is not None
        or cfg["top_n"] != 10
        or type(cfg.get("quality_batch_size")) is not int
        or cfg["quality_batch_size"] <= 0
        or not quality_methods.issubset(cfg["methods"])
    ):
        raise ValueError(
            "Quality sweep requires scoring, one original 1M block, top-10 and positive quality_batch_size"
        )
    for key in (
        "query_batch_size",
        "search_rounds",
        "prepare_batch_size",
        "top_n",
        "preflight_batches",
        "marker_pairs",
        "profile_rounds",
        "max_seconds",
    ):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(cfg["search_warmup"]) is not int or cfg["search_warmup"] < 0:
        raise ValueError("search_warmup must be nonnegative")
    for key in ("ks", "corpus_block_sizes"):
        # An unpruned-only SPLADE run needs no artificial k and must not rerun its six caps.
        full_only = key == "ks" and is_splade and cfg.get("include_unpruned") is True
        if (
            (not cfg[key] and not full_only)
            or any(type(x) is not int or x <= 0 for x in cfg[key])
            or len(cfg[key]) != len(set(cfg[key]))
        ):
            raise ValueError(f"{key} must contain distinct positive integers")
    if (
        not cfg["methods"]
        or len(set(cfg["methods"])) != len(cfg["methods"])
        or any(x not in scoring.METHODS for x in cfg["methods"])
    ):
        raise ValueError("methods must contain distinct supported scorers")
    if cfg["scope"] not in ("search", "scoring", "selection"):
        raise ValueError("scope must be search, scoring or selection")
    if cfg["dtype"] != "float32":
        raise ValueError("This protocol requires FP32 vectors")
    if not 0 <= cfg["marker_overhead_limit"] < 1:
        raise ValueError("marker_overhead_limit must be a fraction in [0,1)")
    if any(
        x not in ("dense_topk", "padded_row", "contiguous_topk") for x in cfg["selection_methods"]
    ):
        raise ValueError("Unknown selection method")
    if "contiguous_topk" in cfg["selection_methods"] and any(
        method not in ("qwen_dense", "mrl", "native_spmm") for method in cfg["methods"]
    ):
        raise ValueError("contiguous_topk requires a dense-output native scorer")
    if not cfg["selection_methods"] or len(set(cfg["selection_methods"])) != len(
        cfg["selection_methods"]
    ):
        raise ValueError("selection_methods must be distinct and nonempty")
    if "csrv2_kernel" in cfg["methods"] and cfg["query_batch_size"] != 512:
        raise ValueError("The author kernel requires batches of 512 queries")
    if "gpu_gather_vector" in cfg["methods"] and cfg["query_batch_size"] != 512:
        raise ValueError("Vectorized gather requires batches of 512 queries")
    if "csrv2_kernel" in cfg["methods"] and any(k not in (2, 4, 8, 16, 32, 64) for k in cfg["ks"]):
        raise ValueError("The supplied kernel supports k=2,4,8,16,32,64")
    if reproduction and (
        cfg["scope"] != "scoring"
        or cfg["corpus_block_sizes"] != [1_000_000]
        or cfg["query_batch_size"] != 512
        or cfg["search_warmup"] != 100
        or cfg["search_rounds"] != 2000
        or cfg["methods"] != ["qwen_dense", "mrl", "csrv2_kernel"]
    ):
        raise ValueError("Reproduction requires one 1M block, dense/MRL/kernel, 512/100/2000")


def cases(cfg: dict) -> list[dict]:
    """Build one grid, avoiding redundant dense or scoring-only selector cases."""
    result = []
    for block_size in cfg["corpus_block_sizes"]:
        for method in cfg["methods"]:
            selectors = (
                cfg["selection_methods"]
                if (
                    cfg["scope"] != "scoring"
                    and method in ("native_spmm", "native_spgemm", "csrv2_kernel")
                )
                else ["dense_topk"]
            )
            widths = [None] if method == "qwen_dense" else cfg["ks"]
            if cfg.get("representation") == "spladev3" and cfg.get("include_unpruned"):
                widths = [*widths, None]
            for k in widths:
                for selector in selectors:
                    result.append(
                        dict(method=method, k=k, block_size=block_size, selector=selector)
                    )
    return result


def representation_name(cfg: dict, case: dict) -> str:
    """Keep distinct quality artifact names while preserving legacy Qwen/CSRv2 names."""
    if cfg.get("representation") == "spladev3":
        return "spladev3_full" if case["k"] is None else f"spladev3_k{case['k']}"
    if cfg.get("representation") == "csrv2_linear":
        return f"csrv2_linear_k{case['k']}"
    if case["method"] == "qwen_dense":
        return "qwen_dense"
    prefix = "mrl" if case["method"] == "mrl" else "csrv2"
    return f"{prefix}_k{case['k']}"


def query_batch(queries: torch.Tensor, start: int, size: int) -> torch.Tensor:
    """Wrap deterministically through the same ordered queries in every runner."""
    return queries[(torch.arange(size, device=queries.device) + start) % len(queries)]


def verify_search(
    blocks: list[torch.Tensor], queries: torch.Tensor, actual: tuple, top_n: int
) -> dict:
    """Check full-corpus top-10 for four queries, accepting alternative tied IDs."""
    reference = torch.cat(
        [
            (
                queries[:4] @ block.T
                if block.layout == torch.strided
                else torch.sparse.mm(block, queries[:4].T.contiguous()).T
            )
            for block in blocks
        ],
        dim=1,
    )  # [4,N]; never densify the sparse feature matrix.
    expected = reference.topk(min(top_n, reference.shape[1]), dim=1).values
    scores, ids = actual
    torch.testing.assert_close(scores[:, :4].T, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(reference.gather(1, ids[:, :4].T), expected, atol=2e-5, rtol=2e-5)
    if (ids.sort(dim=0).values.diff(dim=0) == 0).any():
        raise AssertionError("Duplicate document IDs in exact top-10")
    return dict(queries=min(4, len(queries)), documents=reference.shape[1], ties_allowed=True)


@torch.inference_mode()
def worker(cfg: dict, case: dict, path: Path, preflight: bool, reproduction: bool) -> None:
    """Prepare, verify and measure one case; retain raw phases and explicit failures."""
    if path.exists():
        raise FileExistsError(path)
    start_setup = time.perf_counter()
    result = dict(
        schema_version=2,
        case=case,
        scope=cfg["scope"],
        status="initializing",
        samples=[],
        profile_samples=[],
        provenance=data.provenance(cfg),
        units="ms per query batch",
    )
    save(path, result)
    try:
        device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        if cfg.get("require_a100_40gb"):
            if (
                device.type != "cuda"
                or not torch.cuda.is_available()
                or torch.cuda.device_count() != 1
            ):
                raise RuntimeError("Expected one visible A100 40 GB")
            gpu = torch.cuda.get_device_properties(device)
            if "A100" not in gpu.name or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30:
                raise RuntimeError("Expected one A100 40 GB")
        torch.set_float32_matmul_precision("highest")
        method, k = case["method"], case["k"]
        if cfg["scope"] == "search" and method in ("native_spmm", "native_spgemm"):
            # Test the complete selected path, including zeros/ties and a short final block.
            if device.type == "cuda":
                with torch.cuda.stream(torch.cuda.Stream(device=device)):
                    result["search_fixtures"] = checks.native_search_fixtures(
                        method, case["selector"], device
                    )
                measurement.sync(device)
            else:
                result["search_fixtures"] = checks.native_search_fixtures(
                    method, case["selector"], device
                )
        backend = scoring.load_author_backend() if method == "csrv2_kernel" else None
        if backend:
            result["author_source"] = scoring.author_sources()
            result["fixtures"] = checks.author_fixtures(backend, (k,))
        if method == "gpusparse":
            import importlib.metadata

            from . import gpusparse

            if device.type != "cuda":
                raise RuntimeError("GPUSparse requires CUDA; no CPU timing fallback")
            result["indexed_backend"] = gpusparse.source_info()
            result["indexed_backend"]["triton"] = importlib.metadata.version("triton")
            with torch.cuda.stream(torch.cuda.Stream(device=device)):
                result["fixtures"] = gpusparse.fixtures(device)
            measurement.sync(device)
            result["fixtures_stream"] = "non_default"
        if method == "gpu_blocked":
            from .gpu_inverted import blocked

            with torch.cuda.stream(torch.cuda.Stream(device=device)):
                result["fixtures"] = blocked.fixtures(device)
            measurement.sync(device)
            result["fixtures_stream"] = "non_default"
        if method in ("gpu_gather", "gpu_gather_vector"):
            from .gpu_inverted.gather_comparison import fixtures

            if method == "gpu_gather_vector":
                from .gpu_inverted import gather_vector

                # Exercise the extension's current-stream launch, not just stream zero.
                with torch.cuda.stream(torch.cuda.Stream(device=device)):
                    result["fixtures"] = fixtures(device, gather_vector.score, batch_size=512)
                measurement.sync(device)
                result["fixtures_stream"] = "non_default"
            else:
                result["fixtures"] = fixtures(device)
        rows = data.load_rows(cfg)
        owns_quality = "qrels" in cfg and method in ("qwen_dense", "mrl", "native_spmm")
        if owns_quality:
            quality.load_labels(cfg, rows)
            result["quality_fixtures"] = quality.fixtures(device)
        indices = data.corpus_indices(cfg, rows)
        is_linear = cfg.get("representation") == "csrv2_linear"
        name = "dense" if is_linear or method in ("mrl", "qwen_dense") else "csrv2"
        sae = None
        if cfg.get("representation") == "spladev3":
            from . import splade

            queries, documents, paths, active = splade.representation(
                cfg, rows, k, device, block_size=case["block_size"]
            )
            vectors = None
            result.update(similarity="dot", normalization="none", active_features=active)
        else:
            vectors, paths = data.load_vectors(cfg, rows, (name,))
            if is_linear:
                from . import linear

                sae, result["linear_head"] = linear.load_head(cfg, device)
                result["linear_canaries"] = linear.verify_canaries(cfg, sae, device)
                linear.check_inputs(vectors)
                result.update(similarity="cosine", normalization="L2 after SAE")
            elif name == "csrv2":
                sae = (
                    SparseAutoEncoder.load(
                        cfg[name]["model"],
                        subfolder="3_SparseAutoEncoder",
                        revision=cfg[name]["revision"],
                    )
                    .to(device)
                    .eval()
                )
            queries, documents = data.representation(
                vectors,
                name,
                k,
                sae,
                case["block_size"],
                device,
                indices,
                cfg["prepare_batch_size"],
            )
        if k is not None and (k > cfg["embedding_dim"] if sae is None else k > sae.hidden_dim):
            raise ValueError("Requested width exceeds representation width")
        count = sum(len(x) for x in documents)
        if reproduction and count != 1_000_000:
            raise ValueError("Paper protocol requires exactly 1M document rows")
        prepare_start = time.perf_counter()
        blocks = scoring.prepare_blocks(documents, method)
        measurement.sync(device)
        result["document_prepare_seconds"] = time.perf_counter() - prepare_start
        if method in ("gpu_inverted", "gpu_gather", "gpu_gather_vector", "gpu_blocked"):
            import importlib.metadata

            source = Path(__file__).parent / "gpu_inverted"
            result["indexed_backend"] = dict(
                preparation="Documents only; query matching is online",
                sources={
                    p.name: data.digest(p)
                    for p in source.iterdir()
                    if p.suffix in (".py", ".json", ".cu")
                },
                triton=importlib.metadata.version("triton"),
                score_scope=(
                    "Output allocation and document-owned register accumulation/stores"
                    if method in ("gpu_gather", "gpu_gather_vector")
                    else "Output allocation/zeroing plus exact posting accumulation"
                ),
            )
            if method == "gpu_blocked":
                result["indexed_backend"].update(
                    tile_documents=blocked.TILE,
                    gpu_tiles=sum(x.ranges.shape[1] - 1 for x in blocks),
                    score_scope="Output allocation, shared zeroing/atomic accumulation and one dense write",
                )
        first = query_batch(queries, 0, cfg["query_batch_size"])
        if backend and any(not bool((x.crow_indices().diff() == k).all()) for x in blocks):
            raise ValueError("The author kernel requires exactly k nonzeros in every document")
        result.update(
            documents=count,
            queries=len(queries),
            query_batch_size=cfg["query_batch_size"],
            corpus_blocks=len(blocks),
            features=queries.shape[1],
            input_files=paths,
            manifest_sha256=data.digest(data.path_value(cfg["manifest"])),
            corpus_indices_sha256=hashlib.sha256(indices.astype("<i8")).hexdigest()
            if indices is not None
            else None,
            corpus_bytes=sum(scoring.storage_bytes(x) for x in blocks),
            query_bytes=scoring.storage_bytes(queries),
            cuda=torch.version.cuda,
            matmul_precision=torch.get_float32_matmul_precision(),
            tf32=torch.backends.cuda.matmul.allow_tf32,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            score_layout="document_major" if scoring.document_major(method) else "query_major",
        )
        result["stage"] = "correctness"
        if method == "gpusparse":
            # max_qterms is constexpr upstream. Warm every width used by the planned
            # query order, including widths not encountered in the first 100 batches.
            rounds = max(
                cfg["search_rounds"],
                cfg["search_warmup"],
                cfg["profile_rounds"],
                cfg["preflight_batches"],
                3,
            )
            examples = gpusparse.query_width_examples(
                queries.count_nonzero(dim=1).cpu().numpy(), cfg["query_batch_size"], rounds
            )
            for start in examples.values():
                packed = scoring.prepare_query(
                    query_batch(queries, start, cfg["query_batch_size"]), method
                )
                for block in blocks:
                    warmed = scoring.score(block, packed, method)
                    del warmed
                del packed
            result["jit_query_widths"] = sorted(examples)
        prepared = scoring.prepare_query(first, method)
        if method == "gpu_blocked":
            # Diagnostic counts only: never consumed by the scorer or reused as a query plan.
            ids = prepared.ids.cpu().long()
            counts = torch.bincount(ids[ids >= 0], minlength=prepared.features)
            frequency = (blocks[0].ranges[:, -1] - blocks[0].ranges[:, 0]).cpu().long()
            result["first_batch_work"] = dict(
                matching_products=int((counts * frequency).sum()),
                dense_query_products=blocks[0].ids.numel() * len(first),
            )
        raw = scoring.score(blocks[0], prepared, method)
        result["first_output_layout"] = str(raw.layout)
        if raw.layout == torch.strided:
            result["first_output_strides"] = list(raw.stride())
            result["first_output_contiguous"] = raw.is_contiguous()
        result["stored_entries_per_pair_first_block"] = (
            raw._nnz() / raw.numel() if raw.layout != torch.strided else 1.0
        )
        # check_scores expects [C,B]; use canonical documents for the independent reference.
        result["score_check"] = checks.check_scores(
            raw if scoring.document_major(method) else raw.transpose(0, 1), documents[0], first
        )
        if is_linear or method in ("gpu_gather", "gpu_gather_vector", "gpu_blocked", "gpusparse"):
            # Validate four full-corpus rankings without selecting along strided score columns.
            scores = raw[:, :4].T.contiguous() if scoring.document_major(method) else raw[:4]
            actual = selection.select(scores, cfg["top_n"], "dense_topk")
            result["ranking_check"] = verify_search(documents, first[:4], actual, cfg["top_n"])
            del actual, scores
        del raw, prepared
        if cfg["scope"] != "scoring":
            actual = measurement.execute(
                blocks, first, method, case["selector"], cfg["top_n"], "search"
            )
            result["ranking_check"] = verify_search(documents, first, actual, cfg["top_n"])
            del actual
        quality_documents = documents if owns_quality else None
        quality_rows = rows if owns_quality else None
        if "qrels" in cfg:
            quality_name = representation_name(cfg, case)
            result["quality_file"] = str(
                data.path_value(cfg["rankings_dir"]) / f"{quality_name}.json"
            )
        del vectors, sae, documents, rows
        cached_scores = None
        if cfg["scope"] == "selection":
            prepared = scoring.prepare_query(first, method)
            cached_scores = [scoring.score(block, prepared, method).clone() for block in blocks]
            del prepared

        markers = measurement.Markers(device, len(blocks))
        layouts = []

        def call(batch: torch.Tensor, marked=None):
            """Keep selection-only scores fixed; otherwise measure the requested operation."""
            layouts.clear()
            if cfg["scope"] == "selection":
                for i, scores in enumerate(cached_scores):
                    if marked:
                        output = marked.call(
                            f"selection:{i}",
                            selection.select,
                            scores,
                            cfg["top_n"],
                            case["selector"],
                            scoring.document_major(method),
                        )
                    else:
                        output = selection.select(
                            scores, cfg["top_n"], case["selector"], scoring.document_major(method)
                        )
                return output
            return measurement.execute(
                blocks,
                batch,
                method,
                case["selector"],
                cfg["top_n"],
                cfg["scope"],
                marked,
                layouts if backend and marked else None,
            )

        def operand(index: int) -> torch.Tensor:
            """Prepare scoring-only operands outside the timer, preserving query order."""
            batch = query_batch(queries, index * cfg["query_batch_size"], cfg["query_batch_size"])
            return scoring.prepare_query(batch, method) if cfg["scope"] == "scoring" else batch

        result["stage"] = "preflight"
        for i in range(3):
            output = call(operand(i))
            del output
        measurement.sync(device)
        result["probes"] = []
        for i in range(cfg["preflight_batches"]):
            batch = operand(i)
            output, sample = measurement.measure(lambda: call(batch, markers), device, markers)
            if backend and len(blocks) == 1 and cfg["scope"] != "selection":
                sample.update(backend.last_timing())
            result["probes"].append(sample)
            del output
        result["setup_seconds"] = time.perf_counter() - start_setup
        if preflight:
            batch = operand(0)
            result["marker_calibration"] = measurement.calibrate(
                lambda events: call(batch, events),
                device,
                markers,
                cfg["marker_pairs"],
                cfg["marker_overhead_limit"],
            )
            result["status"] = "preflight_passed"
            return
        for i in range(cfg["search_warmup"]):
            output = call(operand(i))
            del output
        batch = operand(0)
        result["marker_calibration"] = measurement.calibrate(
            lambda events: call(batch, events),
            device,
            markers,
            cfg["marker_pairs"],
            cfg["marker_overhead_limit"],
        )
        # Paper reproduction uses an event interval on every dense call, matching
        # the supplied kernel's always-present internal timing events.
        marked = (
            reproduction
            or cfg.get("always_mark", False)
            or result["marker_calibration"]["accepted"]
        )
        result.update(
            status="benchmarking",
            stage="measurement",
            markers_every_batch=marked,
            phase_clock="CUDA stream elapsed" if device.type == "cuda" else "CPU wall",
        )
        for i in range(cfg["search_rounds"]):
            batch = operand(i)
            output, sample = measurement.measure(
                lambda: call(batch, markers if marked else None),
                device,
                markers if marked else None,
            )
            if backend and len(blocks) == 1 and cfg["scope"] != "selection":
                sample.update(backend.last_timing())  # Read after the timed call, not per block.
                sample["output_layout"] = str(output.layout) if cfg["scope"] == "scoring" else None
            if backend and layouts:
                sample["branches"] = dict(
                    Counter(
                        "packed" if layout == "torch.sparse_coo" else "dense_query_fallback"
                        for layout in layouts
                    )
                )
            result["samples"].append(
                dict(
                    round=i,
                    query_start=(
                        0
                        if cfg["scope"] == "selection"
                        else i * cfg["query_batch_size"] % len(queries)
                    ),
                    **sample,
                )
            )
            del output
            if (i + 1) % 100 == 0:
                save(path, result)
        if not marked:
            for i in range(cfg["profile_rounds"]):
                batch = operand(i)
                output, sample = measurement.measure(lambda: call(batch, markers), device, markers)
                result["profile_samples"].append(dict(round=i, **sample))
                del output
        result.update(
            status="complete",
            statistics_ms=measurement.summarize(result["samples"]),
            profile_statistics_ms=measurement.summarize(result["profile_samples"]),
        )
        mean_wall = result["statistics_ms"]["wall_ms"]["mean"]
        result.update(
            amortized_wall_ms_per_query=mean_wall / cfg["query_batch_size"],
            queries_per_second=1000 * cfg["query_batch_size"] / mean_wall,
        )
        if owns_quality:
            result["stage"] = "quality"
            save(path, result)
            result["quality"] = quality.evaluate(
                cfg, quality_rows, queries, quality_documents, quality_name
            )
        result["stage"] = "complete"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        resource_failure = isinstance(exc, torch.OutOfMemoryError) or any(
            text in error.lower()
            for text in (
                "out of memory",
                "insufficient_resources",
                "insufficient resources",
                "alloc_failed",
            )
        )
        result.update(status="failed", error=error, resource_failure=resource_failure)
        raise
    finally:
        save(path, result)


def orchestrate(
    cfg: dict, config_path: Path, root: Path, preflight_only: bool, reproduction: bool
) -> dict:
    """Preflight every case, enforce a wall-time budget, then checkpoint each result."""
    if root.exists():
        raise FileExistsError(f"Choose a new run_name instead of overwriting {root}")
    root.mkdir(parents=True)
    grid = cases(cfg)
    state = dict(
        schema_version=2,
        experiment="reproduction" if reproduction else "benchmark",
        units="ms per query batch",
        status="preflight",
        protocol=cfg,
        cases=[],
        provenance=data.provenance(cfg),
        source_sha256={p.name: data.digest(p) for p in Path(__file__).parent.glob("*.py")},
    )
    deadline = float(os.environ.get("PERFORMANCE_DEADLINE", time.time() + cfg["max_seconds"]))
    module = "reproduce" if reproduction else "benchmark"
    command = [
        sys.executable,
        "-m",
        f"csrv2_repro.performance.{module}",
        "--config",
        str(config_path),
        "--worker-output",
        str(root),
    ]
    try:
        predictions = []
        for index, case in enumerate(grid):
            print(f"Preflight {index + 1}/{len(grid)}: {case}", flush=True)
            state["cases"].append(dict(case=case, status="pending", file=f"case_{index:03d}.json"))
            run = subprocess.run(command + ["--case", str(index), "--preflight-only"], check=False)
            preflight_path = root / f"preflight_{index:03d}.json"
            preflight = (
                json.loads(preflight_path.read_text())
                if preflight_path.exists()
                else dict(
                    status="failed", error=f"Worker exited {run.returncode} before checkpointing"
                )
            )
            state["cases"][-1].update(status=preflight["status"], file=preflight_path.name)
            save(root / "summary.json", state)
            if run.returncode:
                state["cases"][-1].update(file=preflight_path.name, **preflight)
                if preflight.get("resource_failure") or cfg.get("allow_case_failures", False):
                    continue
                raise RuntimeError(f"Preflight failed for {case}; inspect its JSON")
            predictions.append(
                preflight["setup_seconds"]
                + 1.5
                * (
                    cfg["search_warmup"]
                    + cfg["search_rounds"]
                    + 2 * cfg["marker_pairs"]
                    + cfg["profile_rounds"]
                )
                * max(x["wall_ms"] for x in preflight["probes"])
                / 1000
            )
        if preflight_only:
            state["status"] = (
                "preflight_passed"
                if all(x["status"] == "preflight_passed" for x in state["cases"])
                else "preflight_with_failures"
            )
            return state
        if not cfg.get("allow_case_failures", False) and any(
            row["status"] != "preflight_passed" for row in state["cases"]
        ):
            raise RuntimeError("All preflights must pass before starting the timed sweep")
        state["estimated_seconds"] = sum(predictions)
        if state["estimated_seconds"] > deadline - time.time():
            raise RuntimeError("Complete-call preflight estimate exceeds the remaining time budget")
        state["status"] = "benchmarking"
        for index, row in enumerate(state["cases"]):
            if row["status"] == "failed":
                continue
            print(f"Timing {index + 1}/{len(grid)}: {row['case']}", flush=True)
            if time.time() >= deadline:
                raise RuntimeError("Time budget exhausted before the next case")
            run = subprocess.run(command + ["--case", str(index)], check=False)
            case_path = root / f"case_{index:03d}.json"
            row["file"] = case_path.name
            case_result = (
                json.loads(case_path.read_text())
                if case_path.exists()
                else dict(
                    status="failed", error=f"Worker exited {run.returncode} before checkpointing"
                )
            )
            if run.returncode or case_result["status"] != "complete":
                case_result.update(status="failed", exit_code=run.returncode)
            row.update(
                {k: v for k, v in case_result.items() if k not in ("samples", "profile_samples")}
            )
            save(root / "summary.json", state)
        if any(row["status"] != "complete" for row in state["cases"]) and not cfg.get(
            "allow_case_failures", False
        ):
            raise RuntimeError("Some cases failed; completed cases are preserved")
        state["status"] = (
            "complete"
            if all(row["status"] == "complete" for row in state["cases"])
            else "completed_with_failures"
        )
        if "qrels" in cfg:
            state["quality"] = {}
            for row in state["cases"]:
                key = representation_name(cfg, row["case"])
                path = data.path_value(cfg["rankings_dir"]) / f"{key}.json"
                if path.exists():
                    state["quality"][key] = json.loads(path.read_text())
            state["quality_expected"] = (
                len(cfg["ks"]) + int(cfg.get("include_unpruned", False))
                if cfg.get("representation") in ("spladev3", "csrv2_linear")
                else 1 + 2 * len(cfg["ks"])
            )
            if len(state["quality"]) != state["quality_expected"]:
                raise RuntimeError(
                    "Missing canonical quality evaluations; inspect per-case results"
                )
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(root / "summary.json", state)
    return state


def cli(reproduction: bool = False) -> None:
    """Run a parent or an isolated worker; parent preflight never starts timed sweeps."""
    description = (
        "Paper scoring reproduction: one 1M block, 512/100/2000, no top-10."
        if reproduction
        else __doc__
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--case", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = data.load_config(args.config)
    validate_config(cfg, reproduction)
    suffix = "_preflight" if args.preflight_only and args.case is None else ""
    root = data.RESULTS / "E7" / f"{cfg['run_name']}{suffix}"
    if args.worker_output is not None:
        if args.case is None:
            parser.error("--worker-output is internal and requires a case")
        root = args.worker_output
    if args.case is None:
        state = orchestrate(cfg, args.config.resolve(), root, args.preflight_only, reproduction)
        if state["status"] == "preflight_with_failures":
            raise SystemExit(1)
    else:
        grid = cases(cfg)
        if not 0 <= args.case < len(grid):
            parser.error("Internal case index is outside the configured grid")
        name = f"{'preflight' if args.preflight_only else 'case'}_{args.case:03d}.json"
        worker(cfg, grid[args.case], root / name, args.preflight_only, reproduction)


if __name__ == "__main__":
    cli()
