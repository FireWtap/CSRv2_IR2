"""E7 author-kernel reproduction: one block, scoring only, isolated GPU cases.

The parent preflights all cases before starting the long sweep. Every child owns
one method/width so the author's process-global operator and buffers cannot leak
into another case. The original E7 search runner is unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from csrv2_repro import e7_profiling as e7

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("mrl", "csrv2")
PAPER = {
    "mrl": {2: 1.402, 4: 1.428, 8: 1.571, 16: 1.748, 64: 3.972},
    "csrv2": {2: 0.227, 4: 0.370, 8: 0.633, 16: 0.797, 64: 3.217},
}


def save(path: Path, data: dict) -> None:
    """Checkpoint small results atomically, including partial or failed cases."""
    temporary = path.with_suffix(".tmp")
    e7.write_json(temporary, data)
    temporary.replace(path)


def distribution(values: list[float]) -> dict:
    """Summarize raw batch times without discarding slow measurements."""
    return dict(
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        std=float(np.std(values)),
    )


def author_sources() -> dict:
    """Check the supplied files against their recorded byte-for-byte source hashes."""
    directory = Path(__file__).with_name("author_sparse_mm")
    metadata = json.loads((directory / "SOURCE.json").read_text())
    for name, expected in metadata["files"].items():
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Author source was changed: {name}")
    return metadata


def csr32(tensor: torch.Tensor) -> torch.Tensor:
    """Convert a tensor to canonical CSR with int32 row and column indices."""
    tensor = tensor.to_sparse_csr()
    return torch.sparse_csr_tensor(
        tensor.crow_indices().int(),
        tensor.col_indices().int(),
        tensor.values(),
        size=tensor.shape,
    )


def query_batch(queries: torch.Tensor, start: int) -> torch.Tensor:
    """Select 512 queries, wrapping through the original manifest order."""
    ids = (torch.arange(512, device=queries.device) + start) % len(queries)
    return queries[ids]


def selected_scores(scores: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Read selected document rows without densifying the full COO score matrix."""
    if scores.layout == torch.strided:
        return scores[ids]
    if scores.layout != torch.sparse_coo:
        raise ValueError(f"Unexpected author output layout: {scores.layout}")
    # The author returns uncoalesced COO [N, 512], with original document IDs.
    lookup = torch.full((scores.shape[0],), -1, dtype=torch.long, device=ids.device)
    lookup[ids] = torch.arange(len(ids), device=ids.device)
    result = scores.new_zeros((len(ids), scores.shape[1]), layout=torch.strided)
    indices, values = scores._indices(), scores._values()
    for start in range(0, values.numel(), 2_000_000):
        columns = indices[:, start : start + 2_000_000]
        rows = lookup[columns[0]]
        keep = rows >= 0
        result.index_put_(
            (rows[keep], columns[1, keep]), values[start : start + 2_000_000][keep], accumulate=True
        )
    return result


def check_scores(scores: torch.Tensor, documents: torch.Tensor, batch: torch.Tensor) -> dict:
    """Compare up to 64 original document rows at all 512 queries against dense dots."""
    ids = torch.linspace(
        0, documents.shape[0] - 1, min(64, documents.shape[0]), device=batch.device
    ).long()
    if documents.layout == torch.strided:
        selected = documents[ids]
    else:
        # Fixed k per document; only this small reference is expanded to [64, H].
        k = documents.values().numel() // documents.shape[0]
        columns = documents.col_indices().reshape(-1, k)[ids].long()
        values = documents.values().reshape(-1, k)[ids]
        selected = batch.new_zeros((len(ids), documents.shape[1])).scatter_(1, columns, values)
    expected = selected @ batch.T
    actual = selected_scores(scores, ids)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    return dict(
        documents=len(ids),
        queries=len(batch),
        atol=2e-5,
        rtol=2e-5,
        max_absolute_error=float((actual - expected).abs().max().item()),
    )


def author_fixtures(backend) -> list[dict]:
    """Check each specialized width, partial tiles, changed queries, and fallback/zero cases."""
    checks = []
    generator = torch.Generator(device="cuda").manual_seed(42)
    for k in (2, 4, 8, 16, 32, 64):
        documents = torch.zeros((65, 128), device="cuda")
        queries = torch.zeros((512, 128), device="cuda")
        for matrix in (documents, queries):
            columns = torch.rand(matrix.shape, device="cuda", generator=generator).argsort(1)[:, :k]
            matrix.scatter_(
                1,
                columns,
                0.01 + 0.02 * torch.rand(columns.shape, device="cuda", generator=generator),
            )
        for variant in ("packed", "changed_queries", "zero_queries", "fallback"):
            d = documents.clone()
            q = queries.roll(1, 1) if variant == "changed_queries" else queries
            if variant == "zero_queries":
                q = torch.zeros_like(queries)
            if variant == "fallback":
                nonzero = d[0].nonzero()[0, 0]
                d[0, nonzero] = 0.001  # Outside the lossless packing domain.
            scores = torch.sparse.mm(csr32(d), csr32(q.T))
            phases = backend.last_timing()
            torch.testing.assert_close(scores.to_dense(), d @ q.T, atol=2e-5, rtol=2e-5)
            expected_layout = torch.strided if variant == "fallback" else torch.sparse_coo
            if scores.layout != expected_layout:
                raise AssertionError(f"Fixture {k}/{variant} selected {scores.layout}")
            checks.append(dict(k=k, variant=variant, layout=str(scores.layout), **phases))
            del scores
    return checks


def measure(
    documents: torch.Tensor,
    operand: torch.Tensor,
    events: tuple,
    backend,
) -> tuple[torch.Tensor, dict]:
    """Time a complete call and read the author's scoring/preparation CUDA intervals."""
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if backend is None:
        events[0].record()
        scores = documents @ operand
        events[1].record()
    else:
        scores = torch.sparse.mm(documents, operand)
    torch.cuda.synchronize()
    wall_ms = 1000 * (time.perf_counter() - start)
    # Read diagnostics after stopping the wall timer. Their worker streams are
    # joined on the caller stream before the extension records score_end.
    phases = (
        backend.last_timing()
        if backend
        else dict(
            prepare_gpu_ms=0.0,
            score_gpu_ms=events[0].elapsed_time(events[1]),
            operator_gpu_ms=events[0].elapsed_time(events[1]),
        )
    )
    if not all(np.isfinite(value) and value >= 0 for value in phases.values()):
        raise ValueError(f"Invalid GPU timing: {phases}")
    branch = (
        "dense"
        if backend is None
        else ("packed" if scores.layout == torch.sparse_coo else "dense_query_fallback")
    )
    return scores, dict(
        wall_ms=wall_ms,
        branch=branch,
        **phases,
        peak_pytorch_bytes=torch.cuda.max_memory_allocated(),
        extra_peak_bytes=torch.cuda.max_memory_allocated() - resident,
    )


def worker(cfg: dict, method: str, k: int, preflight: bool, out: Path) -> None:
    """Own one GPU case, including all extension-global state and large tensors."""
    from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

    path = out / f"{method}_k{k}{'_preflight' if preflight else ''}.json"
    if path.exists():
        raise FileExistsError(f"Choose a new run_name rather than overwrite {path}")
    result = dict(
        method=method,
        k=k,
        status="initializing",
        samples=[],
        checks=[],
        provenance=e7.provenance(cfg),
        author_source=author_sources(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper_sha256={
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("e7_profiling.py", "encoders.py")
        },
        cuda=torch.version.cuda,
        numpy=np.__version__,
        matmul_precision=torch.get_float32_matmul_precision(),
        tf32=torch.backends.cuda.matmul.allow_tf32,
        search_blocks=1,
        query_batch_size=512,
        preflight_only=preflight,
    )
    save(path, result)
    try:
        backend = (
            importlib.import_module("csrv2_repro.author_sparse_mm") if method == "csrv2" else None
        )
        if backend:
            result["fixture_checks"] = author_fixtures(backend)
        rows = e7.load_rows(cfg)
        vectors, files = e7.load_cached(cfg, rows, e7.upstream_prompts(), Path(cfg["cache_root"]))
        _, indices, _ = next(e7.search_corpora(cfg, rows))
        hashes = dict(
            manifest_sha256=hashlib.sha256(Path(cfg["manifest"]).read_bytes()).hexdigest(),
            corpus_indices_sha256=hashlib.sha256(indices.astype("<i8", copy=False)).hexdigest(),
        )
        baseline = json.loads((ROOT / cfg["reference_result"]).read_text())
        if any(hashes[key] != baseline[key] for key in hashes):
            raise ValueError("The corpus differs from the saved 1M baseline")
        result.update(**hashes, input_files=files)
        sae = None
        if backend:
            spec = cfg["csrv2"]
            sae = (
                SparseAutoEncoder.load(
                    spec["model"],
                    subfolder="3_SparseAutoEncoder",
                    revision=spec["revision"],
                )
                .to(device="cuda", dtype=torch.float32)
                .eval()
            )
        queries, chunks = e7.representation(
            vectors,
            "csrv2" if backend else "dense",
            k,
            sae,
            1_000_000,
            torch.device("cuda"),
            indices,
            16_384,
        )
        documents = csr32(chunks[0]) if backend else chunks[0]
        del chunks, sae, vectors, rows, indices
        if documents.shape[0] != 1_000_000 or len(queries) != 7_344:
            raise ValueError("Unexpected document or query count")
        torch.testing.assert_close(
            queries.norm(dim=1), torch.ones_like(queries[:, 0]), atol=2e-5, rtol=2e-5
        )
        if backend:
            if not bool((documents.crow_indices().diff() == k).all()):
                raise ValueError("The author kernel requires fixed k per document")
            values = documents.values()
            torch.testing.assert_close(
                values.reshape(-1, k).norm(dim=1),
                torch.ones(documents.shape[0], device="cuda"),
                atol=2e-5,
                rtol=2e-5,
            )
            result["coefficient_domain"] = dict(
                minimum=float(values.min()),
                maximum=float(values.max()),
                outside_packed_range=int((~((values >= 1 / 128) & (values < 2))).sum()),
            )
            del values
        result.update(
            status="verifying",
            documents=documents.shape[0],
            features=documents.shape[1],
            query_count=len(queries),
            document_dtype=str(documents.dtype),
            query_dtype=str(queries.dtype),
            index_dtype=str(documents.col_indices().dtype) if backend else None,
        )
        events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for event in events:
            event.record()
        torch.cuda.synchronize()
        # Warm the full shape before estimating runtime; first allocations and
        # first-use library initialization should not determine the job budget.
        first = query_batch(queries, 0)
        operand = csr32(first.T) if backend else first.T.contiguous()
        scores, initial = measure(documents, operand, events, backend)
        result["first_full_call"] = initial
        del scores, operand, first
        probes = []
        for start in (0, 3072, 7168, None):
            batch = (
                queries.new_zeros((512, queries.shape[1]))
                if start is None
                else query_batch(queries, start)
            )
            operand = csr32(batch.T) if backend else batch.T.contiguous()
            scores, record = measure(documents, operand, events, backend)
            result["checks"].append(
                dict(query_start=start, **check_scores(scores, documents, batch))
            )
            if start is not None:
                probes.append(dict(query_start=start, **record))
            del scores, operand, batch
        result["probes"] = probes
        if preflight:
            result["status"] = "preflight_passed"
            return
        result.update(
            status="benchmarking",
            warmup_calls=cfg["search_warmup"],
            measured_calls=cfg["search_rounds"],
        )
        for index in range(-cfg["search_warmup"], cfg["search_rounds"]):
            batch = query_batch(queries, (index % 15) * 512)
            operand = csr32(batch.T) if backend else batch.T.contiguous()
            scores, record = measure(documents, operand, events, backend)
            del scores, operand, batch
            if index >= 0:
                result["samples"].append(
                    dict(round=index, query_start=(index % 15) * 512, **record)
                )
                if (index + 1) % 100 == 0:
                    save(path, result)
                    print(f"{method} k={k}: {index + 1}/{cfg['search_rounds']}", flush=True)
        result["statistics_ms"] = {
            name: distribution([row[name] for row in result["samples"]])
            for name in ("score_gpu_ms", "prepare_gpu_ms", "operator_gpu_ms", "wall_ms")
        }
        result["branch_counts"] = dict(Counter(row["branch"] for row in result["samples"]))
        result["status"] = "complete"
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(path, result)


def report(cfg: dict, out: Path) -> dict:
    """Summarize completed cases and make paper/scoring and preparation plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for method in METHODS:
        for k in cfg["ks"]:
            path = out / f"{method}_k{k}.json"
            preflight_path = out / f"{method}_k{k}_preflight.json"
            preflight = json.loads(preflight_path.read_text()) if preflight_path.exists() else {}
            case = (
                json.loads(path.read_text())
                if path.exists()
                else (preflight if preflight.get("status") == "failed" else {"status": "not_run"})
            )
            row = dict(
                method=method,
                k=k,
                status=case["status"],
                paper_ms=PAPER[method].get(k),
                result=str(path),
                error=case.get("error"),
                preflight_status=preflight.get("status", "not_run"),
            )
            if case["status"] == "complete":
                row.update({name: values["mean"] for name, values in case["statistics_ms"].items()})
                row.update(
                    branch_counts=case["branch_counts"],
                    peak_pytorch_bytes=max(s["peak_pytorch_bytes"] for s in case["samples"]),
                )
            rows.append(row)
    summary = dict(
        complete=all(row["status"] == "complete" for row in rows),
        cases=rows,
        run=json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {},
        protocol=cfg,
        units="ms per 512-query batch against 1M documents",
        comparison="Author scoring phase vs dense MRL GPU interval; preparation excluded",
        limitation="Repeated cached corpus; not the authors' sampled full corpus. Width 32 is additional.",
    )
    save(out / "summary.json", summary)
    lines = [
        "| k | Paper MRL | Our MRL | Paper CSRv2 | Author CSRv2 on our vectors | Path |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for k in cfg["ks"]:
        pair = [
            next(row for row in rows if row["method"] == method and row["k"] == k)
            for method in METHODS
        ]
        values = [
            "—" if value is None else f"{value:.3f}"
            for row in pair
            for value in (row["paper_ms"], row.get("score_gpu_ms"))
        ]
        lines.append(
            f"| {k} | "
            + " | ".join(values)
            + f" | {pair[1].get('branch_counts', pair[1]['status'])} |"
        )
    (out / "comparison.md").write_text(
        "Scoring-only mean latency, ms per 512-query batch.\n\n" + "\n".join(lines) + "\n"
    )
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 150})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")
    for method, color in (("mrl", "#275991"), ("csrv2", "#aa491f")):
        measured = [r for r in rows if r["method"] == method and r["status"] == "complete"]
        axes[0].plot(
            [r["k"] for r in measured],
            [r["score_gpu_ms"] for r in measured],
            "o-",
            color=color,
            label=f"Ours · {method.upper()}",
        )
        axes[0].plot(
            list(PAPER[method]),
            list(PAPER[method].values()),
            "--",
            color=color,
            label=f"Paper · {method.upper()}",
        )
    csr = [r for r in rows if r["method"] == "csrv2" and r["status"] == "complete"]
    for metric, label in (
        ("prepare_gpu_ms", "Preparation"),
        ("score_gpu_ms", "Scoring"),
        ("operator_gpu_ms", "Complete operator"),
    ):
        axes[1].plot([r["k"] for r in csr], [r[metric] for r in csr], "o-", label=label)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(cfg["ks"], labels=cfg["ks"])
        ax.minorticks_off()
        ax.set_yscale("log")
        ax.set_xlabel("MRL dimensions / CSRv2 active features")
        ax.set_ylabel("Mean ms / 512-query batch")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_title("Scoring only")
    axes[1].set_title("Author CSRv2 timing phases")
    if not csr:
        axes[1].set_ylim(0.001, 1)
        axes[1].text(
            0.5,
            0.5,
            "No completed CSRv2 cases",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
        )
    fig.savefig(out / "scoring_and_preparation.png")
    fig.savefig(out / "scoring_and_preparation.pdf")
    plt.close(fig)
    return summary


def orchestrate(cfg: dict, config_path: Path, out: Path) -> None:
    """Preflight the grid, check complete-call budget, then run isolated cases."""
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*_k*.json")):
        raise FileExistsError(f"Choose a new run_name instead of mixing results in {out}")
    cases = [(method, k) for method in METHODS for k in cfg["ks"]]
    command = [sys.executable, "-m", "csrv2_repro.e7_author_scoring", "--config", str(config_path)]
    state = dict(status="preflight", provenance=e7.provenance(cfg), author_source=author_sources())
    save(out / "run.json", state)
    try:
        for method, k in cases:
            state.update(method=method, k=k)
            save(out / "run.json", state)
            subprocess.run(
                command + ["--method", method, "--k", str(k), "--preflight-only"], check=True
            )
        predictions = []
        for method, k in cases:
            case = json.loads((out / f"{method}_k{k}_preflight.json").read_text())
            predictions.append(
                (cfg["search_warmup"] + cfg["search_rounds"])
                * max(row["wall_ms"] for row in case["probes"])
                / 1000
            )
        estimate = 1.5 * sum(predictions) + len(cases) * cfg["setup_allowance_seconds"]
        deadline = float(os.environ.get("E7_AUTHOR_DEADLINE", time.time() + 14_100))
        save(
            out / "budget.json",
            dict(
                estimated_sweep_seconds=estimate,
                remaining_seconds=deadline - time.time(),
                safety_factor=1.5,
            ),
        )
        if estimate > deadline - time.time():
            raise RuntimeError(
                "Preflight predicts the complete calls exceed the remaining allocation"
            )
        state["status"] = "benchmarking"
        for method, k in cases:
            state.update(method=method, k=k)
            save(out / "run.json", state)
            subprocess.run(command + ["--method", method, "--k", str(k)], check=True)
        state["status"] = "complete"
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(out / "run.json", state)
        report(cfg, out)


def main() -> None:
    """Run one isolated worker or the complete scoring-only experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--k", type=int)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    cfg = e7.load_config(args.config)
    if cfg["ks"] != [2, 4, 8, 16, 32, 64] or cfg["query_batch_size"] != 512:
        parser.error("This experiment requires the six fixed widths and 512-query batches")
    if (args.method is None) != (args.k is None) or (
        args.k is not None and args.k not in cfg["ks"]
    ):
        parser.error("Internal workers require both --method and a configured --k")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible A100 40 GB")
    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30:
        raise RuntimeError("Expected one A100 40 GB")
    torch.set_float32_matmul_precision("highest")
    out = e7.RESULTS / "E7" / cfg["run_name"]
    with torch.inference_mode():
        if args.method:
            worker(cfg, args.method, args.k, args.preflight_only, out)
        else:
            orchestrate(cfg, args.config.resolve(), out)


if __name__ == "__main__":
    main()
