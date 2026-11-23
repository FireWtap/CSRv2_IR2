"""Locate the cost of warmed, one-block CSR scoring at k=64 on the E7 workload."""

import argparse
import gzip
import hashlib
import json
import logging
import os
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from csrv2_repro import e7_profiling as e7
from diagnose_e7_sparse import int32_csr, query_batch
from diagnose_e7_sparse_duplicates import select_csr_rows

RUN_NAME = "retrieval8_1m_spmm_trace"


def score(documents: torch.Tensor, columns: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    """Write [N, B] scores from CSR [N, H] times contiguous dense [H, B]."""
    return torch.addmm(output, documents, columns, beta=0, out=output)


def verify_scores(documents: torch.Tensor, queries: torch.Tensor, output: torch.Tensor) -> list:
    """Check real query batches and zero overwrite at up to 64 spread-out documents."""
    ids = torch.linspace(
        0,
        documents.shape[0] - 1,
        min(64, documents.shape[0]),
        device=queries.device,
    ).long()
    selected = select_csr_rows(documents, ids).to_dense()  # Small [64, H] reference.
    checks = []
    for start in (0, 3072, None):
        batch = (
            queries.new_zeros((output.shape[1], queries.shape[1]))
            if start is None
            else (query_batch(queries, start, output.shape[1]))
        )
        columns = batch.T.contiguous()
        actual = score(documents, columns, output)
        torch.testing.assert_close(actual[ids], selected @ columns, atol=1e-6, rtol=1e-5)
        assert actual.data_ptr() == output.data_ptr(), "The output buffer was not reused"
        checks.append(dict(query_start=start, documents=len(ids), queries=output.shape[1]))
    return checks


def measure_score(
    documents: torch.Tensor,
    columns: torch.Tensor,
    output: torch.Tensor,
    events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None,
) -> dict:
    """Time only scoring and its completion, optionally enclosing it in CUDA events."""
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if events is not None:
        events[0].record()
    score(documents, columns, output)
    if events is not None:
        events[1].record()
    torch.cuda.synchronize()
    wall_ms = 1000 * (time.perf_counter() - start)
    return dict(
        wall_ms=wall_ms,
        cuda_ms=events[0].elapsed_time(events[1]) if events else None,
        peak_pytorch_bytes=torch.cuda.max_memory_allocated(),
        extra_peak_bytes=torch.cuda.max_memory_allocated() - resident,
    )


def gpu_trace_summary(trace: dict) -> dict:
    """Aggregate actual device activities, keeping overlapping kernel times distinct."""
    activities = defaultdict(lambda: dict(calls=0, total_ms=0.0))
    intervals = []
    for event in trace["traceEvents"]:
        category = event.get("cat")
        if category not in ("kernel", "gpu_memcpy", "gpu_memset") or event.get("ph") != "X":
            continue
        row = activities[category, event["name"]]
        row["calls"] += 1
        row["total_ms"] += event["dur"] / 1000
        intervals.append((event["ts"], event["ts"] + event["dur"]))
    union_us = 0.0
    end = float("-inf")
    for left, right in sorted(intervals):
        union_us += max(0, right - max(left, end))
        end = max(end, right)
    return dict(
        activities=sorted(
            [
                dict(category=category, name=name, **row)
                for (category, name), row in activities.items()
            ],
            key=lambda row: row["total_ms"],
            reverse=True,
        ),
        device_activity_union_ms=union_us / 1000,
        summed_device_activity_ms=sum(row["total_ms"] for row in activities.values()),
        note="Kernel sums may overlap; CPU and GPU times must not be added together.",
    )


def capture_trace(
    documents: torch.Tensor,
    queries: torch.Tensor,
    output: torch.Tensor,
    events: tuple[torch.cuda.Event, torch.cuda.Event],
    path: Path,
) -> dict:
    """Trace three scoring calls after preparing their inputs outside the profiler."""
    columns = [(start, query_batch(queries, start).T.contiguous()) for start in (0, 3072, 7168)]
    torch.cuda.synchronize()
    samples = []
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=True,
        with_stack=False,
    ) as profile:
        for start, batch in columns:
            with torch.profiler.record_function(f"e7_score_query_start_{start}"):
                samples.append(
                    dict(
                        query_start=start,
                        **measure_score(documents, batch, output, events),
                    )
                )
    # Shape/stack capture is disabled to avoid retaining tensors or adding copies.
    # The trace is diagnostic; its instrumented durations are not headline latency.
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = path.with_suffix("")
    profile.export_chrome_trace(str(raw_path))
    trace = json.loads(raw_path.read_text())
    summary = gpu_trace_summary(trace)
    with raw_path.open("rb") as source, gzip.open(path, "wb") as destination:
        shutil.copyfileobj(source, destination)
    raw_path.unlink()
    operators = [
        dict(
            name=row.key,
            calls=row.count,
            self_cpu_ms=row.self_cpu_time_total / 1000,
            inclusive_cpu_ms=row.cpu_time_total / 1000,
            self_cuda_ms=row.self_device_time_total / 1000,
            inclusive_cuda_ms=row.device_time_total / 1000,
            self_cuda_memory_bytes=row.self_device_memory_usage,
        )
        for row in profile.key_averages()
    ]
    if not any(row["category"] == "kernel" for row in summary["activities"]):
        raise RuntimeError(f"No CUDA kernels captured; inspect profiler permissions and {path}")
    return dict(
        path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        samples=samples,
        operators=operators,
        **summary,
    )


@torch.inference_mode()
def main() -> None:
    """Load unchanged cached vectors, measure scoring, then save a separate CUDA trace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    cfg = e7.load_config(parser.parse_args().config)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible A100 40 GB")
    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30:
        raise RuntimeError("This diagnostic requires one A100 40 GB")
    torch.set_float32_matmul_precision("highest")
    destination = e7.RESULTS / "E7" / RUN_NAME / "diagnostic.json"
    result = dict(
        complete=False,
        provenance=e7.provenance(cfg),
        cuda=torch.version.cuda,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        operation="torch.addmm(output, D_csr, Q.T.contiguous(), beta=0, out=output)",
        timer="Scoring only; query preparation, normalization and top-k excluded",
        fp32_matmul_precision=torch.get_float32_matmul_precision(),
        allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        gpu_total_memory_bytes=gpu.total_memory,
        samples=[],
    )
    try:
        rows = e7.load_rows(cfg)
        vectors, files = e7.load_cached(cfg, rows, e7.upstream_prompts(), Path(cfg["cache_root"]))
        _, indices, _ = next(e7.search_corpora(cfg, rows))
        if indices is None or len(indices) != 1_000_000:
            raise ValueError("Expected the saved 1M-row corpus")
        result.update(
            manifest_sha256=hashlib.sha256(Path(cfg["manifest"]).read_bytes()).hexdigest(),
            corpus_indices_sha256=hashlib.sha256(indices.astype("<i8", copy=False)).hexdigest(),
            input_files=files,
        )
        baseline = e7.RESULTS / "E7" / "retrieval8_1m_spmm_buffer" / "diagnostic.json"
        previous = json.loads(baseline.read_text())
        for key in ("manifest_sha256", "corpus_indices_sha256"):
            if result[key] != previous[key]:
                raise ValueError(f"Workload differs from {baseline}: {key}")
        result["baseline"] = str(baseline)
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
            "csrv2",
            64,
            sae,
            16_384,
            torch.device("cuda"),
            indices,
        )
        documents = int32_csr(e7.join_csr_rows(chunks))  # [1M, 10240], 64 entries/row.
        del chunks, sae, vectors, rows
        if queries.shape != (7_344, 10_240) or documents.shape != (1_000_000, 10_240):
            raise ValueError("Unexpected document or query dimensions")
        if not bool((documents.crow_indices().diff() == 64).all()):
            raise ValueError("Expected exactly 64 stored features per document")
        if not bool((queries.count_nonzero(dim=1) == 64).all()):
            raise ValueError("Expected exactly 64 active features per query")
        output = queries.new_empty((1_000_000, 512))
        result.update(
            k=64,
            documents=documents.shape[0],
            features=documents.shape[1],
            search_blocks=1,
            query_batch_size=512,
            queries=len(queries),
            index_dtype=str(documents.col_indices().dtype),
            dtype=str(output.dtype),
            output_bytes=output.numel() * output.element_size(),
            output_stride=list(output.stride()),
            checks=verify_scores(documents, queries, output),
        )
        events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for event in events:
            event.record()
        for start in (0, 2048, 3072):
            score(documents, query_batch(queries, start).T.contiguous(), output)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print("Verified k=64, 1M rows, 512 queries; timing 15 paired batches", flush=True)
        for index, start in enumerate(range(0, len(queries), 512)):
            columns = query_batch(queries, start).T.contiguous()  # [H, B], outside timer.
            for marked in (False, True) if index % 2 == 0 else (True, False):
                result["samples"].append(
                    dict(
                        query_start=start,
                        markers=marked,
                        **measure_score(documents, columns, output, events if marked else None),
                    )
                )
        result["timing_summary"] = dict(
            unmarked_wall_ms_median=statistics.median(
                row["wall_ms"] for row in result["samples"] if not row["markers"]
            ),
            marked_wall_ms_median=statistics.median(
                row["wall_ms"] for row in result["samples"] if row["markers"]
            ),
            marked_cuda_ms_median=statistics.median(
                row["cuda_ms"] for row in result["samples"] if row["markers"]
            ),
        )
        e7.write_json(destination, result)  # Preserve timings if CUDA profiling fails.
        print(result["timing_summary"], flush=True)
        trace_path = Path(os.environ.get("SCRATCH_ROOT", e7.OUTPUTS)) / "e7" / "traces"
        result["trace"] = capture_trace(
            documents,
            queries,
            output,
            events,
            trace_path / RUN_NAME / "scoring.json.gz",
        )
        result["complete"] = True
    except Exception as exc:
        result["failure"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        e7.write_json(destination, result)
        print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
