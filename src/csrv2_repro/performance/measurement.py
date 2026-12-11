"""Raw synchronized timings and calibrated CUDA stream intervals.

CUDA intervals describe stream elapsed time, not isolated kernel arithmetic.
Wall time and CPU/GPU intervals overlap and must not be added together.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from csrv2_repro.common import write_json

from . import scoring, selection

_OUTER_EVENTS: dict[str, tuple] = {}


def save(path: Path, payload: dict) -> None:
    """Atomically checkpoint metadata, including partial runs and failed cases."""
    temporary = path.with_suffix(".tmp")
    write_json(temporary, payload)
    temporary.replace(path)


def sync(device: torch.device) -> None:
    """Finish queued CUDA work at a batch boundary."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def distribution(samples: list[float]) -> dict:
    """Retain all observations when computing mean, spread and tail latency."""
    return dict(
        mean=float(np.mean(samples)),
        median=float(np.median(samples)),
        p95=float(np.percentile(samples, 95)),
        std=float(np.std(samples)),
    )


class Markers:
    """Reusable, preinitialized events for each block's backend/selection and the merge."""

    def __init__(self, device: torch.device, blocks: int) -> None:
        """Allocate events before warm-ups; CPU fallback records wall phase intervals."""
        self.device = device
        names = [
            "total",
            "query_prepare",
            "merge",
            *[
                f"{phase}:{i}"
                for i in range(blocks)
                for phase in ("backend", "selection", "initialization", "accumulation")
            ],
        ]
        self.events = (
            {
                name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for name in names
            }
            if device.type == "cuda"
            else {}
        )
        for pair in self.events.values():
            for event in pair:
                event.record()
        sync(device)
        self.used: dict[str, float | None] = {}

    def call(self, name: str, fn: Callable, *args):
        """Bracket one operation without synchronizing between GPU phases."""
        if self.events:
            begin, end = self.events[name]
            begin.record()
            result = fn(*args)
            end.record()
            self.used[name] = None
        else:
            start = time.perf_counter()
            result = fn(*args)
            self.used[name] = 1000 * (time.perf_counter() - start)
        return result

    def read(self) -> dict:
        """Read only after batch synchronization; sum like phases across blocks."""
        values: dict[str, float] = {}
        for name, cpu_ms in self.used.items():
            ms = self.events[name][0].elapsed_time(self.events[name][1]) if self.events else cpu_ms
            phase = name.split(":")[0] + "_ms"
            values[phase] = values.get(phase, 0.0) + float(ms)
        if "total_ms" in values:
            values["other_stream_ms"] = max(
                0.0,
                values["total_ms"]
                - sum(
                    v
                    for k, v in values.items()
                    if k not in ("total_ms", "initialization_ms", "accumulation_ms")
                ),
            )
        return values


def execute(
    blocks: list[torch.Tensor],
    query: torch.Tensor,
    method: str,
    selector: str,
    top_n: int,
    scope: str,
    markers: Markers | None = None,
    layouts: list[str] | None = None,
):
    """Run scoring or complete exact search; query is already backend-ready for scoring."""

    def call(name: str, fn: Callable, *args):
        """Avoid recording events on an uninstrumented call."""
        return markers.call(name, fn, *args) if markers else fn(*args)

    if scope == "search":
        query = call("query_prepare", scoring.prepare_query, query, method)
    best_scores, best_ids = [], []
    offset = 0
    for i, block in enumerate(blocks):
        output = call(f"backend:{i}", scoring.score, block, query, method, markers, i)
        if layouts is not None:
            layouts.append(str(output.layout))
        if scope == "search":
            best, ids = call(
                f"selection:{i}",
                selection.select,
                output,
                top_n,
                selector,
                scoring.document_major(method),
            )
            best_scores.append(best)
            best_ids.append(ids + offset)
        offset += output.shape[0 if scoring.document_major(method) else 1]
        if scope == "search" or i + 1 < len(blocks):
            del output
    if scope == "scoring":
        return output
    return call("merge", selection.merge, best_scores, best_ids, top_n)


def measure(call: Callable, device: torch.device, markers: Markers | None = None) -> tuple:
    """Time one complete call; statistics and event reads are outside the wall timer."""
    sync(device)
    if markers:
        markers.used.clear()
    resident = peak = None
    if device.type == "cuda":
        resident = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    # Keep a reusable outer interval even if internal phase markers are disabled.
    # Event construction/initialization is outside the wall timer and amortized per device.
    outer = None
    if device.type == "cuda":
        if markers and markers.events:
            outer = markers.events["total"]
        else:
            key = str(device)
            if key not in _OUTER_EVENTS:
                _OUTER_EVENTS[key] = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
                for event in _OUTER_EVENTS[key]:
                    event.record()
                sync(device)
            outer = _OUTER_EVENTS[key]
    start = time.perf_counter()
    if outer:
        outer[0].record()
    output = call()
    if outer:
        outer[1].record()
    if markers and markers.events:
        markers.used["total"] = None
    sync(device)
    elapsed = 1000 * (time.perf_counter() - start)
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device)
    sample = dict(
        wall_ms=elapsed,
        resident_bytes=resident,
        peak_allocated_bytes=peak,
        extra_peak_bytes=peak - resident if peak is not None else None,
    )
    if outer:
        sample["total_ms"] = outer[0].elapsed_time(outer[1])
    if markers:
        sample.update(markers.read())
        if not markers.events:
            sample["other_wall_ms"] = max(0.0, elapsed - sum(markers.read().values()))
    return output, sample


def calibrate(
    call: Callable, device: torch.device, markers: Markers, pairs: int, tolerance: float
) -> dict:
    """Pair the same work with/without markers in alternating order after warm-up."""
    samples = []
    for index in range(pairs):
        pair = {}
        for marked in (False, True) if index % 2 == 0 else (True, False):
            output, stats = measure(
                lambda: call(markers if marked else None), device, markers if marked else None
            )
            pair["marked_ms" if marked else "plain_ms"] = stats["wall_ms"]
            del output
        samples.append(pair)
    differences = [x["marked_ms"] - x["plain_ms"] for x in samples]
    relative = float(np.median(differences) / np.median([x["plain_ms"] for x in samples]))
    return dict(
        samples=samples,
        median_relative_overhead=relative,
        tolerance=tolerance,
        accepted=max(0.0, relative) <= tolerance,
    )


def summarize(samples: list[dict]) -> dict:
    """Summarize available numeric phase times, keeping raw samples alongside them."""
    fields = {key for row in samples for key in row if key.endswith("_ms")}
    return {key: distribution([row[key] for row in samples if key in row]) for key in fields}
