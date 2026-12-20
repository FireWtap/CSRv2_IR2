"""Compare independent measurements to the numbers typeset in the report."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import cpu
from .tables import TABLES, intervals

STEMS = (
    "reproduction",
    "heldout",
    "generalization",
    "budget64",
    "checkpoint-search",
    "replacement",
    "transfer",
)


def transcribe(directory: Path):
    """Extract numeric targets from the seven LaTeX tables in manuscript row order."""
    targets = {}
    for number, stem in enumerate(STEMS, 1):
        rows = []
        for line in (directory / (stem + ".tex")).read_text().splitlines():
            if " & " not in line:
                continue
            cells = line.split(" & ")
            if number == 1 and cells[1] not in ("Qwen", "Native MRL", "CSRv2-linear", "CSRv2"):
                continue
            if number in (2, 6) and not cells[0][0].isdigit():
                continue
            if cells[0] in ("Model", "Adapter", "Training collection"):
                continue
            skip = {1: 2, 4: 2, 7: 2}.get(number, 1)
            text = " ".join(cells[skip:]).replace(",", "")
            rows.append([float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", text)])
        targets[str(number)] = rows
    return targets


def verify(data):
    """Use printed precision, with a separate tolerance for percentage changes."""
    counts = {}
    for number, build in TABLES.items():
        target = np.asarray(data["targets"][str(number)])
        if number == 1:
            target = target[:, 1::2]
        skip = {1: 2, 4: 2, 7: 2}.get(number, 1)
        actual = build(data).iloc[:, skip:].to_numpy(dtype=float)
        if actual.shape != target.shape or not np.isfinite(actual).all():
            raise ValueError(f"Table {number}: missing rows or non-finite scores")
        tolerance = np.full(target.shape, 0.0050001)
        if number == 6:
            tolerance[:, ::2] = 0.0500001
        if number == 7:
            tolerance[:, 0] = 0
        for row, col in np.argwhere(abs(target - actual) > tolerance):
            raise ValueError(
                f"Table {number}, row {row + 1}, value {col + 1}: expected {target[row, col]}, got {actual[row, col]}"
            )
        counts[f"table{number}"] = actual.size
    points = cpu.choose(cpu.frame(data))
    selected = (len(points), int(points.eligible.sum()), int(points.per_model.sum()))
    if selected != (1252, 652, 134):
        raise ValueError(
            f"Unexpected CPU sweep size, qualifying count or frontier size: {selected}"
        )
    estimates = intervals(data).iloc[[0, 5, 6], 1:].to_numpy()
    np.testing.assert_allclose(
        estimates,
        [[5.95, 5.21, 6.70], [0.32, -0.36, 1.0], [1.19, 0.39, 2.0]],
        atol=0.005001,
        rtol=0,
    )
    return dict(cells=counts, cpu_sweep=selected, intervals=3)
