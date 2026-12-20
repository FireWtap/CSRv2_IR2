"""Shared entry points for the notebooks and command line."""

from __future__ import annotations

import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from . import archive, cpu, tables

ROOT = Path(__file__).resolve().parents[3]
SHA256 = "b57f754b549836c59011512b572210902cbd163674cd028848e78b9a49b5c3c2"
QUESTIONS = {1: ((1, 2, 3), (1,)), 2: ((4, 5, 7), (2, 3)), 3: ((6,), (4, 5))}


def measurements(bundle=None, sha256=SHA256):
    """By default only accept the checked submission archive, wherever it was placed."""
    path = Path(bundle or os.environ.get("CSRV2_BUNDLE", ROOT / "outputs/csrv2-v1.json.gz"))
    return archive.load(path, sha256)


def table(data, number):
    """Return report data at calculation precision. Include reference columns if available."""
    result = tables.TABLES[number](data)
    if number == 1 and "targets" in data:
        refs = np.array(data["targets"]["1"])[:, ::2]
        for j, name in enumerate((*archive.FAMILIES, "mean")):
            result.insert(result.columns.get_loc(name), name + " (original)", refs[:, j])
    return result


def details(data, rq):
    """Return the quantities used in the text, alongside the main tables."""
    if rq == 1:
        enc = data["encoding"]
        scoring = [
            dict(
                case=case,
                clock=field,
                ms=np.mean(values),
                source="mean" if len(values) == 1 else "samples",
            )
            for case, fields in data["scoring"].items()
            for field, values in fields.items()
        ]
        sparse = tables.generalization(data).iloc[2]
        dense = tables.generalization(data).iloc[4]
        storage = [
            dict(
                bytes=8 * k,
                sparse_k=k,
                dense_width=2 * k,
                sparse_ndcg=sparse[str(k)],
                dense_ndcg=dense[str(2 * k)],
            )
            for k in archive.BUDGETS[:-1]
        ]
        return {
            "adapter_scores": pd.DataFrame(
                dict(model=model, k=int(k), protocol=split, task=task, ndcg=score)
                for model, runs in data["adapters"].items()
                for k, splits in runs.items()
                for split, scores in splits.items()
                for task, score in scores.items()
            ),
            "intervals": tables.intervals(data),
            "scoring": pd.DataFrame(scoring),
            "equal_storage": pd.DataFrame(storage),
            "encoding": pd.DataFrame(
                [
                    dict(
                        dense_hours=enc["dense"] / 3600,
                        additional_seconds=enc["csrv2"] - enc["dense"],
                        overhead_pct=100 * (enc["csrv2"] / enc["dense"] - 1),
                    )
                ]
            ),
        }
    if rq == 2:
        raw = cpu.frame(data)
        selected = cpu.choose(raw)
        extra = (
            (selected.k == 4)
            & (selected.panel == "HNSW")
            & (selected.model != cpu.MODELS[0])
            & selected.eligible
        )
        features = [
            dict(head=head, k=int(k), **r)
            for head, budgets in data["workload"].items()
            for k, r in budgets.items()
        ]
        return {
            "gpu_rates": tables.gpu_rates(data),
            "workload": pd.DataFrame(features),
            "cpu_settings": selected,
            "cpu_plotted": selected[selected.per_model | extra],
            "cpu_repeats": raw[raw.stage == "confirm"],
        }
    if rq == 3:
        rows = []
        for code in archive.SPARSE:
            info = data["features"][code]
            for k, (dead, width) in info["inactive"].items():
                if k == "natural":
                    continue
                rows.append(
                    dict(
                        model=code, k=int(k), inactive=dead, dimensions=width, fraction=dead / width
                    )
                )
        return {
            "inactivity": pd.DataFrame(rows),
            "feature_terms": pd.DataFrame(data["feature_terms"]),
            "overlap": pd.DataFrame(
                dict(
                    model=code,
                    pairs=r["pairs"],
                    positive=r["positive"],
                    random=r["random"],
                    unmatched_lower_bound=max(0.0, 1 - r["positive"]),
                )
                for code, r in data["features"].items()
            ),
            "interventions": pd.DataFrame(data["intervention"]),
            "transfer": pd.DataFrame(data["transfer"]),
            "lifts": pd.DataFrame(
                tables.feature_lifts(data),
                columns=["coherence", "overlap", "tfidf"],
                index=archive.SPARSE,
            )
            .rename_axis("model")
            .reset_index(),
        }
    raise ValueError("Choose research question 1, 2 or 3")


def reproduce(data, output, *, rq=None, table_number=None, figure=None):
    """Generate only the requested products, leaving unrelated files intact."""
    from .figures import save

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if table_number is not None:
        requested = [([table_number], [], None)]
    elif figure is not None:
        requested = [([], [figure], None)]
    else:
        requested = [(*QUESTIONS[q], q) for q in ([rq] if rq else QUESTIONS)]
    products = []
    for numbers, plots, question in requested:
        frames = {f"table{n}": table(data, n) for n in numbers}
        if question:
            frames.update(details(data, question))
        for name, frame in frames.items():
            frame.to_csv(output / f"{name}.csv", index=False)
            products.append(f"{name}.csv")
        for n in plots:
            save(data, n, output)
            products.extend([f"figure{n}.png", f"figure{n}.pdf"])
    return products


def record(output, products, sha256):
    """Write an audit record for this invocation."""
    from datetime import datetime, timezone

    from ..common import UPSTREAM_TEXT, _git, write_json

    checkout = (ROOT / ".git").exists()
    submodule = (UPSTREAM_TEXT.parent / ".git").exists()
    info = dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        git_commit=_git("rev-parse", "HEAD") if checkout else None,
        git_dirty=bool(_git("status", "--porcelain")) if checkout else None,
        upstream_commit=_git("rev-parse", "HEAD", cwd=UPSTREAM_TEXT) if submodule else None,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        config={"bundle_sha256": sha256},
        packages={p: version(p) for p in ("numpy", "matplotlib", "pandas")},
    )
    revision = ROOT / "outputs/revision.json"
    if not checkout and revision.is_file():
        source = json.loads(revision.read_text())
        for field in ("git_commit", "upstream_commit", "gpusparse_commit"):
            info[field] = source[field]
    write_json(
        output / "summary.json",
        dict(provenance=info, files={n: archive.digest(output / n) for n in products}),
    )
