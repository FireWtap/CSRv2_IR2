"""Recompute the seven manuscript tables from task scores, rankings and timers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .archive import BUDGETS, FAMILIES, HEADS, MTEB, SOURCES, SPARSE


def reproduction(data):
    """Table 1. E9 rounds family means before averaging. E13 retains full precision."""
    rows = []
    order = [(2560, "Qwen")] + [
        (k, m) for k in MTEB for m in ("Native MRL", "CSRv2-linear", "CSRv2")
    ]
    for k, model in order:
        row = {"budget": k, "model": model}
        scores = []
        for family, n in zip(FAMILIES, (8, 10, 8, 10, 2, 3), strict=True):
            values = data["families"][model][family][str(k)]
            if len(values) != n or any(v is None for v in values.values()):
                raise ValueError(f"Incomplete task set for {model} at {k}, {family}")
            mean = sum(values.values()) / n
            score = mean if model == "CSRv2-linear" else round(mean, 2)
            scores.append(score)
            row[family] = score
        row["mean"] = np.mean(scores)
        rows.append(row)
    return pd.DataFrame(rows)


def heldout(data):
    """Table 2. Macro-average per-task scores, never pool queries across tasks."""
    return pd.DataFrame(
        [
            {
                "budget": k,
                **{
                    model: np.mean(list(data["adapters"][model][str(k)]["heldout"].values()))
                    for model in HEADS.values()
                },
            }
            for k in MTEB
        ]
    )


def _quality(data, key, metric):
    return {str(k): 100 * data["quality"][f"{key}_k{k}"][metric + "_at_10"] for k in BUDGETS}


def generalization(data):
    """Table 3. FP32 nDCG on the identical MS MARCO collection."""
    names = {
        "Released CSRv2": "csrv2",
        "CSRv2-linear (MTEB)": "transfer18_csrv2_linear",
        "CSRv2-linear (MS MARCO)": "rq2_das6_csrv2_linear",
        "Native MRL": "mrl",
        "Linear MRL (MS MARCO)": "rq2_das6_linear_mrl",
    }
    return pd.DataFrame([{"model": m, **_quality(data, key, "ndcg")} for m, key in names.items()])


def gpu_rates(data):
    """Keep device-only FlashRetrieve, wall-clock and canonical FP32 metrics distinct."""
    rows = []
    for run in data["gpu"]:
        clocks = run["clocks"]
        code, k, prefix = run["code"], run["k"], run["prefix"]
        flash = run["backend"] == "flash"
        score = (
            run["returned"]
            if flash
            else data["quality"]["qwen_dense" if code == "qwen" else f"{prefix}_{code}_k{k}"][
                "mrr_at_10"
            ]
        )
        host = 512000 / np.mean(clocks["wall_ms"])
        rate = 512000 / np.mean(clocks["device_search_wall_ms"]) if flash else host
        row = dict(
            code=code,
            k=k,
            prefix=prefix,
            backend=run["backend"],
            mrr=score * 100,
            qps=rate,
            host_qps=host,
        )
        if "selection_ms" in clocks:
            row.update(
                {name: np.mean(clocks[name]) for name in ("backend_ms", "selection_ms", "total_ms")}
            )
            row["selection_pct"] = 100 * row["selection_ms"] / row["total_ms"]
        rows.append(row)
    return pd.DataFrame(rows)


def workload(data):
    """Table 4. Frequency dot products count potential matches before skipping."""
    rates = gpu_rates(data)
    rows = []
    for k in (2, 64):
        for code in ("csrv2_linear", "linear_splade", "spladev3"):
            if code == "spladev3":
                counts = data["lexical"][str(k)]
                q, d = (np.asarray(counts[key], dtype=np.int64) for key in ("query", "document"))
                query, document, visits = q.sum() / 6980, d.sum() / 1000000, (q @ d) / 6980
            else:
                point = data["workload"]["MS_MARCO_" + code][str(k)]
                query, document, visits = (
                    point[name] for name in ("query", "document", "mean_posting_visits")
                )
            rate = rates.query(
                "prefix == 'rq2_das6' and code == @code and backend == 'flash' and k == @k"
            ).qps.item()
            rows.append(
                dict(
                    model=HEADS.get(code, "SPLADE-v3"),
                    k=k,
                    query=query,
                    passage=document,
                    postings=round(visits),
                    qps=round(rate),
                )
            )
    return pd.DataFrame(rows)


def checkpoint(data):
    """Table 5. Selection of checkpoints precedes both timing and quality evaluation."""
    rates = gpu_rates(data)
    values = {}
    for domain, prefix in SOURCES.items():
        scores = _quality(data, prefix + "_csrv2_linear", "mrr")
        values[domain] = np.array([scores[str(k)] for k in (2, 64)])
        selection = rates.query(
            "prefix == @prefix and code == 'csrv2_linear' and backend == 'flash'"
        )
        values[domain + " qps"] = selection.set_index("k").loc[[2, 64], "qps"].to_numpy()
    a, b = values["MTEB"], values["MS MARCO"]
    x, y = values["MTEB qps"], values["MS MARCO qps"]
    return (
        pd.DataFrame(
            [a, b, b - a, x.round(), y.round(), y / x],
            columns=["2", "64"],
            index=[
                "MTEB MRR",
                "MS MARCO MRR",
                "Difference",
                "MTEB queries/s",
                "MS MARCO queries/s",
                "Speedup",
            ],
        )
        .rename_axis("metric")
        .reset_index()
    )


def replacement(data):
    """Table 6. Recalculate both changes from paired baseline and intervention runs."""
    records = {(r["model"], int(r["k"]), r["condition"]): r for r in data["intervention"]}
    rows = []
    for k in (2, 16, 64):
        row = {"k": k}
        for code in SPARSE:
            base, new = (records[code, k, s] for s in ("baseline", "hub_replace"))
            model = HEADS.get(code, "Released CSRv2")
            row[model + " latency %"] = 100 * (
                float(new["median_us"]) / float(base["median_us"]) - 1
            )
            row[model + " MRR delta"] = float(new["mrr10"]) - float(base["mrr10"])
        rows.append(row)
    return pd.DataFrame(rows)


def transfer(data):
    """Table 7. The matched-step SPLADE control is a separate checkpoint."""
    rows = []
    for code, model in HEADS.items():
        for domain, prefix in SOURCES.items():
            variants = [code]
            if code == "linear_splade" and domain == "MTEB":
                variants.append(code + "_matched")
            for variant in variants:
                key = f"{prefix}_{variant}"
                rows.append(
                    dict(
                        model=model,
                        training=domain,
                        epoch=data["checkpoints"][key]["epoch"],
                        **_quality(data, key, "mrr"),
                    )
                )
    return pd.DataFrame(rows)


def feature_lifts(data):
    """Figure 4 uses only the k=2 contrasts against the corresponding controls."""
    transfer = {r["model"]: float(r["tfidf_lift"]) for r in data["transfer"] if int(r["k"]) == 2}
    return [
        (v["coherence"], v["positive"] - v["random"], transfer[code])
        for code in SPARSE
        for v in (data["features"][code],)
    ]


def intervals(data):
    """Appendix D. Paired query resampling in bounded batches with the study seed."""
    per = data["per_query"]
    current = np.array([per[f"rq2_das6_csrv2_linear_k{k}"] for k in BUDGETS])
    prior = np.array([per[f"transfer18_csrv2_linear_k{k}"] for k in BUDGETS])
    diffs = np.vstack([current - prior, current[0] - per["rq2_das6_native_mrl_k16"]]).T
    rng = np.random.default_rng(1227)
    samples = np.concatenate(
        [diffs[rng.integers(0, len(diffs), (50, len(diffs)))].mean(axis=1) for _ in range(100)]
    )
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return pd.DataFrame(
        dict(
            comparison=[f"MS MARCO vs MTEB k={k}" for k in BUDGETS] + ["k=2 vs native d=16"],
            difference=diffs.mean(axis=0),
            lower=lo,
            upper=hi,
        )
    )


TABLES = dict(
    enumerate(
        (reproduction, heldout, generalization, workload, checkpoint, replacement, transfer), 1
    )
)
