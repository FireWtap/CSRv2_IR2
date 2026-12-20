"""MS MARCO CPU replay and Pareto selection for Figure 3."""

import itertools
import json
import re
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["Linear MRL", "CSRv2-linear", "SPLADE-linear"]
PANELS = ["Exact", "Inverted", "HNSW"]
METHOD = {
    "faiss_flat": 0,
    "numba_taat_exact": 0,
    "faiss_ivf": 1,
    "seismic": 1,
    "faiss_hnsw": 2,
    "kannolo_hnsw": 2,
}
REPS = ("linear_mrl", "csrv2_linear", "linear_splade")


def read(path):
    return json.loads(path.read_bytes())


def judged(root):
    folder = root / "E7/artifacts/msmarco_1m_inputs"
    with (folder / "manifest.jsonl").open() as f:
        qids = [json.loads(line)["id"] for line in itertools.islice(f, 6980)]
    labels = read(folder / "qrels.json")
    assert set(qids) == set(labels) and len(labels) == 6980
    wanted = {p for rel in labels.values() for p, g in rel.items() if g > 0}
    pids = (folder / "passage_ids.txt").read_text().split()
    ids = {p: i for i, p in enumerate(pids) if p in wanted}
    assert len(ids) == len(wanted) == 7433 and len(pids) == 1000000
    return np.array(
        [(i, ids[p]) for i, q in enumerate(qids) for p, g in labels[q].items() if g > 0]
    ).T


def collect(root: Path) -> pd.DataFrame:
    """Rescore archived top tens and verify latency samples against each run summary."""
    truth, positive = judged(root)
    order = np.random.default_rng(42).permutation(6980)[:1000].tolist()
    results = []
    for rep, model in zip((*REPS, "qwen"), (*MODELS, "Full Qwen")):
        full = rep == "qwen"
        runs = [("original", "rq2_das6_cpu_" + rep)]
        if full:
            runs = [("reference", "msmarco1m_das6_dense_mrl_hi")]
            scan = read(root / "E11/rq2_das6_cpu_qwen_flat/summary.json")
            assert scan["query_rows"] == order
        elif rep != "linear_mrl":
            runs += [(s, f"rq2_seismic19c_{rep}_{s}") for s in ("initial", "refine", "confirm")]
        for stage, run in runs:
            folder = root / "E11" / run
            a = read(folder / "summary.json")
            assert a["status"] == "complete"
            if not full:
                assert a["query_rows"] == order
                if stage == "original":
                    inputs = a["inputs"]
                else:
                    assert all(inputs[k] == v for k, v in a["inputs"].items())
            batch = [r for r in a["points"] if not full or r["dim_or_k"] == 2560]
            print("Replaying", run, len(batch), flush=True)

            def fetch(r):
                base = r["name"]
                ranking = (folder / "rankings" / (base + ".npy")).read_bytes()
                latency = None if full else (folder / (base + "_ms.npy")).read_bytes()
                return ranking, latency

            for offset in range(0, len(batch), 32):
                chunk = batch[offset : offset + 32]
                with ThreadPoolExecutor(max_workers=4) as pool:
                    raw = list(pool.map(fetch, chunk))
                for r, (ranking, latency) in zip(chunk, raw, strict=True):
                    k, name, method = r["dim_or_k"], r["name"], r["method"]
                    ids = np.load(BytesIO(ranking))
                    assert ids.shape == (6980, 10) and ids.min() >= -1 and ids.max() < 1000000
                    rr = np.zeros(6980)
                    hit = ids[truth] == positive[:, None]
                    np.maximum.at(rr, truth, (hit / np.arange(1, 11)).max(axis=1))
                    mrr = rr.mean() * 100
                    assert abs(mrr - r["mrr@10"]) < 1e-7, (name, mrr)
                    timing = run
                    lat = r["lat_p50_ms"]
                    if not full:
                        samples = np.load(BytesIO(latency))
                    elif r["exact"]:
                        timing = "rq2_das6_cpu_qwen_flat"
                        samples = np.array(scan["points"][0]["lat_samples_ms"])
                        lat = scan["points"][0]["lat_p50_ms"]
                    else:
                        samples = None
                    if samples is not None:
                        assert samples.shape == (1000,) and abs(np.median(samples) - lat) < 1e-9
                    params = r.get("param", "")
                    if method == "seismic":
                        opts = dict(re.findall(r"(\w+)=([.\d]+)", params))
                        pars = [
                            int(r.get("n_postings", opts.get("n_postings"))),
                            float(r.get("heap_factor", opts.get("heap_factor"))),
                            r.get("query_cut", k),
                            r.get("centroid_fraction", 0.1),
                            r.get("summary_energy", 0.4),
                        ]
                        params = "post={}, heap={}, cut={}, centroid={}, energy={}".format(*pars)
                    results.append(
                        dict(
                            model=model,
                            panel=PANELS[METHOD[method]],
                            method=method,
                            k=k,
                            params=params,
                            stage=stage,
                            name=name,
                            mrr=mrr,
                            ms=lat,
                            score_recall=r["score_recall"],
                            run=run,
                            timing_run=timing,
                        )
                    )
    df = pd.DataFrame(results)
    assert len(df) == 376 + 912 + 85 + 16
    return df


KEY = ["model", "method", "k", "params"]


def front(rows):
    x = rows.sort_values(["ms", "mrr"], ascending=[True, False])
    return x[x.mrr > x.mrr.cummax().shift(fill_value=-np.inf)]


def choose(df, *, extended=True, repeats=False, recall=95, original=False):
    a = df[df.model != "Full Qwen"]
    if not extended:
        a = a[a.k <= 64]
    if original:
        a = a[a.stage == "original"]
    elif not repeats:
        a = a[a.stage != "confirm"]
    # Select by protocol before filtering for fidelity. No fastest-of-repeats selection.
    a = a.drop_duplicates(KEY, keep="last").copy()
    a["eligible"] = (a.score_recall >= recall) | (a.panel == "Exact")
    a["per_model"] = a["per_panel"] = a["overall"] = False
    ok = a[a.eligible]
    for fields, flag in [(["panel", "model"], "per_model"), (["panel"], "per_panel")]:
        for _, g in ok.groupby(fields):
            a.loc[front(g).index, flag] = True
    a.loc[front(ok).index, "overall"] = True
    return a


def plot(df: pd.DataFrame):
    """Draw the final per-model frontiers, including the 128-dimensional control."""
    a = choose(df)
    refs = (
        df[(df.model == "Full Qwen") & (df.score_recall >= 95)]
        .sort_values("ms")
        .drop_duplicates("panel")
    )
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    ink, gray = "#162d42", "#506779"
    palette = dict(zip(MODELS, ("#1667ad", "#a33275", "#cf5705")))
    symbols = dict(zip(MODELS, ("o", "s", "D")))
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelcolor": ink,
            "text.color": ink,
            "axes.titleweight": "bold",
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.edgecolor": "#bccbd5",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
        }
    )

    def style(ax, lim, ticks):
        ax.set_xscale("log")
        ax.set_xlim(lim)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(length=0, pad=5, labelsize=9.4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde6ed", lw=0.7)
        ax.grid(axis="x", color="#edf2f5", lw=0.55)

    def line(ax, g, model):
        g = g.sort_values("ms")
        ax.plot(
            g.ms,
            g.mrr,
            color=palette[model],
            ls="--" if model == MODELS[0] else "-",
            lw=1.5,
            marker=symbols[model],
            ms=4.1,
            mec="white",
            mew=0.55,
            zorder=3,
        )

    def annotate(ax, pt, text, dx, dy, color=None):
        ann = ax.annotate(
            text,
            (pt.ms, pt.mrr),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=9,
            weight="medium",
            zorder=8,
            color=color or palette.get(pt.model, ink),
            arrowprops=dict(
                arrowstyle="-", color=color or palette.get(pt.model, ink), lw=0.75, shrinkB=4
            ),
        )
        ann.set_path_effects([pe.withStroke(linewidth=2.7, foreground="white")])

    legend = [
        Line2D(
            [],
            [],
            color=palette[m],
            ls="--" if i == 0 else "-",
            marker=symbols[m],
            markersize=5,
            label=m,
        )
        for i, m in enumerate(MODELS)
    ]
    star = Line2D([], [], ls="", marker="*", markersize=11, color=ink, label="Full Qwen")
    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.48), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.18, top=0.765, wspace=0.105)
    fig.legend(
        handles=legend + [star],
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        columnspacing=2.5,
    )
    opts = [
        ("(a)  Exact search", (0.004, 920), [0.01, 0.1, 1, 10, 100, 500]),
        ("(b)  Inverted indexes", (0.014, 60), [0.02, 0.05, 0.1, 0.3, 1, 3, 10, 30]),
        ("(c)  HNSW", (0.016, 3), [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]),
    ]
    for i, (ax, (title, lim, ticks)) in enumerate(zip(axs, opts)):
        style(ax, lim, ticks)
        ax.set_title(title, loc="left", pad=11, size=11)
        ax.set_ylim(-3, 73)
        ax.set_yticks(range(0, 71, 10))
        panel = a[(a.panel == PANELS[i]) & a.eligible]
        for m in MODELS:
            g = panel[panel.model == m]
            line(ax, g[g.per_model], m)
            # Show eligible two- and four-feature points even where dominated.
            if i == 2 and m != MODELS[0]:
                ultra = g[g.k <= 4]
                ax.scatter(
                    ultra.ms,
                    ultra.mrr,
                    facecolors="white",
                    edgecolors=palette[m],
                    marker=symbols[m],
                    s=72 if m == MODELS[1] else 22,
                    linewidths=1.2,
                    zorder=5,
                )
        pt = refs[refs.panel == PANELS[i]].iloc[0]
        ax.scatter(pt.ms, pt.mrr, marker="*", color=ink, s=106, zorder=5)

        def pick(m, k):
            return panel[(panel.model == MODELS[m]) & (panel.k == k)].sort_values("ms").iloc[0]

        if i == 0:
            annotate(ax, pick(1, 2), "k = 2", 17, -11)
            annotate(ax, pick(1, 4), "k = 4", -5, 16)
            annotate(ax, pick(2, 32), "k = 32", -18, 17)
            annotate(ax, pick(0, 128), "d = 128", 15, 16)
        elif i == 1:
            annotate(ax, pick(1, 4), "k = 4", 0, 15)
            annotate(ax, pick(0, 64), "d = 64", -12, 17)
            annotate(ax, pick(1, 64), "k = 64", 1, 16)
        else:
            annotate(ax, pick(0, 64), "d = 64", -7, 16)
            t = panel[
                (panel.k == 128)
                & (panel.method == "faiss_hnsw")
                & panel.params.str.contains("efS=64")
            ].iloc[0]
            annotate(ax, t, "d = 128", -11, 15)
            annotate(ax, pick(1, 32), "k = 32", 11, -17)
            annotate(ax, pick(1, 4), "k = 4", 20, 14)
            annotate(ax, pick(2, 4), "k = 4", -20, -14)
    axs[0].set_ylabel("MRR@10  (×100)")
    fig.text(0.52, 0.005, "Median latency per query (ms, log scale)", ha="center")
    return fig


def frame(data):
    """Preserve empty index parameters as strings for exact scans."""
    return pd.DataFrame(data["cpu"]).fillna({"params": ""})
