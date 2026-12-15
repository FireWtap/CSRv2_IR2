"""E11 figure: quality vs latency, index size and build time on MS MARCO 1M (CPU), one PNG with three panels.

Reads results/E11/msmarco1m_cpu/points.csv and, if present, results/E11/msmarco1m_taat/points.csv (compiled exact
CSRv2), the kannolo_hnsw rows of results/E11/msmarco1m_kannolo/points.csv (CSRv2 + HNSW) and
results/E11/msmarco1m_splade/points.csv (SPLADE-v3, same pruning as the GPU part). Colour = representation,
marker = index: circle = HNSW graph, square = Seismic inverted index, hollow = exact search. matplotlib is not a project dependency, so run it with a throwaway one:

    uv run --with matplotlib==3.10.3 python scripts/plot_E11.py [--metric mrr@10] [--out results/E11/figures/e11_pareto.png]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# dataviz reference palette, first five categorical slots in order (validated, light mode)
COL = {"dense": "#257de0", "mrl": "#f47230", "csrv2": "#00b894", "splade": "#f2a600", "csrv2_linear": "#ee7fac"}
INK, MUTED, GRID, BG = "#191919", "#666666", "#e6e6e6", "#ffffff"
FAMILIES = {  # (rep, method) -> (label, uses an index)
    ("dense", "faiss_hnsw"): ("Dense 2560 + HNSW", True),
    ("mrl", "faiss_hnsw"): ("MRL + HNSW", True),
    ("dense", "faiss_ivf"): ("Dense 2560 + IVF", True),
    ("mrl", "faiss_ivf"): ("MRL + IVF", True),
    ("csrv2", "seismic"): ("CSRv2 + Seismic", True),
    ("csrv2", "kannolo_hnsw"): ("CSRv2 + HNSW", True),
    ("splade", "seismic"): ("SPLADE-v3 + Seismic", True),
    ("splade", "kannolo_hnsw"): ("SPLADE-v3 + HNSW", True),
    ("csrv2_linear", "seismic"): ("CSRv2-linear + Seismic", True),
    ("csrv2_linear", "kannolo_hnsw"): ("CSRv2-linear + HNSW", True),
    ("dense", "faiss_flat"): ("Dense 2560, exact", False),
    ("mrl", "faiss_flat"): ("MRL, exact", False),
    ("csrv2", "numba_taat_exact"): ("CSRv2, exact (compiled)", False),
    ("splade", "numba_taat_exact"): ("SPLADE-v3, exact (compiled)", False),
    ("csrv2_linear", "numba_taat_exact"): ("CSRv2-linear, exact (compiled)", False),
}
MARKER = {"seismic": "s", "faiss_ivf": "D"}  # everything else: circle
# (file, methods taken from it; None = all in FAMILIES). The kANNolo run's flat/MRL rows duplicate msmarco1m_cpu.
SOURCES = [("results/E11/msmarco1m_cpu/points.csv", None), ("results/E11/msmarco1m_taat/points.csv", None),
           ("results/E11/msmarco1m_kannolo/points.csv", {"kannolo_hnsw"}),
           ("results/E11/msmarco1m_splade/points.csv", None),
           ("results/E11/msmarco1m_ivf/points.csv", {"faiss_ivf"}),
           ("results/E11/msmarco1m_linear/points.csv", None)]
PANELS = [("lat_mean_ms", "Latency per query, 1 thread", "ms"),
          ("index_mb", "Index size", "MB"),
          ("build_s", "Build time, 96 threads (indexes only)", "s")]
METRIC_NAME = {"mrr@10": "MRR@10", "ndcg@10": "nDCG@10", "recall@10": "Recall@10"}


def load(sources) -> list[dict]:
    rows = []
    for f, only in sources:
        p = ROOT / f
        if not p.exists():
            continue
        for r in csv.DictReader(open(p)):
            if (r["rep"], r["method"]) not in FAMILIES or (only and r["method"] not in only):
                continue
            r = dict(r)
            for k in ["dim_or_k", "mrr@10", "ndcg@10", "recall@10", "lat_mean_ms", "build_s"]:
                r[k] = float(r[k])
            r["index_mb"] = int(r["index_bytes"]) / 1e6
            rows.append(r)
    return rows


def frontier(pts: list[dict], xk: str, yk: str) -> list[dict]:
    best, out = -1.0, []
    for p in sorted(pts, key=lambda p: (p[xk], -p[yk])):
        if p[yk] > best:
            out.append(p)
            best = p[yk]
    return out


def fmt_unit(unit: str):
    def f(v, _):
        if unit == "MB" and v >= 1000:
            return f"{v / 1000:g} GB"
        return f"{v:g} {unit}"
    return FuncFormatter(f)


def panel(ax, rows, xk, title, unit, yk):
    pts = [r for r in rows if r[xk] > 0]
    if xk == "build_s":  # flat indexes only copy the vectors: no build to compare
        pts = [r for r in pts if FAMILIES[(r["rep"], r["method"])][1]]
    xs = [p[xk] for p in pts]
    lo, hi = min(xs) / 1.6, max(xs) * 1.6
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)

    gf = frontier(pts, xk, yk)
    sx, sy = [gf[0][xk]], [0.0]
    for i, p in enumerate(gf):
        if i:
            sx.append(p[xk]); sy.append(gf[i - 1][yk])  # noqa: E702
        sx.append(p[xk]); sy.append(p[yk])  # noqa: E702
    sx.append(hi); sy.append(gf[-1][yk])  # noqa: E702
    ax.fill_between(sx, sy, 0, step=None, color=INK, alpha=0.055, lw=0, zorder=0)
    ax.plot(sx[1:], sy[1:], color=INK, lw=1.3, alpha=0.75, zorder=4, solid_joinstyle="miter")
    gset = {p["name"] for p in gf}

    for (rep, method), (label, indexed) in FAMILIES.items():
        fp = [p for p in pts if p["rep"] == rep and p["method"] == method]
        if not fp:
            continue
        c = COL[rep]
        ff = frontier(fp, xk, yk)
        ax.plot([p[xk] for p in ff], [p[yk] for p in ff], color=c, lw=1.6, alpha=0.5,
                ls="-" if indexed else (0, (3, 2)), zorder=2)
        for on in (False, True):
            sel = [p for p in fp if (p["name"] in gset) == on]
            if not sel:
                continue
            ax.scatter([p[xk] for p in sel], [p[yk] for p in sel], s=46 if on else 26, marker=MARKER.get(method, "o"),
                       facecolor=c if indexed else BG, edgecolor=c if not indexed else BG,
                       linewidth=1.4 if not indexed else 0.8, alpha=1 if on else 0.3, zorder=5 if on else 3)
    for p in gf:
        ax.scatter([p[xk]], [p[yk]], s=130, marker=MARKER.get(p["method"], "o"), facecolor="none", edgecolor=INK,
                   linewidth=1.1, zorder=6)

    ax.set_title(title, loc="left", fontsize=12.5, fontweight="semibold", color=INK, pad=10)
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(fmt_unit(unit))
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=6)
    ax.text(0.99, 0.02, "log scale", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=MUTED)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="mrr@10", choices=list(METRIC_NAME))
    ap.add_argument("--out", default="results/E11/figures/e11_pareto.png")
    ap.add_argument("--kannolo", default=SOURCES[2][0], help="points.csv of the kANNolo run")
    args = ap.parse_args()
    rows = load(SOURCES[:2] + [(args.kannolo, SOURCES[2][1])] + SOURCES[3:])
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": BG, "axes.facecolor": BG})

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    for ax, (xk, title, unit) in zip(axes, PANELS):
        panel(ax, rows, xk, title, unit, args.metric)
    ymax = max(r[args.metric] for r in rows)
    axes[0].set_ylim(0, (int(ymax * 1.08) // 10 + 1) * 10)
    axes[0].set_ylabel(METRIC_NAME[args.metric], color=MUTED, fontsize=11)

    fig.text(0.012, 0.975, "On CPU, MRL + HNSW and SPLADE-v3 + Seismic share the latency frontier; CSRv2 is never on it above MRR 8",
             fontsize=16, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.915, "MS MARCO passages, 1M-passage subset, 6,980 dev queries. Each dot is one setting "
             "(k or dims, efSearch, n_postings, heap_factor).\nColour is the representation, marker the index: circle = HNSW graph (FAISS for dense/MRL, kANNolo for sparse), square = Seismic inverted index, diamond = FAISS IVF, hollow = exact.\nRinged dots form the Pareto frontier across all methods; "
             "the shaded area is beaten by it. SPLADE-v3 is trained on MS MARCO (in-domain reference); sparse codes pruned to top-k.", fontsize=10.5, color=MUTED, va="top", linespacing=1.5)

    present = {(r["rep"], r["method"]) for r in rows}
    handles = []
    for (rep, method), (label, indexed) in FAMILIES.items():
        if (rep, method) in present:
            handles.append(Line2D([], [], marker=MARKER.get(method, "o"), ls="", ms=8, mfc=COL[rep] if indexed else BG,
                                  mec=BG if indexed else COL[rep], mew=1.4, label=label))
    handles.append(Patch(facecolor=INK, alpha=0.12, edgecolor=INK, lw=1.2, label="beaten by the Pareto frontier"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, 0.025), handletextpad=0.4, columnspacing=1.8)
    fig.text(0.988, 0.008, "E11 · Snellius genoa, AMD EPYC 9654 · FAISS 1.16, Seismic 0.5.4, kANNolo 0.19", ha="right",
             fontsize=8.5, color="#9a9a9a")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.74, bottom=0.24, wspace=0.08)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
