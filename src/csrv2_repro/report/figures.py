"""Manuscript plots. Each function accepts the decoded measurement archive."""

import matplotlib.pyplot as plt
import numpy as np

from . import cpu
from .archive import BUDGETS, HEADS, SPARSE
from .tables import feature_lifts, gpu_rates

palette = {
    "Qwen": "#30343B",
    "MRL": "#2366A2",
    "CSRv2": "#B63D45",
    "SPLADEv3": "#B89A16",
    "CSRv2-linear": "#933B70",
    "SPLADE-linear": "#C65D16",
}
native, released = palette["MRL"], palette["CSRv2"]
heads = ["Linear MRL", "CSRv2-linear", "SPLADE-linear"]
sparse = ["Released CSRv2", *heads[1:]]
colors = dict(zip(heads, [native, palette["CSRv2-linear"], palette["SPLADE-linear"]]))
colors["Released CSRv2"] = released
markers = dict(zip(heads, ["o", "s", "D"]))
ink = "#172d40"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": ink,
    "axes.labelcolor": ink,
    "xtick.color": ink,
    "ytick.color": ink,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#c6cfd5",
    "axes.axisbelow": True,
    "grid.color": "#e2e8ec",
    "grid.linewidth": 0.7,
    "legend.frameon": False,
    "figure.dpi": 124,
    "pdf.fonttype": 42,
}


def ticks(ax, vals):
    ax.set_xscale("log")
    ax.set_xticks(vals, [f"{v:g}" for v in vals])
    ax.minorticks_off()


def budget_curve(ax, model, series, offsets):
    """Connect only measured budgets in increasing order, never in latency order."""
    ordered = sorted(series)
    x, y = np.array([series[k] for k in ordered]).T
    dense = model == heads[0]
    ax.plot(
        x,
        y,
        color=colors[model],
        lw=1.35,
        ls="--" if dense else "-",
        marker=markers[model],
        ms=[4.6, 4.25, 3.25][heads.index(model)],
        mfc="white",
        mew=1,
        label=model,
    )
    if offsets is None:
        return
    for budget, offset in zip((ordered[0], ordered[-1]), offsets):
        if offset is None:
            continue
        endpoint(ax, series[budget], budget, offset, colors[model], dense)


def endpoint(ax, xy, budget, offset, color, dense=False):
    from matplotlib import patheffects as pe

    dx, dy = offset
    label = ("d" if dense else "k") + f"={budget}"
    ax.annotate(
        label,
        xy,
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        ha="center",
        va="center",
        size=7.35,
        weight="medium",
        path_effects=[pe.withStroke(linewidth=2.3, foreground="white")],
        zorder=6,
    )


def full_qwen_point(ax, x, score):
    ax.plot(
        [x],
        [score],
        marker="*",
        ls="none",
        ms=10.6,
        color=palette["Qwen"],
        mec="white",
        mew=0.55,
        zorder=5,
        label="Full Qwen (2,560)",
    )


def search_layout(titles):
    fig, axes = plt.subplots(1, len(titles), figsize=(8.55, 2.88), sharey=True)
    fig.subplots_adjust(
        left=0.072, right=0.99, top=0.75, bottom=0.205, wspace=0.17 if len(titles) == 4 else 0.135
    )
    for ax, title in zip(axes, titles):
        letter, name = title.split("  ", 1)
        ax.set_title(f"({letter}) {name}", loc="left", pad=6, fontsize=9.1, weight="bold")
        ax.grid(axis="y", linewidth=0.55)
        ax.tick_params(length=0, labelsize=8.1, pad=4)
        ax.set_ylim(-5, 74)
        ax.set_yticks(range(0, 71, 10))
    axes[0].set_ylabel("MRR@10 × 100")
    return fig, axes


def model_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    qwen_label = next(name for name in labels if name.startswith("Full Qwen"))
    fig.legend(
        [by_label[name] for name in [*heads, qwen_label]],
        [*heads, qwen_label],
        loc="upper center",
        ncol=4,
        fontsize=9,
        handlelength=2.2,
        handletextpad=0.5,
        columnspacing=1.75,
    )


def scoring(data):
    """Figure 1. GPU time per batch with and without matching and preparation."""
    ks = [2, 4, 8, 16, 64]

    def means(method, field, budgets=ks):
        return [np.mean(data["scoring"][f"mixed_{method}_{k}"][field]) for k in budgets]

    fig, ax = plt.subplots(figsize=(4.55, 3.04))
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.18, top=0.75)
    ax.set_yscale("log")
    ticks(ax, ks)
    ax.set_xlim(1.6, 81)
    ax.set_ylim(0.037, 400)
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.grid(axis="y", linewidth=0.55)
    ax.tick_params(length=0, pad=4)
    ax.set_xlabel("Active features or dense prefix length")
    ax.set_ylabel("Milliseconds per batch")
    ax.plot(ks, means("mrl", "backend_ms"), "-o", lw=1.5, ms=4, color=native, label="Native MRL")
    ax.plot(
        ks,
        means("csrv2_kernel", "operator_gpu_ms"),
        "-s",
        lw=1.5,
        ms=4,
        color=released,
        label="CSRv2 with preparation",
    )
    ax.plot(
        ks,
        means("csrv2_kernel", "score_gpu_ms"),
        "--s",
        lw=1.5,
        ms=4,
        mfc="white",
        color=released,
        label="CSRv2 scoring only",
    )
    ax.plot(
        ks,
        means("native_spmm", "backend_ms"),
        "-.D",
        lw=1.45,
        ms=3.5,
        color="#087f78",
        label="SpMM",
    )
    ax.plot(
        ks[:-1],
        means("native_spgemm", "backend_ms", ks[:-1]),
        ":^",
        lw=1.7,
        ms=4.2,
        color="#54636b",
        label="SpGEMM",
    )
    for order, top in [([1, 2], 1.0), ([0, 3, 4], 0.916)]:
        fig.legend(
            handles=[ax.lines[i] for i in order],
            loc="upper center",
            bbox_to_anchor=(0.52, top),
            ncol=len(order),
            fontsize=8.7,
            handletextpad=0.5,
            handlelength=2.2,
            columnspacing=1.4,
        )
    for method, field, digits in [
        ("csrv2_kernel", "operator_gpu_ms", 2),
        ("mrl", "backend_ms", 2),
        ("csrv2_kernel", "score_gpu_ms", 3),
    ]:
        value = means(method, field, [2])[0]
        ax.annotate(
            f"{value:.{digits}f}",
            (2, value),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )
    return fig


def search(data):
    """Figure 2. Compare canonical effectiveness and actual device rankings."""
    gpu, canonical = {}, {}
    budgets = list(BUDGETS)
    rates = gpu_rates(data)
    qwen = rates[(rates.code == "qwen")].iloc[0]
    qwen_rate, qwen_mrr = qwen.qps, qwen.mrr
    for row in rates[rates.prefix == "rq2_das6"].itertuples():
        if row.code not in HEADS:
            continue
        model = HEADS[row.code]
        gpu.setdefault((model, row.backend), {})[row.k] = (row.qps / 1000, row.mrr)
        canonical[model, row.k] = (
            100 * data["quality"][f"rq2_das6_{row.code}_k{row.k}"]["mrr_at_10"]
        )
    fig, axes = search_layout(
        ["a  FP32 effectiveness", "b  SpGEMM", "c  GPUSparse", "d  FlashRetrieve"]
    )

    # Compress the empty interval between 64 and 2,560 and mark the axis break.
    def budget_axis(ax):
        log_budgets = np.log2([1, *budgets, 2560, 5120])
        positions = [0, 1, 2, 3, 4, 5, 6, 7.7, 8.7]
        ax.set_xscale(
            "function",
            functions=(
                lambda x: np.interp(np.log2(np.maximum(x, 1)), log_budgets, positions),
                lambda u: np.exp2(np.interp(u, positions, log_budgets)),
            ),
        )
        ax.set_xlim(1.5, 3700)
        ax.set_xticks([*budgets, 2560], [*map(str, budgets), "2,560"])
        gap = ax.get_xaxis_transform()
        x = np.exp2(np.interp([6.76, 6.93], positions, log_budgets))
        ax.plot(x, [0, 0], transform=gap, color="white", clip_on=False, lw=3)
        ax.plot(
            x,
            [0, 0],
            transform=gap,
            ls="none",
            marker=[(-0.36, -1), (0.36, 1)],
            color="#8392a1",
            ms=6,
            mew=0.85,
            clip_on=False,
        )

    budget_axis(axes[0])
    full_qwen_point(axes[0], 2560, qwen_mrr)
    fig.text(
        axes[0].get_position().x0 + axes[0].get_position().width / 2, 0.045, "Entries", ha="center"
    )
    for model in heads:
        budget_curve(axes[0], model, {k: (k, canonical[model, k]) for k in budgets}, None)

    # The two sparse curves start within a few pixels of each other. Share the k=2 label.
    gpu_panels = [
        ("spgemm", [3, 10, 30, 100, 400], [(14, 1), (13, 9), (0, 9), (0, 9)], (-12, -2)),
        ("gpusparse", [3, 6, 12, 24], [(-14, 1), (-3, 9), (4, 9), (-3, 9)], (-14, -3)),
        ("flash", [3, 10, 30, 100, 300, 800], [(14, 0), (9, 9), (1, 9), (7, 9)], (-13, -3)),
    ]
    for ax, (backend, labels, (start, end, csr_end, splade_end), shared) in zip(
        axes[1:], gpu_panels
    ):
        ticks(ax, labels)
        for model, offsets in zip(heads, [(start, end), (None, csr_end), (None, splade_end)]):
            method = "gemm" if model == heads[0] else backend
            budget_curve(ax, model, gpu[model, method], offsets)
        endpoint(ax, gpu[heads[1], backend][budgets[0]], budgets[0], shared, ink)
        full_qwen_point(ax, qwen_rate / 1000, qwen_mrr)
        ax.margins(x=0.085)
    fig.text(0.65, 0.045, "Throughput (thousands of queries/s)", ha="center")
    model_legend(fig, axes[0])
    return fig


def inactivity(data):
    """Figure 5. Share of dictionary entries unused by the document collection."""
    inactive_caps = BUDGETS
    unused_share = {}
    for model, code in zip(sparse, SPARSE, strict=True):
        values = data["features"][code]["inactive"]
        unused_share[model] = [values[str(k)][0] / values[str(k)][1] for k in inactive_caps]
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(4.65, 2.85))
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.19, top=0.86)
    ax.set_title("Inactive features on MTEB", fontsize=10.4, weight="bold", loc="left", pad=9)
    ax.tick_params(length=0, pad=5, labelsize=8.5)
    ax.set_xticks(range(len(inactive_caps)), inactive_caps)
    ax.set_xlim(-1, len(inactive_caps) - 0.78)
    ax.set_ylim(-0.014, 0.215)
    ax.set_yticks(np.arange(0, 0.201, 0.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", lw=0.6)
    ax.set_xlabel("Feature cap per document, $k$", labelpad=6)
    for model, symbol in zip(sparse, ["^", "s", "D"]):
        y = unused_share[model]
        ax.plot(
            range(len(y)),
            y,
            lw=1.6,
            marker=symbol,
            ms=5 if symbol != "D" else 4.3,
            mew=1.15,
            mfc="white",
            color=colors[model],
            label=model,
        )
        ax.annotate(
            f"{y[0]:.1%}",
            (0, y[0]),
            xytext=(-6, 0),
            textcoords="offset points",
            color=colors[model],
            ha="right",
            va="center",
            size=8.7,
            weight="bold",
        )
    ax.legend(
        loc="upper right",
        fontsize=8.6,
        handlelength=2,
        handletextpad=0.65,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
        borderaxespad=0.12,
    )
    return fig


def features(data):
    """Figure 4. Mean differences from the corresponding controls."""
    feature_stats = feature_lifts(data)
    fig, axes = plt.subplots(1, 3, figsize=(8.85, 2.25), sharey=True)
    fig.subplots_adjust(left=0.18, top=0.72, bottom=0.15, wspace=0.21)
    titles = ["a   Within-task coherence", "b   Shared features", "c   Across collections"]
    units = ["Δ pairwise cosine", "Δ mean shared features", "Δ TF–IDF cosine"]
    for j, ax in enumerate(axes):
        ax.set_title(titles[j], loc="left", pad=21, fontsize=9.5, weight="bold")
        ax.text(0, 1.04, units[j], transform=ax.transAxes, fontsize=8.5, color="#54636b")
        limit = 0.56
        ax.set_xlim(0, limit)
        ax.set_xticks([])
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
        for i, (m, values) in enumerate(zip(sparse, feature_stats)):
            v = values[j]
            ax.barh(i, v, height=0.48, color=colors[m])
            ax.text(v + limit * 0.035, i, f"{v:+.3f}", va="center", fontsize=9)
    axes[0].set_yticks(range(3), sparse)
    axes[0].invert_yaxis()
    return fig


def draw(data, number):
    """Return one figure without modifying the caller's plotting defaults."""
    with plt.rc_context():
        if number == 3:
            return cpu.plot(cpu.frame(data))
        plt.rcParams.update(STYLE)
        return {1: scoring, 2: search, 4: features, 5: inactivity}[number](data)


def save(data, number, output):
    """Write a publication PDF with TrueType fonts plus the corresponding PNG."""
    with plt.rc_context({"pdf.fonttype": 42}):
        fig = draw(data, number)
        try:
            for ext in ("pdf", "png"):
                fig.savefig(
                    output / f"figure{number}.{ext}",
                    # Keep rendering reproducible across runs. The summary records the time.
                    metadata={"CreationDate": None} if ext == "pdf" else None,
                    dpi=165 if number == 3 else 155,
                    bbox_inches="tight",
                    pad_inches=0.12 if number == 3 else 0.09,
                )
        finally:
            plt.close(fig)


def show(data, number):
    """Display an explicit PNG in a notebook, even with a noninteractive backend."""
    from io import BytesIO

    from IPython.display import Image, display

    fig = draw(data, number)
    try:
        with BytesIO() as buffer:
            fig.savefig(buffer, format="png", dpi=155, bbox_inches="tight")
            display(Image(data=buffer.getvalue()))
    finally:
        plt.close(fig)
