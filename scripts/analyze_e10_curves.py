"""Plot recorded E10 curves and diagnose saved prefixes; never updates weights."""

import json
import math
import subprocess
from csrv2_repro.common import load_config
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytrec_eval
import torch
from torch.nn import functional as F

from csrv2_repro.common import write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.linear_mrl import LinearMRL, epoch_batches, mrl_loss

OUT = Path("results/E10/diagnostics")
FIG = Path("outputs/E10/diagnostics")
KS = [2, 4, 16, 64, 2560]


def read(path):
    return json.loads(Path(path).read_text())


def curves():
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    summaries = [read(f"results/E10/trial-{i}/summary.json") for i in range(6)]
    vals = [read(f"results/E10/trial-{i}/validation_history.json") for i in range(6)]
    selected = summaries[5]
    h = selected["history"]
    axes[0, 0].plot([r["epoch"] for r in h], [r["loss"] for r in h], color="#1864ab")
    axes[0, 0].set(
        title="Selected trial: combined training loss",
        ylabel="Mean contrastive loss over five prefixes",
    )
    for k in KS:
        axes[0, 1].plot(
            [r["epoch"] for r in vals[5]],
            [r["per_task"]["NFCorpus"][str(k)] for r in vals[5]],
            marker=".",
            label=f"k={k}",
        )
    axes[0, 1].set(
        title="Selected trial: validation at each dimension",
        ylabel="NFCorpus validation nDCG@10 × 100",
    )
    axes[0, 1].legend(ncol=3, fontsize=9)
    records = []
    for i, (s, v) in enumerate(zip(summaries, vals)):
        label = f"lr={s['config']['lr']:g}, τ={s['config']['temperature']:g}"
        for j, k in enumerate([2, 4]):
            ax = axes[1, j]
            ax.plot(
                [r["epoch"] for r in v],
                [r["per_task"]["NFCorpus"][str(k)] for r in v],
                label=label,
                linewidth=2 if i == 5 else 1.2,
                linestyle="-" if i % 2 else "--",
            )
            ax.set(
                title=f"k={k}: all six trials",
                ylabel="NFCorpus validation nDCG@10 × 100",
                ylim=(0, 4.5),
            )
        records.append(
            dict(
                trial=i,
                low_k={
                    str(k): dict(
                        initial=v[0]["per_task"]["NFCorpus"][str(k)],
                        best=max(v, key=lambda r: r["per_task"]["NFCorpus"][str(k)]),
                        final=v[-1]["per_task"]["NFCorpus"][str(k)],
                    )
                    for k in [2, 4]
                },
            )
        )
    axes[1, 1].legend(fontsize=8, loc="lower right")
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)
        ax.axvline(40, color="black", alpha=0.4, linestyle=":", label="selected epoch 40")
    fig.suptitle(
        "E10 linear MRL: loss improves, but the smallest prefixes remain weak\nDotted line: selected checkpoint (epoch 40); validation every 8 epochs",
        fontsize=14,
    )
    fig.savefig(FIG / "training_curves.png", dpi=170)
    fig.savefig(FIG / "training_curves.pdf")
    plt.close(fig)
    return records


def geometry(z):
    z = z.double()
    norms = z.norm(dim=1)
    unit = F.normalize(z, dim=1)
    centered = unit - unit.mean(0)
    eig = torch.linalg.eigvalsh(centered.T @ centered / len(unit)).clamp_min(0)
    rank = eig.sum().square() / eig.square().sum().clamp_min(1e-30)
    return dict(
        zero_vectors=int((norms < 1e-12).sum()),
        norm_min=float(norms.min()),
        norm_median=float(norms.median()),
        mean_direction_length=float(unit.mean(0).norm()),
        covariance_effective_rank=float(rank),
        covariance_eigenvalues=eig.tolist(),
    )


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    curve_summary = curves()
    cfg = load_config(Path("configs/E10_linear_mrl.toml"))
    root = Path(read("results/E10/submission.json")["root"])
    bundlepath = Path(cfg["dataset"])
    bundle = read(bundlepath)
    spec = bundle["tasks"]["NFCorpus"]
    indexpath = bundlepath.parent / spec["index"]
    assert file_sha256(indexpath) == spec["sha256"]
    index = read(indexpath)

    def array(shard):
        assert file_sha256(Path(shard["path"])) == shard["sha256"]
        return np.load(shard["path"])

    docs = torch.from_numpy(np.concatenate([array(s) for s in index["corpus"]["shards"]]))
    dids = index["corpus"]["ids"]
    drows = {d: i for i, d in enumerate(dids)}
    parts = {}
    for partition in ["train", "validation"]:
        p = index["partitions"][partition]
        qids = p["query_ids"]
        parts[partition] = dict(
            qids=qids,
            qrows={q: i for i, q in enumerate(qids)},
            qrels=p["qrels"],
            vectors=torch.from_numpy(array(p["shard"])[p["rows"]].copy()),
        )
        pool = {
            "NFCorpus": {
                q: tuple(d for d, g in p["qrels"][q].items() if g > 0 and d in drows) for q in qids
            }
        }
        parts[partition]["batches"] = epoch_batches(pool, 128, 1227, 0)
    report = dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config=cfg,
        training_provenance=read("results/E10/trial-5/summary.json")["provenance"],
        dataset_sha256=bundle["sha256"],
        manifest_sha256=bundle["manifest_sha256"],
        method="CPU diagnostics on NFCorpus train and native validation only; fixed epoch-0 query batches; no optimizer updates; no test selection",
        scoring_precision="FP32 projection followed by FP64 prefix normalization and cosine for retrieval probes; official GPU scores unchanged. Near ties can produce small nDCG differences.",
        limitations="Only aggregate historical training loss was logged. Prefix losses below are fixed-batch checkpoint probes, not historical loss curves. Gradient probes cover four NFCorpus training batches only.",
        curves=curve_summary,
        checkpoints={},
    )
    plot_samples = {}
    for tag, filename in [
        ("identity", None),
        ("selected_epoch40", "best.pth"),
        ("final_epoch128", "last.pth"),
    ]:
        model = LinearMRL(2560)
        if filename:
            path = root / "trial-5" / filename
            saved = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["state_dict"])
            identity = dict(checkpoint_sha256=file_sha256(path), epoch=saved["epoch"])
        else:
            identity = dict(epoch=0)
        model.eval()
        with torch.no_grad():
            dz = model(docs)
            qzs = {p: model(v["vectors"]) for p, v in parts.items()}
        result = dict(**identity, prefixes={}, gradients=[])
        for k in KS:
            per_k = {}
            if k <= 64:
                per_k["document_geometry"] = geometry(dz[:, :k])
            for partition, data in parts.items():
                qz = qzs[partition]
                loss_total = 0.0
                baseline_total = 0.0
                count = 0
                for _, qs, ds in data["batches"]:
                    qi = [data["qrows"][q] for q in qs]
                    di = [drows[d] for d in ds]
                    mask = torch.tensor([[data["qrels"][q].get(d, 0) > 0 for d in ds] for q in qs])
                    loss_total += float(mrl_loss(qz[qi], dz[di], mask, [k], 0.2)) * len(qs)
                    baseline_total += math.log(len(ds)) * len(qs)
                    count += len(qs)
                # Float64 normalized cosine gives a reference for float32 tie effects.
                sim = (
                    F.normalize(qz[:, :k].double(), dim=1)
                    @ F.normalize(dz[:, :k].double(), dim=1).T
                )
                scores, indices = sim.topk(100, dim=1)
                rankings = {
                    q: {dids[j]: v for j, v in zip(ix, ss)}
                    for q, ix, ss in zip(data["qids"], indices.tolist(), scores.tolist())
                }
                ndcg = pytrec_eval.RelevanceEvaluator(data["qrels"], {"ndcg_cut.10"}).evaluate(
                    rankings
                )
                mask = torch.tensor(
                    [[data["qrels"][q].get(d, 0) > 0 for d in dids] for q in data["qids"]]
                )
                positive_mean = float(torch.stack([s[m].mean() for s, m in zip(sim, mask)]).mean())
                unjudged_mean = float(torch.stack([s[~m].mean() for s, m in zip(sim, mask)]).mean())
                stats = dict(
                    prefix_loss=loss_total / count,
                    uniform_prediction_loss=baseline_total / count,
                    ndcg_at_10_x100=float(100 * np.mean([v["ndcg_cut_10"] for v in ndcg.values()])),
                    mean_positive_cosine=positive_mean,
                    mean_unjudged_cosine=unjudged_mean,
                    top1_top10_cosine_gap_median=float((scores[:, 0] - scores[:, 9]).median()),
                )
                if k <= 64:
                    stats["query_geometry"] = geometry(qz[:, :k])
                per_k[partition] = stats
                if partition == "validation" and tag == "selected_epoch40" and k in [2, 4, 16, 64]:
                    rng = np.random.default_rng(1227)
                    pos = sim[mask].numpy()
                    neg = sim[~mask].numpy()
                    plot_samples[k] = (
                        rng.choice(pos, min(len(pos), 20000), replace=False),
                        rng.choice(neg, 20000, replace=False),
                    )
            result["prefixes"][str(k)] = per_k
        if tag == "selected_epoch40":
            for _, qs, ds in parts["train"]["batches"][:4]:
                data = parts["train"]
                q = data["vectors"][[data["qrows"][x] for x in qs]]
                d = docs[[drows[x] for x in ds]]
                qz = model(q).detach().requires_grad_()
                dzb = model(d).detach().requires_grad_()
                mask = torch.tensor([[data["qrels"][x].get(y, 0) > 0 for y in ds] for x in qs])
                grads = []
                for k in KS:
                    loss = mrl_loss(qz, dzb, mask, [k], 0.2)
                    gq, gd = torch.autograd.grad(loss, (qz, dzb))
                    grads.append(gq[:, :4].T @ q + gd[:, :4].T @ d)
                row = {}
                for pos, k in enumerate([2, 4]):
                    own = grads[pos][:k].flatten()
                    others = sum(g[:k] for j, g in enumerate(grads) if j != pos).flatten()
                    row[str(k)] = dict(
                        own_gradient_norm=float(own.norm()),
                        other_prefixes_gradient_norm=float(others.norm()),
                        cosine=float(F.cosine_similarity(own, others, dim=0)),
                    )
                result["gradients"].append(row)
        report["checkpoints"][tag] = result
        print(
            tag,
            json.dumps(
                {
                    k: {p: round(s[p]["ndcg_at_10_x100"], 3) for p in parts}
                    for k, s in result["prefixes"].items()
                }
            ),
            flush=True,
        )
    write_json(OUT / "checkpoint_probes.json", report)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for tag, data in report["checkpoints"].items():
        for ax, partition in zip(axes, ["train", "validation"]):
            ax.plot(
                range(5),
                [data["prefixes"][str(k)][partition]["prefix_loss"] for k in KS],
                marker="o",
                label=tag.replace("_", " "),
            )
            ax.set(
                xticks=range(5),
                xticklabels=KS,
                xlabel="Prefix dimension k",
                ylabel="Contrastive loss",
                title=f"NFCorpus {partition}: same fixed batches",
            )
            ax.grid(alpha=0.2)
    base = report["checkpoints"]["identity"]["prefixes"]["2"]["train"]["uniform_prediction_loss"]
    axes[0].axhline(base, color="gray", linestyle=":", label="uniform predictions")
    base = report["checkpoints"]["identity"]["prefixes"]["2"]["validation"][
        "uniform_prediction_loss"
    ]
    axes[1].axhline(base, color="gray", linestyle=":", label="uniform predictions")
    axes[1].legend(fontsize=8)
    fig.suptitle("Checkpoint probes: separate prefix losses (not historical training curves)")
    fig.savefig(FIG / "prefix_loss_probes.png", dpi=170)
    fig.savefig(FIG / "prefix_loss_probes.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, (k, (positive, negative)) in zip(axes.flat, plot_samples.items()):
        bins = np.linspace(
            min(positive.min(), negative.min()), max(positive.max(), negative.max()), 61
        )
        ax.hist(negative, bins=bins, density=True, alpha=0.55, label="Unjudged documents")
        ax.hist(positive, bins=bins, density=True, alpha=0.55, label="Relevant documents")
        ax.set(title=f"k={k}", xlabel="Query–document cosine", ylabel="Density")
        ax.legend(fontsize=8)
    fig.suptitle("Epoch 40: NFCorpus validation similarity distributions")
    fig.savefig(FIG / "similarity_distributions.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
