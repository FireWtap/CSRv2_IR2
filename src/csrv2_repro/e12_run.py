"""Run E12 transfer and latency on frozen sparse codes. Raw records stay on scratch."""

import gc
import os
import time
from pathlib import Path

import numpy as np
from .e12_project import arguments, check, indices, provenance, read, sha, verify, write
from .e12_transfer import distribution, read_target, source_texts, semantic, top
from .e12_benchmark import compile_search, measure, validate


def conditions(df, cfg):
    hub = top(df, cfg["mask"])
    rnd = np.random.default_rng(cfg["seed"]).choice(
        np.flatnonzero(df > 0), cfg["mask"], replace=False
    )
    masks = {}
    for name, ids in [("hub", hub), ("random", rnd)]:
        m = np.zeros(len(df), bool)
        m[ids] = True
        masks[name] = m
    out = dict(baseline=(np.zeros(len(df), bool), False))
    for name, m in masks.items():
        out[name + "_drop"] = (m, False)
        out[name + "_replace"] = (m, True)
    return out


def paired_interval(diff, cfg):
    rng = np.random.default_rng(cfg["seed"])
    samples = []
    for begin in range(0, cfg["bootstrap"], 100):
        size = min(100, cfg["bootstrap"] - begin)
        samples.extend(diff[rng.integers(len(diff), size=(size, len(diff)))].mean(axis=1))
    return np.percentile(samples, [2.5, 97.5]).tolist()


def deltas(row, base, vals, unmasked, cfg):
    for j, key in enumerate(["mrr10", "ndcg10"]):
        row[key + "_delta"] = row[key] - base[key]
        row[key + "_delta_ci95"] = paired_interval(vals[j + 1] - unmasked[j + 1], cfg)
    for key in ["median_us", "index_bytes", "mean_postings"]:
        row[key + "_pct_change"] = 100 * (row[key] / base[key] - 1)
    latency_delta = vals[0] - unmasked[0]
    row["mean_us_delta_ci95"] = paired_interval(latency_delta, cfg)


def get_codes(src, metadata, model, side, cfg):
    arrays = []
    for suffix in ["ids", "values"]:
        name = f"{model}_{side}_{suffix}.npy"
        path = src / name
        # Hash the exact file used, then retain arrays for repeated passes.
        verify(path, metadata["files"][name])
        arrays.append(np.load(path))
    validate(arrays, cfg["width"], max(cfg["ks"]) + (0 if side == "mteb" else cfg["mask"]))
    return tuple(arrays)


def compare_reference(name, k, base, row):
    """Report differences, including any sensitivity to zero-score and floating-point ties."""
    folder = {
        "csrv2_released": "msmarco_1m_scoring",
        "csrv2_linear": "msmarco_1m_linear_scoring",
        "linear_splade": "msmarco_1m_splade_linear_search",
    }[name]
    path = base / folder / "summary.json"
    ref = read(path)
    (c,) = [r for r in ref["cases"] if r["case"]["method"] == "native_spmm" and r["case"]["k"] == k]
    metrics = c["quality"]["metrics"]
    return dict(
        job_id=ref["provenance"]["slurm_job_id"],
        source_sha256=sha(path),
        mrr10_delta=row["mrr10"] - 100 * metrics["mrr_at_10"],
        ndcg10_delta=row["ndcg10"] - 100 * metrics["ndcg_at_10"],
    )


def run_timing(lib, docs, qs, rels, cfg, case, out, df):
    name, k = case["model"], case["k"]
    order = np.random.default_rng(cfg["seed"]).permutation(len(rels))
    variants = conditions(df, cfg)
    timing = {}
    sampled = {}
    for label in np.random.default_rng(cfg["seed"] + k).permutation(list(variants)).tolist():
        mask, replace = variants[label]
        print("Index", name, k, label, flush=True)
        row, raw = measure(
            lib, docs, qs, rels, k, mask, replace, name != "linear_splade", cfg, order
        )
        path = out / f"{name}_k{k}_{label}.npz"
        np.savez(path, **raw, mask=mask)
        row["raw_sha256"] = sha(path)
        timing[label] = row
        sampled[label] = (np.median(raw["latency_us"], axis=0), *raw["scores"].T)
        del raw
    for label, row in timing.items():
        deltas(row, timing["baseline"], sampled[label], sampled["baseline"], cfg)
    check(
        abs(timing["baseline"]["mean_postings"] - case["target_visits"]) < 1e-7,
        "posting count consistency",
    )
    return timing


def main():
    cfg, args = arguments()
    out, src = args.root, args.source
    meta = read(src / "projection.json")
    check(meta["provenance"]["config"] == cfg and len(meta["files"]) == 18, "projection config")
    check(sha(args.config) == meta["provenance"]["config_sha256"], "projection config changed")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    available = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {available[0]})
    lib, compiler = compile_search(out)
    info = dict(
        provenance=provenance(cfg),
        compiler=compiler,
        cpu=available[0],
        affinity_before=available,
        projection_sha256=sha(src / "projection.json"),
        cases=[],
        reference=[],
        status="running",
    )
    index, _ = indices(cfg)
    order = meta["task_order"]
    docs = source_texts(cfg, index, order)
    rels, dup = read_target(cfg, docs)
    info.update(
        queries=len(rels),
        passages=len(dup),
        qrels=sum(map(len, rels)),
        mteb_documents=len(docs),
        target_duplicates=int(dup.sum()),
    )
    del docs
    write(out / "progress.json", info)
    groups = []
    for model in cfg["models"]:
        print("Loading", model, time.monotonic() - start, flush=True)
        source, target, queries = (
            get_codes(src, meta, model, side, cfg) for side in ["mteb", "document", "query"]
        )
        check([len(p[0]) for p in (source, target, queries)] == [240884, 1000000, 6980], "sizes")
        old = read(Path("results/E12") / f"dead_hub_{model}.json")["per_k"]
        for k in cfg["ks"]:
            result, panel = distribution(source, target, queries, rels, dup, k, cfg)
            result["model"] = model
            result["phase1_dead_delta"] = result["mteb_dead"] - old[str(k)]["doc_dead_ratio"]
            prev = [item["neuron"] for item in old[str(k)]["top50_hub_neurons"]]
            result["phase1_top50_matches"] = len(np.intersect1d(prev, top(panel["source_df"], 50)))
            check(
                abs(result["phase1_dead_delta"]) < 0.002 and result["phase1_top50_matches"] >= 45,
                "MTEB drift",
            )
            file = out / f"{model}_k{k}_profiles.npz"
            np.savez(file, **panel)
            result["profiles_sha256"] = sha(file)
            result["timing"] = run_timing(
                lib, target, queries, rels, cfg, result, out, panel["target_df"]
            )
            ref = compare_reference(
                model, k, Path(cfg["artifact_dir"]).parents[1], result["timing"]["baseline"]
            )
            info["reference"].append(dict(model=model, k=k, **ref))
            info["cases"].append(result)
            groups.append(panel)
            write(out / "progress.json", info)
            print("Finished", model, k, round(time.monotonic() - start, 2), ref, flush=True)
        del target, queries, source
        gc.collect()
    print("Aligning cross-domain profiles", flush=True)
    docs = source_texts(cfg, index, order)
    semantics = semantic(cfg, groups, docs, index, order)
    for item, scores in zip(info["cases"], semantics, strict=True):
        item.update(scores)
    info.update(status="complete", seconds=time.monotonic() - start)
    write(out / "summary.json", info)
    print("Completed", info["seconds"], flush=True)


if __name__ == "__main__":
    main()
