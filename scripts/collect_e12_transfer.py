"""Verify E12 transfer rankings, masked indexes and paired timing records from scratch."""

import argparse
import csv
import json
from csrv2_repro.common import load_config
from pathlib import Path

import numpy as np
import pytrec_eval
from scipy.stats import spearmanr
from csrv2_repro.e12_project import check, read, sha, verify, write, provenance
from csrv2_repro.e12_run import conditions


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def labels(cfg):
    """Use the team manifest and passage file directly. Ignore projected model scores."""
    root = Path(cfg["inputs_dir"])
    metadata = read(verify(root / "metadata.json", cfg["inputs_metadata_sha256"]))
    qids = []
    with (root / "manifest.jsonl").open() as f:
        for i in range(6980):
            qids.append(json.loads(next(f))["id"])
    pids = (
        verify(root / "passage_ids.txt", metadata["outputs"]["passage_ids.txt"])
        .read_text()
        .splitlines()
    )
    qrels = {q: {} for q in qids}
    for line in (
        verify(root / "qrels.tsv", metadata["outputs"]["qrels.tsv"]).read_text().splitlines()
    ):
        q, _, d, grade = line.split()
        qrels[q][d] = int(grade)
    check(
        len(qids) == len(qrels) == 6980
        and len(pids) == 1000000
        and sum(map(len, qrels.values())) == 7437,
        "data size",
    )
    return qids, pids, pytrec_eval.RelevanceEvaluator(qrels, {"recip_rank", "ndcg_cut.10"})


def rescore(ids, qids, pids, evaluator):
    # Unique rank scores retain the experiment's explicit tie rule in pytrec_eval.
    run = {
        q: {pids[d]: float(10 - rank) for rank, d in enumerate(found)}
        for q, found in zip(qids, ids.tolist(), strict=True)
    }
    scores = evaluator.evaluate(run)
    return 100 * np.array([[scores[q]["recip_rank"], scores[q]["ndcg_cut_10"]] for q in qids])


def verify_case(file, entry, mask, labels_, cfg):
    verify(file, entry["raw_sha256"])
    with np.load(file) as data:
        ids = data["ids"]
        v = data["values"]
        check(
            ids.shape == v.shape == (6980, 10) and ids.min() >= 0 and ids.max() < 1000000,
            "row bounds",
        )
        check((np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), "duplicate hit")
        check(
            np.isfinite(v).all() and (v >= 0).all() and (np.diff(v, axis=1) <= 0).all(),
            "score order",
        )
        check(((np.diff(v, axis=1) != 0) | (np.diff(ids, axis=1) > 0)).all(), "tie order")
        recomputed = rescore(ids, *labels_)
        np.testing.assert_allclose(data["scores"], recomputed, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            [entry["mrr10"], entry["ndcg10"]], recomputed.mean(axis=0), atol=1e-9, rtol=0
        )
        check(np.array_equal(mask, data["mask"]), "wrong mask")
        check(entry["index_bytes"] == 8 * (cfg["width"] + 1 + entry["posting_count"]), "index size")
        check(entry["mean_postings"] == data["visits"].mean(), "posting counts")
        us = data["latency_us"]
        check(us.shape == (cfg["repeats"], cfg["latency_queries"]) and (us > 0).all(), "timings")
        expected = np.random.default_rng(cfg["seed"]).permutation(6980)[: cfg["latency_queries"]]
        check(np.array_equal(expected, data["selected"]), "timing queries")
        latency = np.median(us, axis=0)
        np.testing.assert_allclose(
            [entry["mean_us"], entry["median_us"], entry["p95_us"]],
            [latency.mean(), np.median(latency), np.percentile(latency, 95)],
        )
        return float(np.abs(data["scores"] - recomputed).max())


def collect(src, out, dest, cfg):
    source = read(src / "projection.json")
    summary = read(out / "summary.json")
    check(
        sha(src / "projection.json") == summary["projection_sha256"]
        and summary["status"] == "complete",
        "projection",
    )
    for record in [source, summary]:
        check(
            record["provenance"]["config"] == cfg
            and record["provenance"]["slurm_job_id"]
            and record["provenance"]["git_commit"],
            "provenance",
        )
    manifest = read(
        verify(Path(cfg["inputs_dir"]) / "metadata.json", cfg["inputs_metadata_sha256"])
    )
    check(manifest["outputs"]["manifest.jsonl"] == source["manifest"], "manifest identity")
    check(len(summary["cases"]) == len(summary["reference"]) == 9, "case count")
    dataset = labels(cfg)
    expected = {(m, k) for m in cfg["models"] for k in cfg["ks"]}
    maxerr = 0
    transfers = []
    efficiency = []
    for case in summary["cases"]:
        model = case["model"]
        k = case["k"]
        expected.remove((model, k))
        profile = verify(out / f"{model}_k{k}_profiles.npz", case["profiles_sha256"])
        with np.load(profile) as arrays:
            srcdf, df = arrays["source_df"], arrays["target_df"]
            np.testing.assert_allclose(spearmanr(srcdf, df).statistic, case["df_spearman"])
            check(srcdf.shape == df.shape == (cfg["width"],), "feature counts")
            overlap = np.intersect1d(
                np.argsort(-srcdf, kind="stable")[:100], np.argsort(-df, kind="stable")[:100]
            )
            check(len(overlap) == case["top100_overlap"], "hub persistence")
            check(len(set(arrays["features"])) == case["profile_sample"], "feature coverage")
            for key, limit in [("source_ids", 240884), ("target_ids", 1000000)]:
                x = arrays[key]
                check(
                    x.shape == (case["profile_sample"], cfg["profile_size"])
                    and x.min() >= 0
                    and x.max() < limit,
                    "profile rows",
                )
        transfers.append(
            dict(
                model=model,
                k=k,
                **{
                    key: case[key]
                    for key in [
                        "df_spearman",
                        "top100_overlap",
                        "mteb_dead",
                        "target_dead",
                        "mteb_max_df",
                        "target_max_df",
                        "mteb_top100_share",
                        "target_top100_share",
                        "profile_eligible",
                        "profile_sample",
                        "positive_pair_overlap",
                        "random_pair_overlap",
                        "overlap_lift",
                    ]
                },
                **{
                    metric + "_" + key: case[metric + "_cosine"][key]
                    for metric in ["qwen_centroid", "tfidf"]
                    for key in ["same_feature", "shuffled", "lift", "fraction_positive"]
                },
            )
        )
        masks = conditions(df, cfg)
        check(masks.keys() == case["timing"].keys(), "variants")
        base = case["timing"]["baseline"]
        check(df.sum() == base["posting_count"], "baseline postings")
        for label, (mask, replace) in masks.items():
            r = case["timing"][label]
            file = out / f"{model}_k{k}_{label}.npz"
            maxerr = max(maxerr, verify_case(file, r, mask, dataset, cfg))
            if not replace:
                check(r["posting_count"] == df[~mask].sum(), "drop postings")
            else:
                check(df[~mask].sum() <= r["posting_count"] <= df.sum(), "replacement postings")
            for metric in ["mrr10", "ndcg10"]:
                np.testing.assert_allclose(
                    r[metric] - base[metric], r[metric + "_delta"], atol=1e-10
                )
            efficiency.append(
                dict(
                    model=model,
                    k=k,
                    condition=label,
                    **{
                        key: r[key]
                        for key in [
                            "index_bytes",
                            "index_bytes_pct_change",
                            "build_seconds",
                            "mean_postings",
                            "mean_postings_pct_change",
                            "mean_us",
                            "median_us",
                            "median_us_pct_change",
                            "p95_us",
                            "mrr10",
                            "mrr10_delta",
                            "ndcg10",
                            "ndcg10_delta",
                            "zero_docs",
                            "zero_top_score",
                            "fewer_than_10_positive",
                        ]
                    },
                    **{
                        key + "_" + end: r[key + "_delta_ci95"][j]
                        for key in ["mrr10", "ndcg10", "mean_us"]
                        for j, end in enumerate(["low", "high"])
                    },
                )
            )
        print("Verified", model, k, flush=True)
    check(not expected and len(efficiency) == 45, "grid incomplete")
    check(all(np.isfinite(row["tfidf_lift"]) for row in transfers), "text metrics")
    results = dict(
        status="verified",
        provenance=provenance(cfg),
        source_sha256=sha(out / "summary.json"),
        projection_job=source["provenance"]["slurm_job_id"],
        transfer_job=summary["provenance"]["slurm_job_id"],
        rankings_rescored=len(efficiency) * 6980,
        latency_measurements=len(efficiency) * cfg["repeats"] * cfg["latency_queries"],
        independent_direct_scan_queries_at_runtime=len(efficiency) * 2,
        max_per_query_error=maxerr,
        max_prior_mrr_difference=max(abs(r["mrr10_delta"]) for r in summary["reference"]),
        max_prior_ndcg_difference=max(abs(r["ndcg10_delta"]) for r in summary["reference"]),
    )
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "projection.json", source)
    write(dest / "summary.json", summary)
    table(dest / "transfer.csv", transfers)
    table(dest / "retrieval.csv", efficiency)
    write(dest / "verification.json", results)
    print(
        "Verified",
        results["rankings_rescored"],
        "rankings",
        results["latency_measurements"],
        "timings",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    a = parser.parse_args()
    collect(a.projection, a.experiment, a.dest, load_config(a.config))
