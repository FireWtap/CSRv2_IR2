"""Independently rescore all expanded-grid rankings and compare original-budget anchors."""

import argparse
import csv
import math
from pathlib import Path

import pytrec_eval

from csrv2_repro.common import load_config, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.selected_model_handoff import checked_index, read


def collect(cfg, root):
    index = checked_index(cfg)
    submission = read("results/model_handoff/expanded_k_submission.json")
    all_rows = []
    for spec in cfg["models"]:
        folder = root / spec["name"]
        summary = read(folder / "summary.json")
        assert summary["status"] == "completed"
        assert summary["checkpoint_sha256"] == spec["checkpoint_sha256"]
        assert summary["index_sha256"] == index["sha256"]
        assert summary["ks"] == cfg["ks"]
        assert summary["provenance"]["slurm_job_id"] == submission["job_id"]
        assert summary["reviewed_source_commit"] == submission["reviewed_commit"]
        reference = read(spec["reference_summary"])
        out = Path("results") / spec["exp_id"] / "expanded_k"
        records, anchors, recomputed = [], [], {}
        for name, task in index["tasks"].items():
            recomputed[name] = {}
            for k in cfg["ks"]:
                path = folder / "predictions" / f"{name}-k{k}.json"
                ranking = read(path)
                assert set(ranking) == set(task["qrels"])
                if task["ignore_identical_ids"]:
                    assert all(q not in docs for q, docs in ranking.items())
                values = pytrec_eval.RelevanceEvaluator(task["qrels"], {"ndcg_cut.10"}).evaluate(
                    ranking
                )
                per_query = read(folder / "per_query" / f"{name}-k{k}.json")
                assert set(values) == set(per_query) == set(task["qrels"])
                assert all(
                    math.isclose(v["ndcg_cut_10"], per_query[q], abs_tol=1e-12)
                    for q, v in values.items()
                )
                recomputed[name][str(k)] = {}
                for protocol, ids in [
                    ("full_test", task["query_ids"]),
                    ("heldout", task["heldout_ids"]),
                ]:
                    value = 100 * sum(values[q]["ndcg_cut_10"] for q in ids) / len(ids)
                    actual = summary["per_task"][name]["per_k"][str(k)][protocol]["ndcg_at_10_x100"]
                    assert math.isclose(value, actual, rel_tol=0, abs_tol=1e-10)
                    recomputed[name][str(k)][protocol] = value
                    if str(k) in reference["per_task"][name]["per_k"]:
                        old = reference["per_task"][name]["per_k"][str(k)][protocol][
                            "ndcg_at_10_x100"
                        ]
                        assert math.isclose(value, old, rel_tol=0, abs_tol=1e-6), (
                            spec["name"],
                            name,
                            k,
                            protocol,
                            value,
                            old,
                        )
                        anchors.append(abs(value - old))
                records.append(dict(task=name, k=k, sha256=file_sha256(path)))
        for k in cfg["ks"]:
            for protocol in ["full_test", "heldout"]:
                value = sum(t[str(k)][protocol] for t in recomputed.values()) / len(recomputed)
                assert math.isclose(value, summary["per_k"][str(k)][protocol], abs_tol=1e-10)
                all_rows.append(
                    dict(model=spec["name"], k=k, protocol=protocol, ndcg_at_10_x100=value)
                )
        write_json(out / "summary.json", summary)
        write_json(
            out / "verification.json",
            dict(
                status="passed",
                rankings_rescored=len(records),
                task_protocol_scores_verified=len(records) * 2,
                macros_verified=len(cfg["ks"]) * 2,
                anchor_task_protocol_scores=len(anchors),
                anchor_max_absolute_error=max(anchors),
                checkpoint_sha256=spec["checkpoint_sha256"],
                rankings=records,
                evaluation_source_sha256=file_sha256(folder / "summary.json"),
            ),
        )
    destination = Path("results/model_handoff")
    write_json(
        destination / "expanded_k_summary.json",
        dict(
            status="verified",
            decision=cfg["decision"],
            ks=cfg["ks"],
            models=[s["name"] for s in cfg["models"]],
            rows=all_rows,
            submission=submission,
            rankings_rescored=3 * 8 * len(cfg["ks"]),
        ),
    )
    with (destination / "expanded_k_metrics.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print("All expanded-grid scores and original-budget anchors verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    collect(load_config(args.config), args.root)
