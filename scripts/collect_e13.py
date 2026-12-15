"""Verify E13 run identity, completeness and equal-weight family metrics."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

from csrv2_repro.common import load_config, write_json
from csrv2_repro.e13_data import CONFIG, METHODS, digest, read


def verify(training, evaluation, record, job, tasks, cfg, steps):
    for data in (training, evaluation):
        for key in ("git_commit", "upstream_commit", "manifest_sha256", "family"):
            if data[key] != record[key]:
                raise ValueError(f"{key} mismatch")
        if (
            data["config"] != cfg
            or data["method"] != job["target"]
            or data["slurm_job_id"] != job["id"]
            or data["steps"] != steps
        ):
            raise ValueError("configuration or training budget mismatch")
    if len(training["history"]) != cfg["epochs"] or training["history"][-1]["steps"] != steps:
        raise ValueError("missing final epoch")
    if evaluation["checkpoint_sha256"] != training["checkpoint_sha256"]:
        raise ValueError("checkpoint mismatch")
    if (
        set(evaluation["tasks"]) != set(tasks)
        or evaluation["metric"] != cfg["metrics"][record["family"]]
    ):
        raise ValueError("wrong task or metric")
    for k in cfg["budgets"]:
        values = [r["scores"][str(k)] for r in evaluation["tasks"].values()]
        if not all(math.isfinite(x) and -100 <= x <= 100.0001 for x in values):
            raise ValueError("invalid score")
        if abs(math.fsum(values) / len(values) - evaluation["means"][str(k)]) > 1e-10:
            raise ValueError("wrong mean")


def collect(base, root, out):
    cfg = load_config(CONFIG)
    preflight = json.loads((base / "preflight.json").read_bytes())["families"]
    rows = []
    for family, tasks in cfg["tasks"].items():
        record = json.loads((base / family / "train.json").read_bytes())
        h = record["manifest_sha256"]
        if h != preflight[family]["manifest_sha256"] or record["config_sha256"] != digest(CONFIG):
            raise ValueError("data or config mismatch")
        if [j["target"] for j in record["jobs"]] != list(METHODS):
            raise ValueError("incomplete submissions")
        manifest = read(root / "data" / family / "manifest.json", h)
        for job in record["jobs"]:
            method = job["target"]
            directory = root / "runs" / h / record["git_commit"] / method
            training = json.loads((directory / "training.json").read_bytes())
            evaluation = json.loads((directory / "evaluation.json").read_bytes())
            expected = preflight[family]["methods"][method]["steps"]
            verify(training, evaluation, record, job, tasks, cfg, expected)
            if digest(directory / "final.pth") != training["checkpoint_sha256"]:
                raise ValueError("bad saved model")
            for name, m in manifest["tasks"].items():
                cache = root / "cache" / h / name
                for split in ("train", "test"):
                    if not m[split]:
                        continue
                    receipt = json.loads((cache / f"{split}.json").read_bytes())
                    used = (
                        training["train_sha256"][name]
                        if split == "train"
                        else evaluation["tasks"][name]["test_vectors_sha256"]
                    )
                    if (
                        receipt["vectors_sha256"] != used
                        or receipt["slurm_job_id"] not in record["afterok"]
                    ):
                        raise ValueError("unexpected embedding source")
            write_json(out / family / (method + ".json"), evaluation)
            for k in cfg["budgets"]:
                rows.append(
                    dict(
                        family=family,
                        protocol=evaluation["protocol"],
                        metric=evaluation["metric"],
                        method=method,
                        k=k,
                        mean_x100=evaluation["means"][str(k)],
                        tasks=len(tasks),
                        git_commit=record["git_commit"],
                        upstream_commit=record["upstream_commit"],
                        config=record["config"],
                        slurm_job_id=job["id"],
                        manifest_sha256=h,
                        checkpoint_sha256=training["checkpoint_sha256"],
                    )
                )
    with (out / "table1_nonretrieval.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} family means and {sum(r['tasks'] for r in rows)} task scores")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/E13"))
    args = p.parse_args()
    collect(Path("results/E13"), Path(os.environ["E13"]), args.out)
