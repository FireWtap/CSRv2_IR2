"""Verify recovery, initialization, training and all six retrieval evaluations."""

import json
import math
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytrec_eval
import torch

from csrv2_repro.common import load_config, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.linear_mrl_run import evaluation_checkpoint, trial_config
from csrv2_repro.splits import digest


def read(path):
    return json.loads(Path(path).read_text())


def rescore(folder, summary, index, name, hashes):
    assert summary["status"] == "completed" and summary["index_sha256"] == index["sha256"]
    assert summary["manifest_sha256"] == index["manifest_sha256"]
    assert set(summary["per_task"]) == set(index["tasks"])
    for task_name, task in index["tasks"].items():
        assert not set(task["heldout_ids"]) & set(task["training_overlap_ids"])
        corpus = set(task["corpus_ids"])
        for k in summary["evaluation_dimensions"]:
            path = folder / "predictions" / f"{task_name}-k{k}.json"
            ranking = read(path)
            assert set(ranking) == set(task["query_ids"])
            assert all(
                set(ds) <= corpus and all(math.isfinite(v) for v in ds.values())
                for ds in ranking.values()
            )
            if task["ignore_identical_ids"]:
                assert all(q not in ds for q, ds in ranking.items())
            values = pytrec_eval.RelevanceEvaluator(task["qrels"], {"ndcg_cut.10"}).evaluate(
                ranking
            )
            stored = read(folder / "per_query" / f"{task_name}-k{k}.json")
            assert set(values) == set(stored) == set(task["query_ids"])
            assert all(
                math.isclose(v["ndcg_cut_10"], stored[q], abs_tol=1e-12) for q, v in values.items()
            )
            for protocol, ids in [
                ("full_test", task["query_ids"]),
                ("heldout", task["heldout_ids"]),
            ]:
                metric = 100 * sum(values[q]["ndcg_cut_10"] for q in ids) / len(ids)
                actual = summary["per_task"][task_name]["per_k"][str(k)][protocol]
                assert actual["queries"] == len(ids) and math.isclose(
                    metric, actual["ndcg_at_10_x100"], abs_tol=1e-10
                )
            hashes.append(dict(evaluation=name, task=task_name, k=k, sha256=file_sha256(path)))
    for k in summary["evaluation_dimensions"]:
        for protocol in ["full_test", "heldout"]:
            mean = np.mean(
                [
                    t["per_k"][str(k)][protocol]["ndcg_at_10_x100"]
                    for t in summary["per_task"].values()
                ]
            )
            assert math.isclose(mean, summary["per_k"][str(k)][protocol], abs_tol=1e-12)


def main():
    torch.set_num_threads(4)
    out = Path("results/E10/targeted")
    submission = read(out / "submission.json")
    preflight = read(out / "preflight.json")
    jobs = {j["name"]: j for j in submission["jobs"]}
    cfg_base = load_config("configs/E10_linear_mrl.toml")
    index = read(cfg_base["evaluation_index"])
    assert (
        index["sha256"]
        == preflight["evaluation_index_sha256"]
        == digest({k: v for k, v in index.items() if k != "sha256"})
    )
    recovery_path = Path(jobs["fiqa-recovery"]["root"]) / "overrides.json"
    recovery = read(recovery_path)
    assert recovery["sha256"] == digest({k: v for k, v in recovery.items() if k != "sha256"})
    assert recovery["provenance"]["slurm_job_id"] == jobs["fiqa-recovery"]["job_id"]
    assert recovery["manifest_sha256"] == index["manifest_sha256"]
    assert recovery["dataset_sha256"] == index["training_dataset_sha256"]
    assert (
        recovery["canary"]["min_cosine"] >= 0.99999
        and recovery["canary"]["relative_l2_error"] <= 0.001
    )
    shard = recovery["tasks"]["FiQA2018"]["shard"]
    array = np.load(shard["path"])
    assert file_sha256(Path(shard["path"])) == shard["sha256"]
    assert array.shape == (500, 2560) and array.dtype == np.float32 and np.isfinite(array).all()
    assert (np.linalg.norm(array, axis=1) > 0).all()
    prepared = read(load_config(jobs["fiqa-recovery"]["config"])["prepared_path"])
    assert (
        recovery["prepared_sha256"]
        == prepared["sha256"]
        == digest({k: v for k, v in prepared.items() if k != "sha256"})
    )
    for key in ["shape", "dtype", "ids_sha256", "texts_sha256"]:
        assert shard[key] == prepared["original_shard"][key]
    write_json(out / "recovery_verified.json", recovery)
    hashes = []
    evaluations = {}
    training = {}
    initial_checks = {}
    baseline_root = Path(jobs["baseline"]["root"])
    ref_validation = read(baseline_root / "two_task_validation.json")
    assert ref_validation["override_sha256"] == file_sha256(recovery_path)
    write_json(out / "reference_validation.json", ref_validation)
    original = read("results/E10/submission.json")
    for name in ["baseline", "orthogonal", "candidates512"]:
        job = jobs[name]
        root = Path(job["root"])
        cfg = load_config(job["config"])
        assert file_sha256(Path(job["config"])) == job["config_sha256"]
        target = out / name
        target.mkdir(exist_ok=True)
        if name != "baseline":
            s = read(root / "trial-0/summary.json")
            assert s["status"] == "completed" and s["config"] == trial_config(cfg, 0)
            assert s["completed_epochs"] == 128 and s["global_step"] == 14208
            assert s["identity"] == {k: preflight[k] for k in ["dataset_sha256", "manifest_sha256"]}
            assert s["provenance"]["slurm_job_id"] == job["job_id"]
            assert s["provenance"]["reviewed_source_commit"] == submission["reviewed_commit"]
            assert s["provenance"]["validation_overrides_sha256"] == file_sha256(recovery_path)
            for path, sha in s["provenance"]["source_sha256"].items():
                assert file_sha256(Path(path)) == sha, path
            assert s["validation_queries"] == {"NFCorpus": 324, "FiQA2018": 500}
            assert [h["epoch"] for h in s["history"]] == list(range(1, 129))
            for h in s["history"]:
                assert h["queries"] == 13751 and h["steps"] == 111 and math.isfinite(h["loss"])
                assert all(math.isfinite(v) for v in h["loss_per_k"].values())
                assert math.isclose(
                    np.mean(list(h["loss_per_k"].values())), h["loss"], abs_tol=2e-6
                )
                if name == "candidates512":
                    assert h["mean_document_candidates"] == 512
            vals = [read(p) for p in sorted((root / "trial-0/validation").glob("epoch-*.json"))]
            assert [v["epoch"] for v in vals] == list(range(0, 129, 8))
            for v in vals:
                mean = np.mean([x for task in v["per_task"].values() for x in task.values()])
                assert math.isclose(mean, v["selection_score"], abs_tol=1e-12)
            best = max(vals, key=lambda v: v["selection_score"])
            assert (
                best["epoch"] == s["best_epoch"]
                and best["selection_score"] == s["best_validation_score"]
            )
            initial = torch.load(
                root / "trial-0/initial.pth", map_location="cpu", weights_only=True
            )
            assert (
                initial["epoch"] == 0
                and initial["global_step"] == 0
                and initial["config"] == s["config"]
            )
            w = initial["state_dict"]["projection.weight"]
            eye = torch.eye(2560)
            err = float((w @ w.T - eye).abs().max())
            assert err < 1e-5
            if name == "candidates512":
                assert torch.equal(w, eye)
            else:
                assert not torch.equal(w, eye)
            for task in ["NFCorpus", "FiQA2018"]:
                assert (
                    abs(
                        vals[0]["per_task"][task]["2560"]
                        - ref_validation["scores"]["identity"]["per_task"][task]["2560"]
                    )
                    < 0.05
                )
            initial_checks[name] = dict(
                checkpoint_sha256=file_sha256(root / "trial-0/initial.pth"),
                orthogonality_max_error=err,
            )
            write_json(target / "training_summary.json", s)
            write_json(target / "validation_history.json", vals)
            training[name] = dict(
                best_epoch=s["best_epoch"],
                best_validation_score=s["best_validation_score"],
                first_loss=s["history"][0]["loss"],
                last_loss=s["history"][-1]["loss"],
                first_prefix_losses=s["history"][0]["loss_per_k"],
                last_prefix_losses=s["history"][-1]["loss_per_k"],
            )
        paths = (
            ["identity", "joint_final"]
            if name == "baseline"
            else ["evaluation_final", "evaluation_best"]
        )
        for part in paths:
            folder = root / part
            s = read(folder / "summary.json")
            assert s["provenance"]["slurm_job_id"] == job["job_id"]
            assert s["evaluation_dimensions"] == [2, 4, 16, 64, 2560]
            if part == "identity":
                checkpoint = root / "identity.pth"
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                assert torch.equal(saved["state_dict"]["projection.weight"], torch.eye(2560))
                assert s["selected_epoch"] == 0 and s["optimizer_updates"] == 0
            else:
                choice = "best" if part == "evaluation_best" else "last"
                config = cfg_base if part == "joint_final" else cfg
                source = Path(original["root"]) if part == "joint_final" else root
                record, checkpoint, saved = evaluation_checkpoint(config, source, choice)
                assert record == read(folder / "selection.json")
                assert (
                    s["selected_epoch"] == saved["epoch"]
                    and s["training_provenance"] == saved["provenance"]
                )
                assert saved["identity"]["dataset_sha256"] == index["training_dataset_sha256"]
                if choice == "last":
                    assert saved["global_step"] == 14208 and saved["epoch"] == 128
                    for state in saved["optimizer"]["state"].values():
                        assert float(state["step"]) == 14208
                        assert (
                            torch.isfinite(state["exp_avg"]).all()
                            and torch.isfinite(state["exp_avg_sq"]).all()
                        )
            assert s["checkpoint_sha256"] == file_sha256(checkpoint)
            assert all(torch.isfinite(w).all() for w in saved["state_dict"].values())
            label = f"{name}/{part}"
            rescore(folder, s, index, label, hashes)
            dest = target / part
            dest.mkdir(exist_ok=True)
            for filename in ["summary.json", "selection.json"]:
                if (folder / filename).exists():
                    shutil.copy2(folder / filename, dest / filename)
            evaluations[label] = s
            print("Verified", label, flush=True)
    primary = {
        name: evaluations[label]["per_k"]
        for name, label in dict(
            identity="baseline/identity",
            joint="baseline/joint_final",
            orthogonal="orthogonal/evaluation_final",
            candidates512="candidates512/evaluation_final",
        ).items()
    }
    rows = [
        dict(k=k, **{name: values[str(k)] for name, values in primary.items()})
        for k in [2, 4, 16, 64, 2560]
    ]
    secondary = {
        name: dict(
            epoch=evaluations[name + "/evaluation_best"]["selected_epoch"],
            scores=evaluations[name + "/evaluation_best"]["per_k"],
        )
        for name in ["orthogonal", "candidates512"]
    }
    accounting = subprocess.check_output(
        [
            "sacct",
            "-j",
            ",".join(j["job_id"] for j in submission["jobs"]),
            "--format=JobID,State,ExitCode,Elapsed,End",
            "-n",
            "-P",
        ],
        text=True,
    )
    records = [
        dict(zip(["job_id", "state", "exit_code", "elapsed", "end"], line.split("|")))
        for line in accounting.splitlines()
        if line
    ]
    for job in submission["jobs"]:
        r = next(r for r in records if r["job_id"] == job["job_id"])
        assert r["state"] == "COMPLETED" and r["exit_code"] == "0:0"
    write_json(out / "accounting.json", dict(timezone="Europe/Amsterdam", records=records))
    write_json(
        out / "comparison.json",
        dict(
            decision="targeted-controls",
            metric="graded nDCG@10 x100; eight-task macro",
            source_submission="results/E10/targeted/submission.json",
            primary="All trained models final128; identity untrained",
            rows=rows,
            secondary_validation_best=secondary,
            training=training,
            limitation="One seed; new validation-best choices use NFCorpus plus FiQA, original best used NFCorpus only.",
        ),
    )
    write_json(
        out / "verification.json",
        dict(
            verified_at_utc=datetime.now(timezone.utc).isoformat(),
            source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            recovery_verified=True,
            canary=recovery["canary"],
            initial_checkpoints=initial_checks,
            evaluation_checkpoint_identities_verified=6,
            rankings_rescored=len(hashes),
            task_protocol_scores_verified=2 * len(hashes),
            macros_verified=60,
            rankings=hashes,
        ),
    )
    print(json.dumps(dict(primary=rows, training=training, verified=True), indent=2))


if __name__ == "__main__":
    main()
