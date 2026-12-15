"""Verify E11 provenance, validation selection and saved rankings; collect small results."""

import hashlib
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
from csrv2_repro.splade_adapter import SpladeAdapter, prune
from csrv2_repro.splade_adapter_run import budgets, read, select, trial_config
from csrv2_repro.splits import digest


def main():
    torch.set_num_threads(4)
    out = Path("results/E11")
    submission, preflight = read(out / "submission.json"), read(out / "preflight.json")
    cfg = load_config(submission["config"])
    assert file_sha256(Path(submission["config"])) == submission["config_sha256"]
    root = Path(submission["root"])
    identity = {k: preflight[k] for k in ["dataset_sha256", "manifest_sha256"]}
    trials = []
    initial_state = None
    for i in range(len(cfg["lambdas"])):
        folder = root / f"trial-{i}"
        s = read(folder / "summary.json")
        assert (
            s["status"] == "completed"
            and s["completed_epochs"] == 128
            and s["global_step"] == 14208
        )
        assert s["config"] == trial_config(cfg, i) and s["identity"] == identity
        assert s["provenance"]["slurm_job_id"] == submission["jobs"][i]["job_id"]
        assert s["provenance"]["reviewed_source_commit"] == submission["reviewed_commit"]
        assert s["provenance"]["upstream_commit"] == submission["upstream_commit"]
        assert (
            s["provenance"]["validation_overrides_sha256"]
            == preflight["validation_overrides_sha256"]
        )
        assert (
            s["train_queries"] == preflight["train_queries"]
            and s["validation_queries"] == preflight["validation_queries"]
        )
        for name, sha in s["provenance"]["source_sha256"].items():
            assert sha == file_sha256(Path(name)) == preflight["source_sha256"][name]
        assert [v["epoch"] for v in s["history"]] == list(range(1, 129))
        for h in s["history"]:
            assert h["steps"] == 111 and h["queries"] == 13751
            assert all(math.isfinite(v) for v in h.values())
            assert h["query_zero_fraction"] == h["document_zero_fraction"] == 0
            if h["epoch"] >= 44:
                expected = h["contrastive_loss"] + cfg["lambdas"][i] * (
                    h["query_flops"] + h["document_flops"]
                )
                assert math.isclose(h["loss"], expected, abs_tol=1e-6)
        validation = [read(p) for p in sorted((folder / "validation").glob("epoch-*.json"))]
        assert [v["epoch"] for v in validation] == list(range(0, 129, 8))
        for v in validation:
            assert set(v["per_task"]) == set(cfg["validation_tasks"])
            score = np.mean(
                [v["per_task"][t][str(k)] for t in cfg["validation_tasks"] for k in cfg["ks"]]
            )
            assert math.isclose(score, v["selection_score"], abs_tol=1e-12)
            assert v["global_step"] == v["epoch"] * 111
        best = max(validation, key=lambda v: v["selection_score"])
        assert (
            s["best_epoch"] == best["epoch"]
            and s["best_validation_score"] == best["selection_score"]
        )
        for choice, epoch in [("initial", 0), ("best", s["best_epoch"]), ("last", 128)]:
            path = folder / f"{choice}.pth"
            assert file_sha256(path) == s["checkpoint_sha256"][choice]
            saved = torch.load(path, weights_only=True, map_location="cpu")
            assert (
                saved["config"] == s["config"]
                and saved["identity"] == identity
                and saved["provenance"] == s["provenance"]
            )
            assert saved["epoch"] == epoch and saved["global_step"] == epoch * 111
            assert all(torch.isfinite(w).all() for w in saved["state_dict"].values())
            if choice == "best":
                assert saved["validation"] == best
            if choice == "initial":
                state = saved["state_dict"]
                assert (
                    hashlib.sha256(state["projection.weight"].numpy().tobytes()).hexdigest()
                    == preflight["initialization_sha256"]
                )
                if initial_state is not None:
                    assert all(torch.equal(state[k], initial_state[k]) for k in state)
                initial_state = state
            del saved
        (out / f"trial-{i}").mkdir(exist_ok=True)
        shutil.copy2(folder / "summary.json", out / f"trial-{i}/summary.json")
        write_json(out / f"trial-{i}/validation_history.json", validation)
        trials.append(
            dict(
                trial=i,
                job_id=submission["jobs"][i]["job_id"],
                lambda_q=cfg["lambdas"][i],
                lambda_d=cfg["lambdas"][i],
                best_epoch=s["best_epoch"],
                best_validation_score=s["best_validation_score"],
                first=s["history"][0],
                last=s["history"][-1],
            )
        )
    record = select(cfg, root)
    assert record == read(root / "evaluation/selection.json")
    assert record["winner"] == max(
        range(len(trials)), key=lambda i: trials[i]["best_validation_score"]
    )
    index = read(cfg["evaluation_index"])
    assert (
        index["sha256"]
        == preflight["evaluation_index_sha256"]
        == digest({k: v for k, v in index.items() if k != "sha256"})
    )
    hashes, summaries = [], {}
    for choice in ["best", "last"]:
        folder = root / f"evaluation/{choice}"
        s = read(folder / "summary.json")
        path = root / f"trial-{record['winner']}/{choice}.pth"
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert saved["identity"] == identity
        assert s["training_provenance"] == saved["provenance"]
        assert s["provenance"]["slurm_job_id"] == submission["jobs"][3]["job_id"]
        assert (
            s["status"] == "completed"
            and s["selected_trial"] == record["winner"]
            and s["epoch"] == saved["epoch"]
        )
        assert s["checkpoint_sha256"] == file_sha256(path)
        assert (
            s["index_sha256"] == index["sha256"]
            and s["manifest_sha256"] == identity["manifest_sha256"]
        )
        assert set(s["per_task"]) == set(index["tasks"])
        assert set(s["per_k"]) == {label for label, _ in budgets(cfg)}
        for name, task in index["tasks"].items():
            assert not set(task["heldout_ids"]) & set(task["training_overlap_ids"])
            corpus = set(task["corpus_ids"])
            for label, k in budgets(cfg):
                p = folder / "predictions" / f"{name}-k{label}.json"
                ranking = read(p)
                assert set(ranking) == set(task["query_ids"])
                assert all(
                    ds
                    and len(ds) <= 100
                    and set(ds) <= corpus
                    and all(math.isfinite(v) for v in ds.values())
                    for ds in ranking.values()
                )
                if task["ignore_identical_ids"]:
                    assert all(q not in ds for q, ds in ranking.items())
                values = pytrec_eval.RelevanceEvaluator(task["qrels"], {"ndcg_cut.10"}).evaluate(
                    ranking
                )
                pq = read(folder / "per_query" / f"{name}-k{label}.json")
                assert set(values) == set(pq) == set(task["query_ids"])
                assert all(
                    math.isclose(v["ndcg_cut_10"], pq[q], abs_tol=1e-12) for q, v in values.items()
                )
                for protocol, ids in [
                    ("full_test", task["query_ids"]),
                    ("heldout", task["heldout_ids"]),
                ]:
                    actual = s["per_task"][name]["per_k"][label][protocol]
                    assert actual["queries"] == len(ids)
                    assert math.isclose(
                        100 * sum(pq[q] for q in ids) / len(ids),
                        actual["ndcg_at_10_x100"],
                        abs_tol=1e-10,
                    )
                for side, ids in [("query", task["query_ids"]), ("document", task["corpus_ids"])]:
                    h = s["per_task"][name]["sparsity"][label][side]
                    assert h["rows"] == len(ids) and h["zero_vectors"] == 0
                    assert math.isclose(h["mean_nnz"], h["total_nnz"] / h["rows"], abs_tol=1e-12)
                    assert h["mean_nnz"] <= (k or cfg["output_dim"])
                hashes.append(dict(checkpoint=choice, task=name, k=label, sha256=file_sha256(p)))
        for label, _ in budgets(cfg):
            for protocol in ["full_test", "heldout"]:
                macro = np.mean(
                    [t["per_k"][label][protocol]["ndcg_at_10_x100"] for t in s["per_task"].values()]
                )
                assert math.isclose(macro, s["per_k"][label][protocol], abs_tol=1e-12)
        (out / f"evaluation/{choice}").mkdir(parents=True, exist_ok=True)
        shutil.copy2(folder / "summary.json", out / f"evaluation/{choice}/summary.json")
        summaries[choice] = s
        del saved
    # Independently compute sampled saved GPU scores from original vectors on CPU.
    model = SpladeAdapter(cfg["embedding_dim"], cfg["output_dim"])
    best = torch.load(
        root / f"trial-{record['winner']}/best.pth", weights_only=True, map_location="cpu"
    )
    last = torch.load(
        root / f"trial-{record['winner']}/last.pth", weights_only=True, map_location="cpu"
    )
    identical = all(
        torch.equal(best["state_dict"][k], last["state_dict"][k]) for k in best["state_dict"]
    )
    model.load_state_dict(best["state_dict"])
    model.eval()
    task = index["tasks"]["SciFact"]
    qids = task["query_ids"][:3]
    samples = {}
    for label, _ in budgets(cfg):
        ranking = read(root / f"evaluation/best/predictions/SciFact-k{label}.json")
        samples[label] = {
            q: dict(sorted(ranking[q].items(), key=lambda p: -p[1])[:5]) for q in qids
        }
    dids = sorted({d for ranking in samples.values() for ds in ranking.values() for d in ds})
    vectors = {}
    for side, ids in [("query", qids), ("document", dids)]:
        mapping = {}
        for shard in task["shards"]:
            if shard["side"] != side:
                continue
            assert file_sha256(Path(shard["path"])) == shard["sha256"]
            a = np.load(shard["path"], mmap_mode="r")
            rows = {v: i for i, v in enumerate(shard["ids"])}
            for key in ids:
                if key in rows:
                    mapping[key] = a[rows[key]].copy()
        vectors[side] = torch.from_numpy(np.stack([mapping[key] for key in ids]))
    cpu_errors = {}
    with torch.inference_mode():
        q, d = model(vectors["query"]), model(vectors["document"])
        for label, k in budgets(cfg):
            scores = prune(q, k) @ prune(d, k).T
            errors = [
                abs(scores[i, dids.index(did)].item() - score)
                for i, qid in enumerate(qids)
                for did, score in samples[label][qid].items()
            ]
            cpu_errors[label] = max(errors)
            assert max(errors) < 1e-4, (label, max(errors))
    csr = read("results/E5/wd0_recipe/selected_reproduction.json")
    mrl = read("results/E10/evaluation/summary.json")
    selected = summaries["best"]
    comparison = [
        dict(
            k=r["k"],
            splade_full=selected["per_k"][str(r["k"])]["full_test"],
            splade_heldout=selected["per_k"][str(r["k"])]["heldout"],
            csr_full=r["full_test"],
            csr_heldout=r["heldout"],
            mrl_full=mrl["per_k"][str(r["k"])]["full_test"],
            mrl_heldout=mrl["per_k"][str(r["k"])]["heldout"],
        )
        for r in csr["rows"]
    ]
    sparsity = {}
    for side in ["query", "document"]:
        parts = [t["sparsity"]["natural"][side] for t in selected["per_task"].values()]
        sparsity[side] = dict(
            rows=sum(p["rows"] for p in parts),
            mean_nnz=sum(p["total_nnz"] for p in parts) / sum(p["rows"] for p in parts),
        )
    shutil.copy2(root / "evaluation/selection.json", out / "evaluation/selection.json")
    write_json(
        out / "comparison.json",
        dict(
            trials=trials,
            selected_trial=record["winner"],
            selected_epoch=selected["epoch"],
            rows=comparison,
            natural=selected["per_k"]["natural"],
            natural_sparsity=sparsity,
            best_equals_final_weights=identical,
            comparison_notes="Original MRL validation-best epoch40 selected on NFCorpus only; E11 epoch128 selected on NFCorpus+FiQA; CSR final128 has different sampler/update budget. k denotes at-most-k inference pruning for E11, no training-time TopK.",
        ),
    )
    write_json(
        out / "verification.json",
        dict(
            verified_at_utc=datetime.now(timezone.utc).isoformat(),
            source_commit=submission["reviewed_commit"],
            checkpoint_identities_verified=9,
            validation_records_verified=51,
            rankings_rescored=96,
            task_protocol_scores_verified=192,
            macros_verified=24,
            initialization_and_sampling_matched=True,
            validation_selection_verified=True,
            best_equals_final_weights=identical,
            scifact_cpu_score_max_absolute_error=cpu_errors,
            rankings=hashes,
        ),
    )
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
    rows = [line.split("|") for line in accounting.splitlines() if line]
    for j in submission["jobs"]:
        row = next(r for r in rows if r[0] == j["job_id"])
        assert row[1:3] == ["COMPLETED", "0:0"]
    write_json(
        out / "accounting.json",
        dict(
            columns=["JobID", "State", "ExitCode", "Elapsed", "End"],
            timezone="Europe/Amsterdam",
            rows=rows,
        ),
    )
    print(
        json.dumps(
            dict(
                verified=True,
                comparison=comparison,
                natural_sparsity=sparsity,
                cpu_error=cpu_errors,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
