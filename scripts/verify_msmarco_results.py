"""Verify recorded MS MARCO rankings and timings on CPU using independent pytrec_eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytrec_eval


def digest(path: Path) -> str:
    """Identify exact result/input bytes without loading whole files."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(run: Path, bundle: Path, rankings: Path) -> dict:
    """Check every recorded prediction, recompute per-query metrics, and audit raw timings."""
    summary = json.loads((run / "summary.json").read_text())
    cfg = summary["protocol"]
    assert digest(bundle / "manifest.jsonl") == cfg["manifest_sha256"]
    assert digest(bundle / "qrels.json") == cfg["qrels_sha256"]
    qids, positions = [], {}
    with (bundle / "manifest.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["role"] == "query":
                qids.append(row["id"])
            else:
                assert row["id"] not in positions
                positions[row["id"]] = len(positions)
    labels = {qid: {} for qid in qids}
    with (bundle / "qrels.tsv").open() as stream:
        for line in stream:
            qid, _, pid, grade = line.split()
            assert pid in positions and pid not in labels[qid]
            labels[qid][pid] = int(grade)
    assert labels == json.loads((bundle / "qrels.json").read_text())
    assert len(qids) == 6980 and len(positions) == 1000000
    evaluator = pytrec_eval.RelevanceEvaluator(labels, {"recip_rank", "ndcg_cut_10"})
    reports = []
    input_hashes = {"summary.json": digest(run / "summary.json")}
    splade = cfg.get("representation") == "spladev3"
    linear = cfg.get("representation") == "csrv2_linear"
    assert len(summary["quality"]) == (len(cfg["ks"]) if linear else 7 if splade else 13)
    for name, meta in summary["quality"].items():
        path = rankings / Path(meta["rankings"]).name
        assert digest(path) == meta["rankings_sha256"], name
        predicted, stored, ties = {}, {}, 0
        with path.open() as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                qid = row["query_id"]
                assert qid == qids[index] and qid not in predicted, name
                ids, scores = row["document_ids"], row["scores"]
                assert len(ids) == len(set(ids)) == len(scores) == 10, (name, qid)
                assert all(pid in positions for pid in ids)
                assert all(math.isfinite(value) for value in scores)
                assert list(range(10)) == sorted(
                    range(10), key=lambda i: (-scores[i], positions[ids[i]])
                )
                # Preserve the actual saved order: TREC's own score-tie rule differs.
                # Rank surrogate scores affect ordering only, not relevance grades.
                predicted[qid] = {pid: float(10 - rank) for rank, pid in enumerate(ids)}
                stored[qid] = row
                ties += len(set(scores)) < 10
        assert len(predicted) == len(qids), name
        independent = evaluator.evaluate(predicted)
        differences = []
        for qid, measured in independent.items():
            differences.extend(
                [
                    abs(measured["recip_rank"] - stored[qid]["mrr_at_10"]),
                    abs(measured["ndcg_cut_10"] - stored[qid]["ndcg_at_10"]),
                ]
            )
        mrr = float(np.mean([v["recip_rank"] for v in independent.values()]))
        ndcg = float(np.mean([v["ndcg_cut_10"] for v in independent.values()]))
        differences.extend(
            [abs(mrr - meta["metrics"]["mrr_at_10"]), abs(ndcg - meta["metrics"]["ndcg_at_10"])]
        )
        assert max(differences) < 1e-12, (name, max(differences))
        reports.append(
            dict(
                representation=name,
                queries=len(predicted),
                predictions=10 * len(predicted),
                mrr_at_10=mrr,
                ndcg_at_10=ndcg,
                max_metric_error=max(differences),
                queries_with_tied_returned_scores=ties,
                rankings_sha256=meta["rankings_sha256"],
            )
        )
    samples, failures = 0, []
    for entry in summary["cases"]:
        path = run / entry["file"]
        input_hashes[path.name] = digest(path)
        case = json.loads(path.read_text())
        assert case["scope"] == "scoring"
        if case["status"] != "complete":
            failures.append(dict(case=case["case"], error=case["error"]))
            continue
        raw = case["samples"]
        assert len(raw) == 2000 and case["corpus_blocks"] == 1
        assert case["documents"] == 1000000 and case["query_batch_size"] == 512
        assert [r["round"] for r in raw] == list(range(2000))
        assert [r["query_start"] for r in raw] == [(i * 512) % 6980 for i in range(2000)]
        assert all("selection_ms" not in r and "merge_ms" not in r for r in raw)
        for field, stats in case["statistics_ms"].items():
            values = np.array([r[field] for r in raw if field in r])
            assert np.isfinite(values).all() and (values >= 0).all()
            for key, expected in (
                ("mean", values.mean()),
                ("median", np.median(values)),
                ("std", values.std()),
                ("p95", np.percentile(values, 95)),
            ):
                assert np.isclose(stats[key], expected, rtol=1e-12, atol=1e-12), (path, field, key)
        samples += len(raw)
    if linear:
        assert len(summary["cases"]) == len(cfg["ks"]) and samples == 2000 * len(cfg["ks"])
        assert not failures and {entry["case"]["k"] for entry in summary["cases"]} == set(cfg["ks"])
        for entry in summary["cases"]:
            assert entry["case"]["method"] == "native_spmm"
            assert entry["linear_head"]["inference_sha256"] == cfg["linear"]["sha256"]
            assert entry["linear_canaries"]["passed"]
            assert entry["ranking_check"]["documents"] == 1000000
            assert {Path(p).name for p in entry["input_files"]} == {
                "dense_query.npy",
                "dense_document.npy",
            }
    elif splade:
        assert len(summary["cases"]) == 7 and samples == 14000 and not failures
        assert {entry["case"]["k"] for entry in summary["cases"]} == {2, 4, 8, 16, 32, 64, None}
    else:
        assert len(summary["cases"]) == 25 and samples == 48000
        assert (
            len(failures) == 1
            and failures[0]["case"]["method"] == "native_spgemm"
            and failures[0]["case"]["k"] == 64
        )
    return dict(
        passed=True,
        evaluator="pytrec_eval",
        metric_order="Saved rank order, encoded as unique rank-surrogate scores to preserve deterministic ties",
        documents=len(positions),
        queries=len(qids),
        representations=reports,
        timed_samples=samples,
        failures=failures,
        input_hashes=input_hashes,
        verification_script_sha256=digest(Path(__file__)),
    )


def main() -> None:
    """Write a small reproducible verification report; no GPU, encoding or search is run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.run, args.bundle, args.rankings)
    (args.run / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Verified {len(report['representations'])} representations, {report['queries']} queries each, {report['timed_samples']} timing observations"
    )


if __name__ == "__main__":
    main()
