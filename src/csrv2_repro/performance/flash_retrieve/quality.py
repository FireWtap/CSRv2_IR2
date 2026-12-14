"""Evaluate captured FP16 FlashRetrieve rankings on CPU, without another search."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .. import data
from ..measurement import save
from ..quality import load_labels, metrics


def evaluate(cfg: dict, root: Path) -> dict:
    """Check every original ID and saved-score order, then compute actual returned-rank quality."""
    rows = data.load_rows(cfg)
    qids, pids, labels = load_labels(cfg, rows)
    if len(qids) != len(set(qids)) or len(pids) != cfg["documents"]:
        raise ValueError("Invalid query identity or corpus size")
    report = dict(
        status="complete",
        queries=len(qids),
        documents=len(pids),
        manifest_sha256=cfg["manifest_sha256"],
        qrels_sha256=cfg["qrels_sha256"],
        document_dtype="float16",
        query_dtype="float32",
        accumulator_dtype="float32",
        tie_policy="Actual saved result order, including GPU zero fillers; no re-ranking",
        evaluation_scope="Saved FP16 rankings only; no GPU search or FP32 quality reuse",
        quality={},
    )
    for k in cfg["ks"]:
        case = json.loads((root / f"case_k{k}.json").read_text())
        source = case["provenance"]["config"]
        if case["status"] != "complete" or case["document_dtype"] != "float16" or source != cfg:
            raise ValueError("Incomplete or mismatched FlashRetrieve case")
        path = root / case["rankings"]["file"]
        if data.digest(path) != case["rankings"]["sha256"]:
            raise ValueError("Changed FlashRetrieve rankings")
        totals = dict(mrr_at_10=0.0, ndcg_at_10=0.0)
        count = 0
        with path.open() as stream:
            for count, line in enumerate(stream, 1):
                rank = json.loads(line)
                ids, scores = rank["corpus_row_ids"], rank["scores"]
                if (
                    count > len(qids)
                    or rank["qid"] != qids[count - 1]
                    or len(ids) != cfg["top_n"]
                    or len(set(ids)) != len(ids)
                    or any(type(i) is not int or not 0 <= i < len(pids) for i in ids)
                    or len(scores) != len(ids)
                    or any(not math.isfinite(s) or s < 0 for s in scores)
                    or any(a < b for a, b in zip(scores, scores[1:]))
                ):
                    raise ValueError("Invalid saved ranking or query order")
                value = metrics([pids[i] for i in ids], labels[rank["qid"]], cfg["top_n"])
                for key in totals:
                    totals[key] += value[key]
        if count != len(qids) or case["rankings"]["queries"] != count:
            raise ValueError("Missing query rankings")
        report["quality"][str(k)] = dict(
            metrics={key: value / count for key, value in totals.items()},
            queries=count,
            rankings_sha256=data.digest(path),
        )
    save(root / "quality.json", report)
    return report


def main() -> None:
    """Evaluate a completed configured run from its existing per-k ranking files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = data.load_config(args.config)
    evaluate(cfg, data.RESULTS / "E10" / cfg["run_name"])


if __name__ == "__main__":
    main()
