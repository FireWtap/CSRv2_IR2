"""CPU preflight for E12 (D-036): verify all 6 sparse heads and all 17 released cache shards."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
from pathlib import Path

from csrv2_repro.build_training_data import text_map
from csrv2_repro.common import load_config, provenance, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.selected_model_handoff import checked_index
from csrv2_repro.sparse_analysis import audit_released_cache_index, load_sparse_head
from csrv2_repro.splits import digest, load_source

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/E12/preflight.json"))
    parser.add_argument(
        "--released-index-out",
        type=Path,
        default=Path("/scratch-shared/scur0944/csrv2/evaluation/E12-preflight-20261208/released_index.json"),
    )
    parser.add_argument(
        "--task-texts-out",
        type=Path,
        default=Path("/scratch-shared/scur0944/csrv2/evaluation/E12-preflight-20261208/task_texts.json.gz"),
    )
    parser.add_argument("--reuse-released-index", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    scratch_root = Path(cfg["released_cache_root"]).parent.parent
    os.environ.setdefault("SCRATCH_ROOT", str(scratch_root))
    os.environ.setdefault("HF_HOME", str(scratch_root / "hf"))
    frozen_index = checked_index(cfg)

    if args.reuse_released_index and args.released_index_out.is_file():
        released_index = json.loads(args.released_index_out.read_text())
        expected_sha = digest({k: v for k, v in released_index.items() if k != "sha256"})
        if released_index.get("sha256") != expected_sha:
            raise ValueError("Existing released_index checksum mismatch")
        task_texts = {}
        for name, task in frozen_index["tasks"].items():
            logger.info("Bundling texts for %s", name)
            queries = text_map(next(iter(load_source(task["source"], "queries").values())))
            corpus = text_map(next(iter(load_source(task["source"], "corpus").values())), True)
            task_texts[name] = {
                "queries": {q: queries[q] for q in task["query_ids"]},
                "corpus": {d: corpus[d] for d in task["corpus_ids"]},
            }
    else:
        released_index, raw_texts = audit_released_cache_index(cfg, frozen_index)
        released_index["sha256"] = digest({k: v for k, v in released_index.items() if k != "sha256"})
        write_json(args.released_index_out, released_index)
        task_texts = {
            name: {
                "queries": {q: raw_texts[name]["queries"][q] for q in task["query_ids"]},
                "corpus": {d: raw_texts[name]["corpus"][d] for d in task["corpus_ids"]},
            }
            for name, task in frozen_index["tasks"].items()
        }

    args.task_texts_out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.task_texts_out, "wt", encoding="utf-8") as gz:
        json.dump(task_texts, gz, ensure_ascii=False)
    texts_sha = file_sha256(args.task_texts_out)

    model_records = []
    for spec in cfg["models"]:
        idx_check = None if spec["kind"] == "sae_released" else frozen_index
        head, meta = load_sparse_head(spec, idx_check)
        model_records.append(
            {
                **meta,
                "input_dim": head.input_dim,
                "hidden_dim": head.hidden_dim,
                "similarity": head.similarity,
                "has_stats_last_nonzero": head.stats_last_nonzero is not None,
            }
        )
        del head

    n_rel_shards = sum(len(t["shards"]) for t in released_index["tasks"].values())
    report = {
        "status": "passed",
        "decision": cfg["decision"],
        "provenance": provenance(cfg),
        "frozen_index_sha256": frozen_index["sha256"],
        "released_index_path": str(args.released_index_out),
        "released_index_sha256": released_index["sha256"],
        "task_texts_path": str(args.task_texts_out),
        "task_texts_sha256": texts_sha,
        "released_cache_root": released_index["root"],
        "released_shards_verified": n_rel_shards,
        "models_verified": model_records,
    }
    write_json(args.output, report)
    print(f"E12 preflight PASSED: {len(model_records)} models, {n_rel_shards} shards, texts bundled")


if __name__ == "__main__":
    main()
