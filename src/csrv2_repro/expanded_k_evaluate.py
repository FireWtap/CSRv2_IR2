"""D-035: evaluate frozen selected checkpoints at a denser inference-budget grid."""

import argparse
import os
import time
from pathlib import Path

import torch
from mteb.evaluation.evaluators.RetrievalEvaluator import DenseRetrievalExactSearch

from .common import load_config, provenance, write_json
from .e5_evaluate import IndexedHeadEncoder, score_protocols
from .selected_model_handoff import checked_index, selected_model
from .splade_adapter_run import DotEncoder


def evaluate(cfg, root, stage):
    if not torch.cuda.is_available():
        raise RuntimeError("Full evaluation requires the allocated GPU")
    if root.exists():
        raise FileExistsError("Refusing to overwrite an existing evaluation")
    if cfg["ks"] != sorted(set(cfg["ks"])) or not all(2 <= k <= 2560 for k in cfg["ks"]):
        raise ValueError("Invalid evaluation grid")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    index = checked_index(cfg)
    root.mkdir(parents=True)
    write_json(root / "frozen_selection.json", dict(config=cfg, provenance=provenance(cfg)))
    for spec in cfg["models"]:
        model, saved, _ = selected_model(spec, index)
        model = model.cuda().eval()
        output = root / spec["name"]
        encoder_type = DotEncoder if spec["name"] == "linear_splade" else IndexedHeadEncoder
        summary = dict(
            status="running",
            reviewed_source_commit=os.environ.get("EVAL_COMMIT", provenance(cfg)["git_commit"]),
            model=spec["name"],
            decision=cfg["decision"],
            checkpoint_sha256=spec["checkpoint_sha256"],
            selected_epoch=spec["epoch"],
            selection=spec["selection"],
            training_config=saved["config"],
            training_provenance=saved["provenance"],
            provenance=provenance(cfg),
            index_sha256=index["sha256"],
            manifest_sha256=index["manifest_sha256"],
            training_dataset_sha256=index["training_dataset_sha256"],
            ks=cfg["ks"],
            metric="graded nDCG@10 x100; eight-task macro",
            retraining=False,
            similarity="dot_product" if spec["name"] == "linear_splade" else "cosine",
            protocol_notes={
                "full_test": "Training-query overlap in five fallback tasks.",
                "heldout": "D-007 protected queries; no checkpoint reselection.",
            },
            per_task={},
            per_k={},
        )
        started = time.monotonic()
        for name, task in index["tasks"].items():
            encoder = encoder_type(task, model, stage, spec["projection_batch_size"])
            summary["per_task"][name] = dict(per_k={})
            for k in cfg["ks"]:
                encoder.k = k
                search = DenseRetrievalExactSearch(
                    encoder,
                    encode_kwargs={},
                    corpus_chunk_size=index["config"]["corpus_chunk_size"],
                )
                ranking = search.search(
                    {d: d for d in task["corpus_ids"]}, {q: q for q in task["query_ids"]}, 100, name
                )
                scores, per_query = score_protocols(task, ranking)
                summary["per_task"][name]["per_k"][str(k)] = scores
                write_json(output / "predictions" / f"{name}-k{k}.json", ranking)
                write_json(output / "per_query" / f"{name}-k{k}.json", per_query)
                print(f"{spec['name']} {name} k{k}: {scores}", flush=True)
                write_json(output / "summary.json", summary)
            summary["per_task"][name]["embedding_health"] = encoder.health
            if hasattr(encoder, "sparsity"):
                summary["per_task"][name]["sparsity"] = encoder.sparsity
            del encoder
        for k in cfg["ks"]:
            summary["per_k"][str(k)] = {
                p: sum(
                    t["per_k"][str(k)][p]["ndcg_at_10_x100"] for t in summary["per_task"].values()
                )
                / len(summary["per_task"])
                for p in ["full_test", "heldout"]
            }
        summary.update(status="completed", elapsed_seconds=time.monotonic() - started)
        write_json(output / "summary.json", summary)
        del model, saved
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--stage", required=True, type=Path)
    args = parser.parse_args()
    evaluate(load_config(args.config), args.root, args.stage)


if __name__ == "__main__":
    main()
