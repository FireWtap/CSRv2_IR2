"""Bind the audited dual-evaluation inputs to a completed seed-repeat checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from .common import load_config, write_json
from .e3_missing_queries import file_sha256
from .e5_evaluate import evaluate
from .splits import digest


def bind_completed_training(expected_config, training_output, template_path, output):
    """Reuse audited IDs/qrels/shards; replace only the completed model identity."""
    training_output, template_path, output = map(Path, (training_output, template_path, output))
    summary = json.loads((training_output / "summary.json").read_text())
    if summary["status"] != "complete" or summary["provenance"]["config"] != expected_config:
        raise ValueError("training is incomplete or configuration differs")
    progress = summary["progress"]
    if (
        progress["sampler_epoch"] != expected_config["epochs"]
        or progress["next_batch"] != 0
        or len(progress["completed_epochs"]) != expected_config["epochs"]
        or progress["global_step"] != sum(e["steps"] for e in progress["completed_epochs"])
    ):
        raise ValueError("training did not finish the configured epoch budget")
    checkpoint = training_output / "checkpoint.pth"
    checkpoint_sha256 = file_sha256(checkpoint)
    if checkpoint_sha256 != summary["checkpoint_sha256"]:
        raise ValueError("completed checkpoint checksum mismatch")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        saved["config"] != expected_config
        or saved["progress"] != progress
        or saved["identity"] != summary["identity"]
    ):
        raise ValueError("checkpoint and completion record differ")
    del saved
    index = json.loads(template_path.read_text())
    if index["sha256"] != digest({k: v for k, v in index.items() if k != "sha256"}):
        raise ValueError("audited template index checksum mismatch")
    identity = summary["identity"]
    if (
        index["training_dataset_sha256"] != identity["dataset_sha256"]
        or index["manifest_sha256"] != identity["manifest_sha256"]
        or index["config"]["training_dataset"] != expected_config["dataset"]
        or index["config"]["ks"] != expected_config["evaluation_k"]
    ):
        raise ValueError("evaluation template differs from training data/splits/k grid")
    template_digest = index["sha256"]
    config = {
        **index["config"],
        "run_name": expected_config["run_name"] + "_dual",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
    }
    index["config"] = config
    index["sha256"] = digest({k: v for k, v in index.items() if k != "sha256"})
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    write_json(output / "index.json", index)
    write_json(output / "binding.json", dict(
        template_index=str(template_path), template_index_sha256=template_digest,
        checkpoint_sha256=checkpoint_sha256, index_sha256=index["sha256"],
        training_provenance=summary["provenance"],
        selected_epoch=progress["sampler_epoch"], selection="final fixed-budget checkpoint",
        unchanged_task_inputs=True,
    ))
    return config, output / "index.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--training-output", type=Path, required=True)
    parser.add_argument("--template-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh seed evaluation output directory")
    config, index_path = bind_completed_training(
        load_config(args.config), args.training_output, args.template_index,
        args.output / "binding",
    )
    evaluate(config, index_path, args.output / "run", args.stage)


if __name__ == "__main__":
    main()
