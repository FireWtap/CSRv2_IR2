"""recovery, untrained baseline and two targeted joint-MRL controls."""

import argparse
import gc
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import load_config, provenance, upstream_prompts, write_json
from .e3_missing_queries import file_sha256
from .linear_mrl import LinearMRL
from .linear_mrl_run import (
    Validation,
    evaluate_retrieval,
    final_evaluation,
    read,
    save_checkpoint,
    train,
    trial_config,
)
from .splits import digest
from .staged_training_data import StagedRetrievalTrainingDataset


def recover(cfg, root, stage):
    prepared = read(cfg["prepared_path"])
    assert (
        prepared["sha256"]
        == cfg["prepared_sha256"]
        == digest({k: v for k, v in prepared.items() if k != "sha256"})
    )
    root.mkdir(parents=True, exist_ok=False)
    snapshot = Path(prepared["model_snapshot"])
    for name, sha in prepared["model_snapshot_files"].items():
        assert file_sha256(snapshot / name) == sha
    local = stage / "qwen"
    shutil.copytree(snapshot, local, symlinks=False)
    from .e1_dense_backbone import build_dense_encoder

    dense = {**prepared["dense_config"], "model": str(local), "revision": None}
    encoder = build_dense_encoder(dense)
    prompt = upstream_prompts()["FiQA2018"]
    canary = prepared["canary"]
    shard = canary["shard"]
    assert file_sha256(Path(shard["path"])) == shard["sha256"]
    expected = np.load(shard["path"])[canary["rows"]]
    actual = encoder.model.encode(
        canary["texts"], prompt=prompt, batch_size=16, convert_to_numpy=True
    ).astype(np.float32)
    cos = F.cosine_similarity(torch.from_numpy(expected), torch.from_numpy(actual), dim=1)
    relative = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    if float(cos.min()) < 0.99999 or relative > 0.001:
        raise ValueError(
            f"Backbone canary does not match original cache: cosine={float(cos.min())}, relative_error={relative}"
        )
    vectors = encoder.model.encode(
        prepared["texts"],
        prompt=prompt,
        batch_size=16,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    original = prepared["original_shard"]
    assert list(vectors.shape) == original["shape"] and np.isfinite(vectors).all()
    assert (np.linalg.norm(vectors, axis=1) > 0).all()
    path = root / "fiqa-validation.npy"
    np.save(path, vectors)
    replacement = {**original, "path": str(path), "sha256": file_sha256(path)}
    record = dict(
        manifest_sha256=prepared["manifest_sha256"],
        dataset_sha256=prepared["dataset_sha256"],
        prepared_sha256=prepared["sha256"],
        provenance=provenance(cfg),
        source_sha256=file_sha256(Path(__file__)),
        canary=dict(queries=16, min_cosine=float(cos.min()), relative_l2_error=relative),
        tasks={"FiQA2018": dict(original_shard_sha256=original["sha256"], shard=replacement)},
    )
    record["sha256"] = digest(record)
    write_json(root / "overrides.json", record)
    print("FiQA validation restored:", record["sha256"], flush=True)


def baseline(cfg, root, stage):
    root.mkdir(parents=True, exist_ok=False)
    index = read(cfg["evaluation_index"])
    assert index["sha256"] == digest({k: v for k, v in index.items() if k != "sha256"})
    bundle = read(cfg["dataset"])
    assert index["training_dataset_sha256"] == bundle["sha256"]
    assert index["manifest_sha256"] == bundle["manifest_sha256"]
    model = LinearMRL(cfg["embedding_dim"]).cuda().eval()
    checkpoint = root / "identity.pth"
    save_checkpoint(
        checkpoint, dict(state_dict=model.state_dict(), epoch=0, optimizer_updates=0, config=cfg)
    )
    summary = dict(
        status="running",
        provenance=provenance(cfg),
        training_provenance=None,
        checkpoint_sha256=file_sha256(checkpoint),
        checkpoint_choice="identity",
        selected_epoch=0,
        optimizer_updates=0,
        evaluation_dimensions=cfg["dimensions"],
        metric="graded nDCG@10 x100; eight-task macro",
        index_sha256=index["sha256"],
        manifest_sha256=index["manifest_sha256"],
        per_task={},
        per_k={},
    )
    evaluate_retrieval(model, cfg, index, root / "identity", stage, summary, cfg["dimensions"])
    del model
    gc.collect()
    torch.cuda.empty_cache()
    original = read("results/E10/submission.json")
    original_cfg = load_config(original["config"])
    final_evaluation(
        original_cfg, Path(original["root"]), root / "joint_final", stage, checkpoint_choice="last"
    )
    data = StagedRetrievalTrainingDataset(cfg["dataset"], stage)
    validation = Validation(data, cfg)
    values = {}
    for label, filename in [
        ("identity", None),
        ("joint_epoch40", "best.pth"),
        ("joint_epoch128", "last.pth"),
    ]:
        model = LinearMRL(cfg["embedding_dim"]).cuda().eval()
        if filename:
            saved = torch.load(
                Path(original["root"]) / "trial-5" / filename, map_location="cpu", weights_only=True
            )
            model.load_state_dict(saved["state_dict"])
        values[label] = validation.score(model, cfg["dimensions"])
        del model
    write_json(
        root / "two_task_validation.json",
        dict(
            provenance=provenance(cfg),
            override_sha256=file_sha256(Path(cfg["validation_overrides"])),
            scores=values,
            note="Diagnostics on the surviving original checkpoints only; not a retrospective full checkpoint search.",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["recover", "baseline", "train"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(8)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU allocation required")
    if args.root.exists():
        raise FileExistsError("Fresh diagnostic root required")
    if args.mode == "recover":
        recover(cfg, args.root, args.stage)
    elif args.mode == "baseline":
        baseline(cfg, args.root, args.stage)
    else:
        train(
            trial_config(cfg, 0),
            args.root / "trial-0",
            args.stage,
            config_path=args.config,
            extra_sources=["src/csrv2_repro/linear_mrl_targeted.py"],
        )
        for choice, label in [("last", "final"), ("best", "best")]:
            final_evaluation(
                cfg,
                args.root,
                args.root / f"evaluation_{label}",
                args.stage,
                checkpoint_choice=choice,
            )


if __name__ == "__main__":
    main()
