"""Prepare pinned FiQA text inputs and fixed configs; no backbone inference."""

import json
from pathlib import Path
from csrv2_repro.paths import scratch_root

from datasets import Dataset

from csrv2_repro.common import load_config, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.splits import digest


def toml(path, cfg):
    Path(path).write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in cfg.items()))


def main():
    cfg = load_config("configs/E10_linear_mrl.toml")
    base = Path(cfg["dataset"])
    bundle = json.loads(base.read_text())
    location = bundle["tasks"]["FiQA2018"]
    path = base.parent / location["index"]
    assert file_sha256(path) == location["sha256"]
    ix = json.loads(path.read_text())
    part = ix["partitions"]["validation"]
    arrow = (
        scratch_root()
        / "hf/datasets/mteb___fiqa/queries/0.0.0"
        / ix["source"]["revision"]
        / "fiqa-queries.arrow"
    )
    texts = {str(r["_id"]): r["text"] for r in Dataset.from_file(str(arrow))}
    query_texts = [texts[q] for q in part["query_ids"]]
    assert digest(query_texts) == part["shard"]["texts_sha256"]
    assert digest(part["query_ids"]) == part["shard"]["ids_sha256"]
    train = ix["partitions"]["train"]
    dense = bundle["config"]["resolved_dense_config"]
    snapshot = (
        scratch_root()
        / "validation_recovery/hf/hub/models--Qwen--Qwen3-Embedding-4B/snapshots"
        / dense["revision"]
    )
    weights = json.loads((snapshot / "model.safetensors.index.json").read_text())
    for name in set(weights["weight_map"].values()):
        assert (snapshot / name).is_file()
    prepared = dict(
        dataset_sha256=bundle["sha256"],
        manifest_sha256=bundle["manifest_sha256"],
        task="FiQA2018",
        source=ix["source"],
        dense_config=dense,
        model_snapshot=str(snapshot),
        model_snapshot_files={
            str(p.relative_to(snapshot)): file_sha256(p) for p in snapshot.rglob("*") if p.is_file()
        },
        query_ids=part["query_ids"],
        texts=query_texts,
        original_shard=part["shard"],
        canary=dict(
            query_ids=train["query_ids"][:16],
            texts=[texts[q] for q in train["query_ids"][:16]],
            rows=train["rows"][:16],
            shard=train["shard"],
        ),
    )
    prepared["sha256"] = digest(prepared)
    inputs = Path("outputs/E10/targeted/fiqa_inputs.json")
    write_json(inputs, prepared)
    root = str(scratch_root() / "linear_mrl/E10-targeted-20261129")
    shared = {
        **cfg,
        "learning_rates": [5e-4],
        "temperatures": [0.2],
        "validation_tasks": ["NFCorpus", "FiQA2018"],
        "validation_overrides": root + "/validation/overrides.json",
    }
    for name, initialization, candidates in [
        ("orthogonal", "orthogonal", 0),
        ("candidates512", "identity", 512),
        ("baseline", "identity", 0),
    ]:
        toml(
            f"configs/E10_targeted_{name}.toml",
            {
                **shared,
                "run_name": f"linear_mrl_{name}_seed1227",
                "initialization": initialization,
                "document_candidates": candidates,
            },
        )
    toml(
        "configs/E10_targeted_recover.toml",
        dict(
            exp_id="E10",
            run_name="fiqa_validation_recovery",
            prepared_path=str(inputs),
            prepared_sha256=prepared["sha256"],
            seed=1227,
        ),
    )
    write_json(
        Path("results/E10/targeted/recovery_inputs.json"),
        dict(
            prepared_path=str(inputs),
            prepared_sha256=prepared["sha256"],
            source=ix["source"],
            dense_config=dense,
            dataset_sha256=bundle["sha256"],
            manifest_sha256=bundle["manifest_sha256"],
            queries=500,
            canary_queries=16,
            model_snapshot=str(snapshot),
            model_snapshot_files=prepared["model_snapshot_files"],
        ),
    )
    print("Pinned inputs and four configs prepared:", prepared["sha256"])


if __name__ == "__main__":
    main()
