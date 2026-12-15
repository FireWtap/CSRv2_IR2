"""Freeze, verify and export the three already-selected adapters; never train/select."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from .common import load_config, provenance, upstream_prompts, write_json
from .e3_missing_queries import file_sha256
from .handoff_inference import load_head
from .linear_mrl import LinearMRL
from .splade_adapter import SpladeAdapter
from .splits import digest


def read(path):
    return json.loads(Path(path).read_text())


def checked_index(cfg):
    index = read(cfg["evaluation_index"])
    actual = digest({k: v for k, v in index.items() if k != "sha256"})
    if actual != index["sha256"] or actual != cfg["evaluation_index_sha256"]:
        raise ValueError("Audited evaluation index mismatch")
    if len(index["tasks"]) != 8:
        raise ValueError("Expected eight tasks")
    for task in index["tasks"].values():
        if set(task["heldout_ids"]) & set(task["training_overlap_ids"]):
            raise ValueError("Held-out query overlap")
    return index


def selected_model(spec, index):
    path = Path(spec["checkpoint"])
    if file_sha256(path) != spec["checkpoint_sha256"]:
        raise ValueError(f"Selected checkpoint changed: {spec['name']}")
    reference = read(spec["reference_summary"])
    if (
        reference["status"] != "completed"
        or reference["checkpoint_sha256"] != spec["checkpoint_sha256"]
    ):
        raise ValueError("Reference result does not bind this checkpoint")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    for key, index_key in [
        ("dataset_sha256", "training_dataset_sha256"),
        ("manifest_sha256", "manifest_sha256"),
    ]:
        if saved["identity"][key] != index[index_key]:
            raise ValueError("Checkpoint/data split mismatch")
    epoch = saved.get("epoch", saved.get("progress", {}).get("sampler_epoch"))
    if epoch != spec["epoch"]:
        raise ValueError("Selected epoch mismatch")
    train = saved["config"]
    if spec["name"] == "csrv2_linear":
        if (train["embedding_dim"], train["hidden_dim"]) != (2560, 10240):
            raise ValueError("Unexpected dimensions")
        model = SparseAutoEncoder(
            input_dim=2560, hidden_dim=10240, k=2, k_aux=train["auxk"], normalize=False
        )
        state = saved["state_dict"]
        tensors = {
            k: state[v].clone().contiguous()
            for k, v in {
                "weight": "encoder.weight",
                "pre_bias": "pre_bias",
                "latent_bias": "latent_bias",
            }.items()
        }
    else:
        model = LinearMRL(2560) if spec["name"] == "linear_mrl" else SpladeAdapter(2560, 10240)
        tensors = {"weight": saved["state_dict"]["projection.weight"].clone().contiguous()}
        if spec["name"] == "linear_splade":
            tensors["bias"] = saved["state_dict"]["projection.bias"].clone().contiguous()
    model.load_state_dict(saved["state_dict"], strict=True)
    if any(not torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError("Nonfinite checkpoint tensors")
    return model.eval(), saved, tensors


def export(cfg, output, record_dir):
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing handoff")
    torch.set_num_threads(4)
    index = checked_index(cfg)
    vectors, shard_records = [], []
    seen = set()
    for task in index["tasks"].values():
        for shard in task["shards"]:
            if shard["sha256"] in seen:
                continue
            seen.add(shard["sha256"])
            path = Path(shard["path"])
            if file_sha256(path) != shard["sha256"]:
                raise ValueError(f"Cache checksum mismatch: {path}")
            x = np.load(path, mmap_mode="r", allow_pickle=False)
            if list(x.shape) != shard["shape"] or str(x.dtype) != "float32":
                raise ValueError("Cache shape/dtype mismatch")
            vectors.append(torch.from_numpy(np.array(x[:8], copy=True)))
            shard_records.append({"path": str(path), "sha256": shard["sha256"]})
    x = torch.cat(vectors)
    if not torch.allclose(x.norm(dim=1), torch.ones(len(x)), atol=1e-5, rtol=1e-5):
        raise ValueError("Expected unit-normalized backbone cache")
    output.mkdir(parents=True)
    manifest = dict(
        decision=cfg["decision"],
        ks=cfg["ks"],
        retraining=False,
        evaluation_index_sha256=index["sha256"],
        manifest_sha256=index["manifest_sha256"],
        provenance=provenance(cfg),
        models=[],
        source_shards=shard_records,
    )
    canaries = {"inputs": x[:16].contiguous()}
    for spec in cfg["models"]:
        model, saved, tensors = selected_model(spec, index)
        folder = output / spec["name"]
        folder.mkdir()
        shutil.copyfile(spec["checkpoint"], folder / "original_checkpoint.pth")
        if file_sha256(folder / "original_checkpoint.pth") != spec["checkpoint_sha256"]:
            raise ValueError("Copied checkpoint differs")
        save_file(tensors, folder / "head.safetensors")
        metadata = {
            **spec,
            "inference_sha256": file_sha256(folder / "head.safetensors"),
            "input_dim": 2560,
            "output_dim": model.hidden_dim,
            "training_config": saved["config"],
            "training_provenance": saved["provenance"],
            "training_identity": saved["identity"],
            "similarity": "dot_product" if spec["name"] == "linear_splade" else "cosine",
            "original_training_budgets": saved["config"].get(
                "dimensions", saved["config"].get("ks", [2])
            ),
        }
        write_json(folder / "metadata.json", metadata)
        portable = load_head(folder)
        parity = []
        with torch.inference_mode():
            for k in cfg["ks"]:
                expected = model({"sentence_embedding": x.clone()}, max_active_dims=k)[
                    "sentence_embedding"
                ]
                actual = portable.encode(x, k)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if (actual.count_nonzero(dim=1) > k).any():
                    raise ValueError("Budget exceeded")
                if spec["name"] == "linear_mrl" and actual[:, k:].count_nonzero():
                    raise ValueError("MRL prefix mismatch")
                parity.append({"k": k, "max_absolute_error": 0.0, "vectors": len(x)})
                z = portable.encode(canaries["inputs"], k)
                canaries[f"{spec['name']}_k{k}_scores"] = portable.similarity(
                    z[:8], z[8:]
                ).contiguous()
        metadata["all_k_cpu_parity"] = parity
        write_json(folder / "metadata.json", metadata)
        manifest["models"].append(metadata)
        del model, saved, tensors, portable
    save_file(canaries, output / "canaries.safetensors")
    shutil.copyfile(Path(__file__).with_name("handoff_inference.py"), output / "inference.py")
    write_json(output / "task_prompts.json", {t: upstream_prompts()[t] for t in index["tasks"]})
    shutil.copyfile("scripts/verify_model_handoff.py", output / "verify_bundle.py")
    shutil.copyfile("docs/reproduction/model_handoff.md", output / "README.md")
    manifest["backbone"] = dict(
        model="Qwen/Qwen3-Embedding-4B",
        revision="5cf2132abc99cad020ac570b19d031efec650f2b",
        dtype="float32",
        normalize_embeddings=True,
        max_seq_length=512,
        padding_side="left",
        pooling="last_token",
        task_prompt_applied_to="queries_and_documents",
    )
    write_json(output / "manifest.json", manifest)
    files = sorted(p for p in output.rglob("*") if p.is_file())
    (output / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(p)}  {p.relative_to(output)}\n" for p in files)
    )
    write_json(record_dir / "manifest.json", manifest)
    write_json(
        record_dir / "preflight.json",
        dict(
            status="passed",
            bundle=str(output),
            all_source_shards_verified=len(seen),
            real_vectors=len(x),
            models=3,
            tested_ks=cfg["ks"],
            exact_cpu_export_parity=True,
            original_checkpoint_hashes_verified=True,
            bundle_sha256sums=file_sha256(output / "SHA256SUMS"),
        ),
    )
    print(f"Exported and verified {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record-dir", type=Path, default=Path("results/model_handoff"))
    args = parser.parse_args()
    export(load_config(args.config), args.output, args.record_dir)


if __name__ == "__main__":
    main()
