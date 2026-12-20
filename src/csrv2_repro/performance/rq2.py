"""MS MARCO-only head loading and canonical FP32 quality for the RQ2 extension."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from . import data, linear, quality
from .measurement import save

HEADS = {
    "linear_mrl": (
        "linear_mrl_bs128_pat50",
        14,
        "627c909e0ed42ff10a2c27dfd2281aa48772de6fa01a90ce4b2f2902f33f5baf",
    ),
    "csrv2_linear": (
        "csrv2_linear_rowshuffle_bs256_pat50",
        23,
        "681b2de390d49c0716c4b75d2573e90bc4449fb751dcb4d0479f85a1e67b90a8",
    ),
    "linear_splade": (
        "linear_splade_bs128_pat50",
        354,
        "0b49b1cfb51b20e57cd9fd7b16a6fc41e3d4bbd1866a0b24d8741eaf4db2b2e0",
    ),
}
KS = [2, 4, 8, 16, 32, 64]
MANIFEST = "b3cab78aa9d75ab29d559041102a672d3d3f12e2f3dad21b353e7ca345eb8ae1"
QRELS = "8f0be4860f8353f687b44105d025ba9c602f28ff769a824772d8904d114e4958"
DENSE_SHA = {
    "query": "6a70306ab77e102b9f44716d132d2be59a5c418cee290318f06f7bd686ff4ce6",
    "document": "2f14b84175f0437245abdb35c2d51c183eeb26223d203eb136e76fb0eecd88d6",
}


def load_head(cfg, device):
    rep = cfg["representation"]
    if rep == "native_mrl":
        return {}, {"name": rep, "similarity": "cosine"}
    run, epoch, digest = HEADS[rep]
    spec = cfg["linear"]
    path = Path(spec["head_dir"]) / "head.safetensors"
    meta_path = Path(spec["metadata"])
    if (
        path.parent.name != run
        or spec["sha256"] != digest
        or data.digest(path) != digest
        or data.digest(meta_path) != spec["metadata_sha256"]
    ):
        raise ValueError(f"Unverified MS MARCO head: {path}")
    meta = json.loads(meta_path.read_text())
    width = 2560 if rep == "linear_mrl" else 10240
    sim = "dot_product" if rep == "linear_splade" else "cosine"
    expected = dict(
        name=rep,
        epoch=epoch,
        inference_sha256=digest,
        similarity=sim,
        input_dim=2560,
        output_dim=width,
    )
    if (
        any(meta.get(k) != v for k, v in expected.items())
        or meta["split_meta"]["train_queries"] != 497939
    ):
        raise ValueError(f"Wrong training provenance: {rep}")
    weights = load_file(path, device="cpu")
    shapes = {"weight": (width, 2560)}
    if rep == "linear_splade":
        shapes["bias"] = (width,)
    if rep == "csrv2_linear":
        shapes.update(pre_bias=(2560,), latent_bias=(width,))
    if set(weights) != set(shapes):
        raise ValueError(f"Unexpected parameters: {rep}")
    for key, x in weights.items():
        if x.shape != shapes[key] or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"Invalid parameter: {key}")
    return {key: x.to(device) for key, x in weights.items()}, meta


def encode(x, rep, w, k):
    if rep == "native_mrl":
        return F.normalize(x[:, :k], dim=1)
    if rep == "linear_mrl":
        return F.normalize(F.linear(x, w["weight"])[:, :k], dim=1).contiguous()
    if rep == "csrv2_linear":
        z = F.linear(x - w["pre_bias"], w["weight"], w["latent_bias"])
    elif rep == "linear_splade":
        z = F.linear(x, w["weight"], w["bias"]).relu().log1p()
    else:
        raise ValueError(rep)
    values, ids = z.topk(k, dim=1)
    code = torch.zeros_like(z).scatter_(1, ids, values)
    return F.normalize(code.relu(), dim=1) if rep == "csrv2_linear" else code


def check_data(cfg):
    metadata = json.loads((Path(cfg["artifact_dir"]) / "metadata.json").read_text())
    if (
        cfg["manifest_sha256"] != MANIFEST
        or cfg["ks"] != KS
        or cfg["dtype"] != "float32"
        or any(metadata["arrays"]["dense/" + r]["sha256"] != h for r, h in DENSE_SHA.items())
    ):
        raise ValueError("Unexpected RQ2 input identity or protocol")


@torch.inference_mode()
def prepare(cfg, rows, k, device, cached=None):
    check_data(cfg)
    rep = cfg["representation"]
    w, meta = load_head(cfg, device)
    vectors, paths = cached if cached else data.load_vectors(cfg, rows, ("dense",))
    linear.check_inputs(vectors)
    sparse = rep in ("csrv2_linear", "linear_splade")
    size = cfg["prepare_batch_size"]
    out = {}
    for role, count in (("query", 6980), ("document", 1000000)):
        array = vectors["dense", role]
        if array.shape != (count, 2560):
            raise ValueError(f"Unexpected {role} shape {array.shape}")
        chunks = []
        for i in range(0, count, size):
            x = torch.from_numpy(np.array(array[i : i + size], copy=True, order="C")).to(device)
            z = encode(x, rep, w, k)
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite representations")
            chunks.append(z.to_sparse_csr() if sparse and role == "document" else z)
            del x, z
        out[role] = (
            data.join_csr_rows(chunks) if sparse and role == "document" else torch.cat(chunks)
        )
    return out["query"], [out["document"]], paths, meta


@torch.inference_mode()
def evaluate(cfg):
    root = data.RESULTS / "E7" / cfg["run_name"]
    root.mkdir(parents=True, exist_ok=False)
    state = dict(status="running", protocol=cfg, provenance=data.provenance(cfg), quality={})
    try:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one GPU")
        gpu = torch.cuda.get_device_properties(0)
        if "A100" not in gpu.name or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30:
            raise RuntimeError("Expected A100 40GB")
        device = torch.device("cuda")
        torch.set_float32_matmul_precision("highest")
        check_data(cfg)
        if cfg["qrels_sha256"] != QRELS or cfg["top_n"] != 10 or cfg["quality_batch_size"] != 32:
            raise ValueError("Unexpected quality protocol")
        rows = data.load_rows(cfg)
        qids, _, labels = quality.load_labels(cfg, rows)
        state["fixtures"] = quality.fixtures(device)
        cached = data.load_vectors(cfg, rows, ("dense",))
        for k in KS:
            name = f"{cfg['representation']}_k{k}"
            queries, blocks, _, meta = prepare(cfg, rows, k, device, cached)
            result = quality.evaluate(cfg, rows, queries, blocks, name)
            del queries, blocks
            torch.cuda.empty_cache()
            recall = []
            with Path(result["rankings"]).open() as stream:
                for qid, line in zip(qids, stream, strict=True):
                    row = json.loads(line)
                    if row["query_id"] != qid or len(set(row["document_ids"])) != 10:
                        raise ValueError("Ranking order or uniqueness mismatch")
                    relevant = {pid for pid, g in labels[qid].items() if g > 0}
                    recall.append(len(relevant.intersection(row["document_ids"])) / len(relevant))
            result["metrics"]["recall_at_10"] = float(np.mean(recall))
            result["head"] = meta
            save(Path(result["rankings"]).with_suffix(".json"), result)
            state["quality"][name] = result
            save(root / "summary.json", state)
            print(name, result["metrics"], flush=True)
        state["status"] = "complete"
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        save(root / "summary.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    evaluate(data.load_config(parser.parse_args().config))
