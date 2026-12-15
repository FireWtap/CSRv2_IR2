"""Freeze the three Phase 1 heads and cache ordered activations on both datasets."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
import tomllib
from pathlib import Path

import numpy as np


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify(path, expected):
    check(sha(path) == expected, f"Bad SHA256 {path}")
    return path


def arguments():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source", type=Path)
    args = ap.parse_args()
    cfg = tomllib.loads(args.config.read_text())
    return cfg, args


def provenance(cfg):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    return dict(
        config=cfg,
        config_sha256=sha("configs/E12_transfer.toml"),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        git_commit=os.getenv("RUN_COMMIT") or git("rev-parse", "HEAD"),
        upstream_commit=git("-C", "third_party/CSRv2", "rev-parse", "HEAD"),
        host=platform.node(),
        cpus=os.getenv("SLURM_CPUS_PER_TASK"),
        cpu=next(
            x.split(":", 1)[1].strip()
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if x.startswith("model name")
        ),
        numpy=np.__version__,
        python=platform.python_version(),
    )


def indices(cfg):
    pre = read(cfg["phase1_preflight"])
    original = tomllib.loads(Path(cfg["phase1"]).read_text())
    indices = []
    for path, expected in [
        (original["evaluation_index"], pre["frozen_index_sha256"]),
        (pre["released_index_path"], pre["released_index_sha256"]),
    ]:
        data = read(path)
        fields = {k: v for k, v in data.items() if k != "sha256"}
        digest = hashlib.sha256(
            json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        check(expected == digest == data["sha256"], "MTEB digest")
        indices.append(data)
    for t, task in indices[0]["tasks"].items():
        check(task["corpus_ids"] == indices[1]["tasks"][t]["corpus_ids"], "MTEB order")
    return indices


def weights(cfg, spec):
    from safetensors.torch import load_file
    import torch

    name = spec["name"]
    if spec["kind"] == "sae_released":
        path = Path(spec["sae_dir"]) / "model.safetensors"
        digest = spec["safetensors_sha256"]
    else:
        path = Path(cfg["bundle"]) / name / "head.safetensors"
        digest = cfg["exports"][name]
    state = load_file(verify(path, digest))
    w = state.get("weight", state.get("decoder.linear.weight")).float().contiguous()
    check(w.shape == (10240, 2560), "Head orientation")

    def forward(x):
        if "bias" in state:
            return torch.log1p(torch.relu(torch.nn.functional.linear(x, w, state["bias"])))
        return torch.nn.functional.linear(
            x - state["pre_bias"].float(), w, state["latent_bias"].float()
        )

    return forward, dict(
        sha256=digest,
        checkpoint_sha256=spec.get("checkpoint_sha256", digest),
        similarity="dot" if "bias" in state else "cosine",
    )


def project(head, arrays, dest, n, cap, batch):
    import torch

    ids = np.lib.format.open_memmap(
        str(dest) + "_ids.npy", mode="w+", dtype=np.int32, shape=(n, cap)
    )
    vals = np.lib.format.open_memmap(
        str(dest) + "_values.npy", mode="w+", dtype=np.float32, shape=(n, cap)
    )
    offset = 0
    with torch.inference_mode():
        for arr in arrays:
            check(arr.dtype == np.float32 and arr.shape[1] == 2560, "source shape or dtype")
            for lo in range(0, len(arr), batch):
                x = torch.from_numpy(arr[lo : lo + batch])
                y = head(x)
                v, i = y.topk(cap, sorted=True)
                pos = slice(offset, offset + len(x))
                ids[pos] = i.numpy()
                vals[pos] = v.clamp_min_(0).numpy()
                offset += len(x)
                if offset // 100000 != (offset - len(x)) // 100000:
                    print("projected", offset, flush=True)
    check(
        offset == n and np.isfinite(vals).all() and (vals[:, :-1] >= vals[:, 1:]).all(), "bad codes"
    )
    files = {}
    for suffix, data in [("ids", ids), ("values", vals)]:
        path = dest.with_name(dest.name + "_" + suffix + ".npy")
        data.flush()
        files[path.name] = sha(path)
    return files


def main():
    import torch

    cfg, args = arguments()
    out = args.root
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(min(32, int(os.environ["SLURM_CPUS_PER_TASK"])))
    p = provenance(cfg)
    p.update(torch=str(torch.__version__), threads=torch.get_num_threads())
    art = Path(cfg["artifact_dir"])
    meta = read(verify(art / "metadata.json", cfg["artifact_metadata_sha256"]))
    inp = read(verify(Path(cfg["inputs_dir"]) / "metadata.json", cfg["inputs_metadata_sha256"]))
    check(
        meta["complete"] and meta["manifest_sha256"] == inp["outputs"]["manifest.jsonl"], "manifest"
    )
    qwen, lora = indices(cfg)
    specs = tomllib.loads(Path(cfg["phase1"]).read_text())["models"][:3]
    check([s["name"] for s in specs] == cfg["models"], "model roster")
    info = dict(
        provenance=p,
        models={},
        files={},
        manifest=meta["manifest_sha256"],
        arrays=meta["arrays"],
        mteb_indices=[qwen["sha256"], lora["sha256"]],
        task_order=list(qwen["tasks"]),
    )
    for mode, index in [("csrv2", lora), ("dense", qwen)]:
        arrays = {}
        print("Checking", mode, flush=True)
        for side in ["query", "document"]:
            item = meta["arrays"][mode + "/" + side]
            path = verify(art / item["file"], item["sha256"])
            arrays[side] = [np.load(path, mmap_mode="c")]
        shards = [
            s
            for t in info["task_order"]
            for s in index["tasks"][t]["shards"]
            if s["side"] == "document"
        ]
        arrays["mteb"] = [np.load(verify(s["path"], s["sha256"]), mmap_mode="c") for s in shards]
        for spec in specs:
            if (mode == "csrv2") != (spec["cache"] == "released_lora"):
                continue
            head, ident = weights(cfg, spec)
            name = spec["name"]
            info["models"][name] = ident
            for side, n in [("query", 6980), ("mteb", 240884), ("document", 1000000)]:
                print(name, side, round(time.monotonic() - started, 2), flush=True)
                cap = max(cfg["ks"]) + (0 if side == "mteb" else cfg["mask"])
                info["files"].update(
                    project(head, arrays[side], out / (name + "_" + side), n, cap, cfg["batch"])
                )
            del head
            write(out / "progress.json", info)
        del arrays
    info["seconds"] = time.monotonic() - started
    write(out / "projection.json", info)
    print("Completed", info["seconds"], flush=True)


if __name__ == "__main__":
    main()
