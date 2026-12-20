"""Stage the MTEB transfer experiment after running stage.py.

The original heads are exported by selected_model_handoff. CSRV2_HEADS and
MATCHED_ROOT override their local locations independently of the DAS-6 paths.
"""

import os
import hashlib
import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from csrv2_repro.paths import scratch_root, das6_root

import torch
from safetensors.torch import load_file, save_file

SHARED = scratch_root()
PRED = SHARED / "predictions"
BASE = Path(os.environ.get("DAS6_STAGE", "outputs/rq2_das6"))
HEADS = Path(os.environ.get("CSRV2_HEADS", SHARED / "handoffs/selected-three-models-20261205"))
MATCHED_ROOT = Path(
    os.environ.get("MATCHED_ROOT", SHARED / "splade_adapter/E11-matched243k-20261216T185132Z")
)
OUT = Path("outputs/rq2_transfer")
REMOTE = das6_root() / "rq2_transfer18"
ORIG = REMOTE.parent / "csrv2_e11/selected-three-models-20261205"
MATCH = "linear_splade_matched"
KS = [2, 4, 8, 16, 32, 64]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export_final():
    path = MATCHED_ROOT / "trial-0/last.pth"
    digest = sha(path)
    assert digest == read(PRED / "E11/matched243k/eval_last_summary.json")["checkpoint_sha256"]
    assert digest == "b5562870df142863d5b89f494d4799ea21bb11edbd78092754ea52f49e3c2a6d"
    t = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert (t["epoch"], t["global_step"]) == (2194, 243456)
    assert set(t["state_dict"]) == {"projection.weight", "projection.bias"}
    weights = {k.removeprefix("projection."): v.contiguous() for k, v in t["state_dict"].items()}
    assert weights["weight"].shape == (10240, 2560) and weights["bias"].shape == (10240,)
    directory = OUT / MATCH
    directory.mkdir(exist_ok=True)
    target = directory / "head.safetensors"
    save_file(weights, target)
    loaded = load_file(target)
    for k, v in weights.items():
        assert v.dtype == torch.float32 and torch.equal(v, loaded[k]) and torch.isfinite(v).all()
    meta = dict(
        name="linear_splade",
        checkpoint_sha256=digest,
        epoch=t["epoch"],
        global_step=t["global_step"],
        inference_sha256=sha(target),
        similarity="dot_product",
        input_dim=2560,
        output_dim=10240,
        training_config=t["config"],
        selection="last",
        training_domain="MTEB",
    )
    (directory / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def patch(path, old, new):
    s = path.read_text()
    assert old in s, old
    path.write_text(s.replace(old, new))


def runner():
    shutil.copytree(BASE / "src", OUT / "src", dirs_exist_ok=True)
    for name in ["pyproject.toml", "uv.lock", "tools/env.sh", "tools/gpu.job"]:
        shutil.copyfile(BASE / name, OUT / name)
    for tool in (
        "jobs/das6/transfer_submit.sh",
        "jobs/das6/transfer_features.job",
        "scripts/rq2_das6/transfer_features.py",
    ):
        shutil.copyfile(tool, OUT / "tools" / Path(tool).name)
    patch(OUT / "tools/env.sh", "rq2_id18", "rq2_transfer18")
    perf = OUT / "src/csrv2_repro/performance"
    flash = perf / "flash_retrieve/__main__.py"
    for f in (perf / "benchmark.py", flash):
        patch(f, "rq2_in_domain", "rq2_transfer")
    f = perf / "rq2.py"
    s = f.read_text()
    f.write_text(s[: s.index("HEADS =")] + s[s.index("KS =") :])
    patch(f, "MS MARCO-only", "MTEB transfer")
    patch(f, "Unverified MS MARCO", "Unverified MTEB")
    patch(f, "HEADS[rep]", 'cfg["variant"], cfg["linear"]["epoch"], cfg["linear"]["sha256"]')
    patch(
        f,
        'meta["split_meta"]["train_queries"] != 497939',
        'meta["checkpoint_sha256"] != spec["checkpoint_sha256"] or cfg["training_domain"] != "MTEB"',
    )
    patch(f, 'KS + ([128] if cfg["representation"] == "linear_mrl" else [])', "KS")
    for f in [flash, perf / "benchmark.py", perf / "rq2.py"]:
        compile(f.read_bytes(), str(f), "exec")


def dump(cfg, path):
    lines = []

    def fields(d):
        lines.extend(f"{k} = {json.dumps(v)}" for k, v in d.items() if not isinstance(v, dict))

    fields(cfg)
    for k, v in cfg.items():
        if isinstance(v, dict):
            lines.append(f"[{k}]")
            fields(v)
    text = "\n".join(lines) + "\n"
    assert tomllib.loads(text) == cfg and "msmarco_train_linear" not in text
    assert "rq2_id18" not in json.dumps({k: v for k, v in cfg.items() if k != "reference_protocol"})
    path.write_text(text)


def stage():
    if (OUT / "receipts/jobs.tsv").exists():
        raise FileExistsError("Refusing to overwrite an existing submission")
    for d in ("tools", "receipts", "configs"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    runner()
    export_final()
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    hashes = []
    selected = tomllib.loads(Path("configs/three_models_expanded_k.toml").read_text())
    checkpoints = {m["name"]: m for m in selected["models"]}
    for variant, epoch in [
        ("linear_mrl", 40),
        ("csrv2_linear", 128),
        ("linear_splade", 128),
        (MATCH, 2194),
    ]:
        rep = "linear_splade" if variant == MATCH else variant
        local = OUT if variant == MATCH else HEADS
        folder = (REMOTE if variant == MATCH else ORIG) / variant
        metadata = local / variant / "metadata.json"
        m = read(metadata)
        assert (m["name"], m["epoch"]) == (rep, epoch)
        if variant != MATCH:
            if checkpoints[variant]["checkpoint_sha256"] != m["checkpoint_sha256"]:
                raise ValueError(f"{variant} checkpoint differs from the selected model")
            if m["epoch"] != checkpoints[variant]["epoch"]:
                raise ValueError(f"Unexpected selected epoch for {variant}")
        hashes.extend(
            [
                f"{m['inference_sha256']}  {folder}/head.safetensors",
                f"{sha(metadata)}  {folder}/metadata.json",
            ]
        )
        methods = ["gemm"] if rep == "linear_mrl" else ["spgemm", "gpusparse", "flash"]
        for suffix in ["quality"] + [f"{method}_b512" for method in methods]:
            task = f"{variant}_{suffix}"
            path = BASE / f"configs/{rep}_{suffix}.toml"
            c = tomllib.loads(path.read_text())
            assert c.pop("rq2_in_domain") and c["representation"] == rep and c["ks"] == KS
            assert (c["query_batch_size"], c["top_n"], c["dtype"]) == (512, 10, "float32")
            if suffix != "quality":
                assert (c["search_warmup"], c["search_rounds"]) == (100, 2000)
            if "allow_case_failures" in c:
                c["allow_case_failures"] = False
            c.update(
                variant=variant,
                training_domain="MTEB",
                rq2_transfer=True,
                source_commit=source,
                run_name="transfer18_" + task,
                codes_dir=str(REMOTE / "codes" / variant),
                reference_protocol=str(REMOTE.parent / "rq2_id18/configs" / path.name),
                reference_sha256=sha(path),
            )
            if "rankings_dir" in c:
                c["rankings_dir"] = str(REMOTE / "results/E7" / c["run_name"] / "rankings")
            if "index_root" in c:
                c["index_root"] = str(REMOTE / "indexes" / task)
            c["linear"] = dict(
                head_dir=str(folder),
                metadata=str(folder / "metadata.json"),
                metadata_sha256=sha(metadata),
                sha256=m["inference_sha256"],
                epoch=epoch,
                hidden_dim=m["output_dim"],
                checkpoint_sha256=m["checkpoint_sha256"],
            )
            dump(c, OUT / f"configs/{task}.toml")
        print(variant, epoch, m["inference_sha256"])
    assert len(list((OUT / "configs").glob("*.toml"))) == 14
    (OUT / "receipts/heads.sha256").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    stage()
