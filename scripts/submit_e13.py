"""Submit once per phase and family, retaining exact SLURM dependencies."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from csrv2_repro.common import load_config, write_json
from csrv2_repro.e13_data import CONFIG, METHODS, digest

# Independent shards with no duplicated tasks. Limits are minutes.
SHARDS = {
    "classification": [("0,1,2,3,4,5,6,9", 110), ("7", 230), ("8", 100)],
    "clustering": [("0,2,3,5,6", 100), ("1", 260), ("4", 145), ("7", 180)],
    "sts": [("0,1,2,3,4,5,6,7,8,9", 75)],
    "pair_classification": [("0,1", 55)],
    "reranking": [("0", 220), ("1,2", 85)],
}
# Includes evaluation of each fixed-final model and staging.
TRAIN = {
    "classification": (155, 145, 145),
    "clustering": (235, 195, 205),
    "sts": (45, 40, 40),
    "pair_classification": (65, 40, 40),
    "reranking": (205, 55, 55),
}


def submit(family, phase, dry):
    root = Path(os.environ["E13"])
    cfg = load_config(CONFIG)
    audit = json.loads(Path("results/E13/splits.json").read_bytes())["families"][family]
    h = digest(root / "data" / family / "manifest.json")
    if h != audit["manifest_sha256"] or audit["train_test_intersection"] != 0:
        raise ValueError(f"{family} split does not match audit")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    upstream = subprocess.check_output(
        ["git", "rev-parse", "HEAD:third_party/CSRv2"], text=True
    ).strip()
    subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            commit,
            "--",
            "src",
            "configs",
            "jobs",
            "third_party",
            "uv.lock",
            "pyproject.toml",
        ],
        check=True,
    )
    records = Path("results/E13") / family
    path = records / (phase + ".json")
    deps = []
    if phase == "train":
        enc = json.loads((records / "encode.json").read_bytes())
        if enc["manifest_sha256"] != h or len(enc["jobs"]) != len(SHARDS[family]):
            raise ValueError("incomplete or incompatible encoding stage")
        deps = [j["id"] for j in enc["jobs"]]
        plan = list(zip(METHODS, TRAIN[family], strict=True))
    else:
        plan = SHARDS[family]
        if sorted(int(i) for shard, _ in plan for i in shard.split(",")) != list(
            range(len(cfg["tasks"][family]))
        ):
            raise ValueError("bad shard coverage")
    record = dict(
        git_commit=commit,
        upstream_commit=upstream,
        config=CONFIG,
        config_sha256=digest(CONFIG),
        family=family,
        phase=phase,
        manifest_sha256=h,
        afterok=deps,
        jobs=[],
    )
    if not dry:
        if path.exists():
            raise FileExistsError(path)
        write_json(path, record)
    for i, (target, minutes) in enumerate(plan):
        args = [
            "sbatch",
            "--parsable",
            "--export=ALL",
            f"--job-name=E13-{phase[0]}-{family[:5]}-{i}",
            f"--time={minutes}",
        ]
        if dry:
            args.append("--test-only")
        if deps:
            args.extend(["--kill-on-invalid-dep=yes", "--dependency=afterok:" + ":".join(deps)])
        args.extend(["jobs/snellius/E13.job", commit, phase, family, h, target])
        jobid = subprocess.check_output(args, text=True).strip().split(";")[0]
        print(family, phase, target, jobid, flush=True)
        if not dry:
            if not jobid.isdecimal():
                raise RuntimeError(jobid)
            record["jobs"].append(dict(id=jobid, target=target, minutes=minutes))
            write_json(path, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["encode", "train"])
    p.add_argument("families", nargs="+", choices=list(SHARDS))
    p.add_argument("--dry", action="store_true")
    args = p.parse_args()
    for family in args.families:
        submit(family, args.phase, args.dry)
