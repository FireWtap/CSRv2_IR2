"""migrate only checkpoint source identity after verified loader staging changes.

The training loop and every other previously hashed input must be unchanged.
Original checkpoint/schedule are backed up; model, optimizer, RNG and cursor are
checked bitwise after serialization. Run only with the trainer stopped.
"""

import argparse
import ast
import copy
import fcntl
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import torch

from csrv2_repro.common import REPO_ROOT, load_config, write_json
from csrv2_repro.sae_train import atomic_save, check_cursor


def training_ast(source):
    tree = ast.parse(source)
    tree.body = [node for node in tree.body
                 if not isinstance(node, (ast.Import, ast.ImportFrom))
                 and not (isinstance(node, ast.FunctionDef) and node.name == "main")]
    return ast.dump(tree, include_attributes=False)


def exact(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            exact(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            exact(a, b)
    else:
        assert left == right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    lock = (args.output / ".lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    checkpoint = args.output / "checkpoint.pth"
    schedule_path = args.output / "schedule.json"
    original = torch.load(checkpoint, map_location="cpu", weights_only=True)
    schedule = json.loads(schedule_path.read_text())
    assert original["identity"] == schedule["identity"]
    assert original["schedule"] == schedule["epochs"]
    cfg = load_config(args.config)
    assert original["config"] == schedule["config"] == cfg
    check_cursor(original["progress"], original["schedule"])
    previous_hashes = original["identity"]["source_sha256"]
    current_hashes = {name: hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest()
                      for name in previous_hashes}
    changed = {name for name in current_hashes if current_hashes[name] != previous_hashes[name]}
    assert changed == {"src/csrv2_repro/sae_train.py"}, f"Unexpected source changes: {changed}"
    previous_commit = original["provenance"]["git_commit"]
    old_source = subprocess.check_output(
        ["git", "show", f"{previous_commit}:src/csrv2_repro/sae_train.py"], cwd=REPO_ROOT)
    assert hashlib.sha256(old_source).hexdigest() == previous_hashes["src/csrv2_repro/sae_train.py"]
    assert training_ast(old_source) == training_ast(
        (REPO_ROOT / "src/csrv2_repro/sae_train.py").read_text())
    upstream = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT / "third_party/CSRv2"), "rev-parse", "HEAD"], text=True).strip()
    assert upstream == original["identity"]["upstream_commit"]
    added = "src/csrv2_repro/staged_training_data.py"
    assert added not in previous_hashes
    current_hashes[added] = hashlib.sha256((REPO_ROOT / added).read_bytes()).hexdigest()
    new_identity = {**original["identity"], "source_sha256": current_hashes}
    backup = args.output / "checkpoint.before-node-local.pth"
    schedule_backup = args.output / "schedule.before-node-local.json"
    if backup.exists() or schedule_backup.exists():
        raise FileExistsError("migration backup already exists; refusing to overwrite")
    shutil.copyfile(checkpoint, backup)
    shutil.copyfile(schedule_path, schedule_backup)
    with backup.open("rb") as stream:
        previous_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "decision": "staged-resume", "previous_git_commit": previous_commit,
        "migration_git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        "previous_checkpoint_sha256": previous_sha,
        "previous_identity": original["identity"], "new_identity": new_identity,
        "global_step": original["progress"]["global_step"],
        "training_functions_ast_identical": True,
        "all_other_previous_source_hashes_identical": True,
        "checkpoint_backup": str(backup), "schedule_backup": str(schedule_backup),
    }
    migrated = {**original, "identity": new_identity, "loader_migration": report}
    atomic_save(migrated, checkpoint)
    restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored.pop("loader_migration")
    restored["identity"] = copy.deepcopy(original["identity"])
    exact(original, restored)
    schedule.update({"identity": new_identity, "loader_migration": report})
    temporary = schedule_path.with_suffix(".tmp")
    write_json(temporary, schedule)
    temporary.replace(schedule_path)
    report["entire_checkpoint_except_identity_bitwise_equal"] = True
    with checkpoint.open("rb") as stream:
        report["migrated_checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(args.output / "loader_migration.json", report)
    print(f"Verified loader-only migration at step {report['global_step']}", flush=True)


if __name__ == "__main__":
    main()
