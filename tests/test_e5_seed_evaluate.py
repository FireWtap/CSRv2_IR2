import copy
import json

import pytest
import torch

from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.e5_seed_evaluate import bind_completed_training
from csrv2_repro.splits import digest


@pytest.fixture
def completed(tmp_path):
    train = tmp_path / "training"
    train.mkdir()
    config = dict(seed=1228, run_name="seed1228", epochs=2, dataset="dataset.json",
                  evaluation_k=[2, 4])
    progress = dict(sampler_epoch=2, next_batch=0, global_step=4,
                    completed_epochs=[dict(steps=2), dict(steps=2)])
    identity = dict(dataset_sha256="data", manifest_sha256="splits")
    checkpoint = dict(config=config, progress=progress, identity=identity)
    torch.save(checkpoint, train / "checkpoint.pth")
    summary = dict(status="complete", provenance=dict(config=config), progress=progress,
                   identity=identity, checkpoint_sha256=file_sha256(train / "checkpoint.pth"))
    (train / "summary.json").write_text(json.dumps(summary))
    index = dict(config=dict(training_dataset="dataset.json", ks=[2, 4],
                             run_name="seed1227", checkpoint="old", checkpoint_sha256="old"),
                 training_dataset_sha256="data", manifest_sha256="splits",
                 tasks={"task": dict(query_ids=["q"], heldout_ids=["q"],
                                     qrels={"q": {"d": 2}}, shards=[{"path": "cache"}])})
    index["sha256"] = digest(index)
    template = tmp_path / "template.json"
    template.write_text(json.dumps(index))
    return config, train, template, tmp_path / "binding"


def test_binds_only_model_identity_preserving_audited_inputs(completed):
    cfg, train, template, out = completed
    before = template.read_bytes()
    original = json.loads(before)
    bound, path = bind_completed_training(cfg, train, template, out)
    after = json.loads(path.read_text())
    assert template.read_bytes() == before
    assert after["tasks"] == original["tasks"]
    assert bound["checkpoint"] == str(train / "checkpoint.pth")
    assert bound["checkpoint_sha256"] == file_sha256(train / "checkpoint.pth")
    assert after["sha256"] == digest({k: v for k, v in after.items() if k != "sha256"})
    assert {k for k in bound if bound[k] != original["config"][k]} == {
        "run_name", "checkpoint", "checkpoint_sha256",
    }


@pytest.mark.parametrize("failure", ["incomplete", "seed", "cursor", "checkpoint", "index", "split"])
def test_rejects_wrong_or_incomplete_training_before_binding(completed, failure):
    cfg, train, template, out = completed
    cfg = copy.deepcopy(cfg)
    summary_path = train / "summary.json"
    summary = json.loads(summary_path.read_text())
    if failure == "incomplete":
        summary["status"] = "interrupted"
    elif failure == "seed":
        cfg["seed"] = 1229
    elif failure == "cursor":
        summary["progress"]["next_batch"] = 1
    elif failure == "checkpoint":
        with (train / "checkpoint.pth").open("ab") as f:
            f.write(b"corruption")
    else:
        index = json.loads(template.read_text())
        index["manifest_sha256"] = "different"
        if failure == "split":
            index["sha256"] = digest({k: v for k, v in index.items() if k != "sha256"})
        template.write_text(json.dumps(index))
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError):
        bind_completed_training(cfg, train, template, out)
    assert not out.exists()
