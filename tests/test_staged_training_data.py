import numpy as np
import pytest
import torch

import test_training_data
from csrv2_repro.sae_pilot import _loss, _model
from csrv2_repro.staged_training_data import StagedRetrievalTrainingDataset
from csrv2_repro.training_data import RetrievalTrainingDataset, collate_training_items
from csrv2_repro.upstream_sae import make_optimizer

artifact = test_training_data.artifact


def test_staging_preserves_vectors_labels_identity_and_optimizer_step(artifact, tmp_path):
    reference = RetrievalTrainingDataset(artifact[0])
    staged = StagedRetrievalTrainingDataset(artifact[0], tmp_path / "nvme")
    assert reference.dataset_sha256 == staged.dataset_sha256
    assert reference.manifest_sha256 == staged.manifest_sha256
    assert list(reference.positive_pairs()) == list(staged.positive_pairs())
    for i in range(len(reference)):
        a, b = reference[i], staged[i]
        np.testing.assert_array_equal(a.pop("embedding"), b.pop("embedding"))
        assert a == b
    for task in staged.tasks:
        with pytest.raises(KeyError):
            staged.query_vector(task, "test")
    assert all(str(array.filename).startswith(str(tmp_path / "nvme"))
               for array in staged._arrays.values())
    cfg = dict(embedding_dim=3, hidden_dim=16, auxk=4, dead_threshold=3,
               lr=2e-5, weight_decay=1e-4, beta=.1, gamma=1.)
    torch.set_num_threads(1)
    torch.manual_seed(7)
    first = _model(cfg, 2, "cpu")
    second = _model(cfg, 2, "cpu")
    second.load_state_dict(first.state_dict())
    for model, dataset in [(first, reference), (second, staged)]:
        batch = collate_training_items([dataset[i] for i in range(len(dataset))])
        opt = make_optimizer(model, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        opt.zero_grad()
        _loss(model, batch, 2, cfg)["total"].backward()
        opt.step()
    for key, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)
    # Continued local reads do not reopen the original shared embedding files.
    expected = [staged[i]["embedding"] for i in range(len(staged))]
    for original in staged._arrays:
        from pathlib import Path
        Path(original).unlink()
    reopened = StagedRetrievalTrainingDataset(artifact[0], tmp_path / "nvme")
    assert all(s["reused"] for s in reopened.staging)
    for i, vector in enumerate(expected):
        np.testing.assert_array_equal(reopened[i]["embedding"], vector)


def test_corrupt_local_copy_is_rejected(artifact, tmp_path):
    stage = tmp_path / "nvme"
    dataset = StagedRetrievalTrainingDataset(artifact[0], stage)
    from pathlib import Path
    Path(dataset.staging[0]["local"]).write_bytes(b"bad copy")
    with pytest.raises(ValueError, match="checksum mismatch"):
        StagedRetrievalTrainingDataset(artifact[0], stage)
