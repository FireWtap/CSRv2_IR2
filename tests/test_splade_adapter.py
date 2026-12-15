import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from csrv2_repro.splade_adapter import (
    SpladeAdapter,
    contrastive_loss,
    flops,
    prune,
    regularization_scale,
    sparse_loss,
)


def test_single_and_multiple_positive_loss_is_dot_cross_entropy():
    q = torch.tensor([[2.0, 0.0], [0.0, 3.0]], requires_grad=True)
    d = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]], requires_grad=True)
    for mask in [
        torch.tensor([[True, False, False], [False, True, False]]),
        torch.tensor([[True, False, True], [False, True, False]]),
    ]:
        expected = F.cross_entropy(q @ d.T, mask.float() / mask.sum(1, keepdim=True))
        torch.testing.assert_close(contrastive_loss(q, d, mask), expected)
    loss, (rank, rq, rd) = sparse_loss(q, d, mask, 0.1, 0.2)
    # Independent explicit batch means: query means=[1,1.5], doc means=[2/3,1].
    torch.testing.assert_close(rq, torch.tensor(3.25))
    torch.testing.assert_close(rd, torch.tensor(13 / 9))
    torch.testing.assert_close(loss, rank + 0.1 * 3.25 + 0.2 * 13 / 9)
    loss.backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(d.grad).all()
    with pytest.raises(ValueError, match="positive mask"):
        contrastive_loss(q, d, torch.zeros_like(mask))


def test_flops_gradient_and_quadratic_warmup():
    z = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    flops(z).backward()
    torch.testing.assert_close(z.grad, torch.tensor([[2.0, 3.0], [2.0, 3.0]]))
    assert [regularization_scale(s, 4) for s in [0, 2, 4, 5]] == [0, 0.25, 1, 1]


def test_projection_activation_pruning_preserves_coordinates_and_zero_vectors():
    model = SpladeAdapter(3, 4)
    with torch.no_grad():
        model.projection.weight.copy_(
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
        )
    x = torch.tensor([[1.0, 2.0, -3.0], [0.0, 0.0, 0.0]])
    expected = torch.tensor(
        [[np.log(2), np.log(3), 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32
    )
    torch.testing.assert_close(model(x), expected)
    z = model({"sentence_embedding": x}, max_active_dims=1)["sentence_embedding"]
    torch.testing.assert_close(
        z, torch.tensor([[0.0, np.log(3), 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    )
    assert torch.equal(prune(expected, 4), expected)
    assert torch.equal(prune(expected), expected)


def test_real_cached_search_uses_dot_not_cosine(tmp_path):
    from csrv2_repro.e3_missing_queries import file_sha256
    from csrv2_repro.e5_evaluate import score_protocols
    from csrv2_repro.splade_adapter_run import DotEncoder
    from mteb.evaluation.evaluators.RetrievalEvaluator import DenseRetrievalExactSearch

    model = SpladeAdapter(2, 2)
    with torch.no_grad():
        model.projection.weight.copy_(torch.eye(2))
    shards = []
    # After activation q=[1,0]; dot prefers [2,2], cosine prefers [1,0].
    for side, ids, post_activation in [
        ("query", ["q"], [[1.0, 0.0]]),
        ("document", ["positive", "negative"], [[2.0, 2.0], [1.0, 0.0]]),
    ]:
        path = tmp_path / f"{side}.npy"
        a = np.expm1(np.array(post_activation, dtype=np.float32))
        np.save(path, a)
        shards.append(
            dict(
                side=side,
                ids=ids,
                path=str(path),
                sha256=file_sha256(path),
                shape=list(a.shape),
                dtype="float32",
            )
        )
    task = dict(
        shards=shards,
        query_ids=["q"],
        heldout_ids=["q"],
        corpus_ids=["positive", "negative"],
        qrels={"q": {"positive": 1}},
        ignore_identical_ids=False,
    )
    encoder = DotEncoder(task, model, tmp_path / "stage", 2)
    encoder.k = None
    ranking = DenseRetrievalExactSearch(encoder, encode_kwargs={}).search(
        {d: d for d in task["corpus_ids"]}, {"q": "q"}, 100, "toy"
    )
    assert ranking["q"]["positive"] == pytest.approx(2.0)
    assert ranking["q"]["negative"] == pytest.approx(1.0)
    assert score_protocols(task, ranking)[0]["heldout"]["ndcg_at_10_x100"] == 100.0
    assert encoder.sparsity["natural"]["document"]["mean_nnz"] == 1.5


def test_validation_uses_pruning_not_prefix_and_excludes_identical_ids():
    from csrv2_repro.splade_adapter_run import SparseValidation

    model = SpladeAdapter(2, 2)
    with torch.no_grad():
        model.projection.weight.copy_(torch.eye(2))
    v = object.__new__(SparseValidation)
    v.tasks = {
        "task": dict(
            qids=["q"],
            dids=["q", "positive", "negative"],
            qrels={"q": {"positive": 1}},
            queries=torch.expm1(torch.tensor([[0.0, 1.0]])),
            docs=torch.expm1(torch.tensor([[0.0, 3.0], [2.0, 2.5], [0.0, 1.0]])),
            ignore_identical_ids=True,
        )
    }
    result = v.score(model, {"ks": [1, 2]})
    assert result["selection_score"] == 100.0
    assert result["sparsity"]["task"]["1"]["document"]["mean_nnz"] == 1.0


def test_selection_ignores_test_and_rejects_incomplete_or_changed_trial(tmp_path):
    from csrv2_repro.common import write_json
    from csrv2_repro.e3_missing_queries import file_sha256
    from csrv2_repro.splade_adapter_run import select, trial_config

    cfg = dict(lambdas=[0.001, 0.01], epochs=8, selection="validation")
    for trial in range(2):
        d = tmp_path / f"trial-{trial}"
        d.mkdir()
        for choice in ["best", "last"]:
            (d / f"{choice}.pth").write_bytes(b"checkpoint")
        write_json(
            d / "summary.json",
            dict(
                status="completed",
                config=trial_config(cfg, trial),
                completed_epochs=8,
                global_step=16,
                train_queries={"a": 4},
                validation_queries={"a": 2},
                identity={"data": "same"},
                provenance={
                    "source_sha256": {"source": "same"},
                    "validation_overrides_sha256": "same",
                },
                best_epoch=4,
                best_validation_score=12.0 - trial,
                checkpoint_sha256={c: file_sha256(d / f"{c}.pth") for c in ["best", "last"]},
                test_score=1000 if trial else 0,
            ),
        )
    assert select(cfg, tmp_path)["winner"] == 0
    path = tmp_path / "trial-1/summary.json"
    s = json.loads(path.read_text())
    s["completed_epochs"] = 7
    write_json(path, s)
    with pytest.raises(ValueError, match="incomplete"):
        select(cfg, tmp_path)
    s["completed_epochs"] = 8
    s["identity"] = {"data": "changed"}
    write_json(path, s)
    with pytest.raises(ValueError, match="identity mismatch"):
        select(cfg, tmp_path)


def test_training_checkpoint_roundtrip_on_cpu(tmp_path, monkeypatch):
    import csrv2_repro.splade_adapter_run as run
    from csrv2_repro.linear_mrl import batch_vectors as actual_batch_vectors

    class Data:
        tasks = ["task"]
        dataset_sha256 = "data"
        manifest_sha256 = "split"

        def document_ids(self, task):
            return ["0", "1", "2", "3"]

        def query_ids(self, task):
            return ["0", "1", "2", "3"]

        def judgments(self, task, q):
            return {q: 1}

        def query_vector(self, task, q):
            return np.eye(8, dtype=np.float32)[int(q)]

        def document_vector(self, task, d):
            return np.eye(8, dtype=np.float32)[int(d)]

        def positive_mask(self, qs, ds):
            return np.array([[q == d for _, d in ds] for _, q in qs], dtype=bool)

    v = object.__new__(run.SparseValidation)
    v.tasks = {
        "task": dict(
            qids=["v"],
            dids=["0", "1", "2", "3"],
            qrels={"v": {"0": 1}},
            queries=torch.eye(8)[:1],
            docs=torch.eye(8)[:4],
            ignore_identical_ids=False,
        )
    }
    monkeypatch.setattr(run, "StagedRetrievalTrainingDataset", lambda *a: Data())
    monkeypatch.setattr(run, "SparseValidation", lambda *a: v)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(
        run,
        "batch_vectors",
        lambda data, t, qs, ds, device: actual_batch_vectors(data, t, qs, ds, "cpu"),
    )
    config_path = tmp_path / "config.toml"
    config_path.write_text('exp_id = "test"\n')
    cfg = dict(
        embedding_dim=8,
        output_dim=16,
        ks=[2, 4],
        lambdas=[0.001],
        epochs=2,
        validate_every=1,
        regularization_warmup_steps=2,
        learning_rate=0.0005,
        weight_decay=0.0,
        batch_queries=2,
        seed=1227,
        dataset="synthetic",
        selection="validation",
        validation_overrides=str(config_path),
    )
    torch.manual_seed(1227)
    root = tmp_path / "run"
    d = root / "trial-0"
    run.train(run.trial_config(cfg, 0), d, tmp_path / "stage", config_path)
    s = json.loads((d / "summary.json").read_text())
    assert s["global_step"] == 4 and s["completed_epochs"] == 2
    final = torch.load(d / "last.pth", weights_only=True)
    initial = torch.load(d / "initial.pth", weights_only=True)
    assert final["epoch"] == 2 and final["global_step"] == 4
    assert not torch.equal(
        initial["state_dict"]["projection.weight"], final["state_dict"]["projection.weight"]
    )
    assert run.select(cfg, root)["winner"] == 0
