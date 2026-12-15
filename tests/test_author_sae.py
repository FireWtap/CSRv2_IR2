import copy
from collections import Counter

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import test_training_data
from test_sae_sampling import ToyDataset
from test_sae_train import Dataset, Sampler, assert_nested_equal
from csrv2_repro.author_sae import AuthorCSR, author_contrastive, author_loss
from csrv2_repro.sae_pilot import _model
from csrv2_repro.sae_sampling import RowFrequencySampler
from csrv2_repro.sae_train import prepare_schedule, train
from csrv2_repro.training_data import RetrievalTrainingDataset, collate_training_items
from csrv2_repro.training_monitor import TrainingMonitor
from csrv2_repro.upstream_sae import OriginalCSR, upstream_modules

artifact = test_training_data.artifact


@pytest.mark.parametrize("k", [2, 4])
def test_full_objective_values_gradients_and_counters_match_released_trainer(k):
    torch.set_num_threads(1)
    torch.manual_seed(12)
    model = AuthorCSR(n_inputs=5, n_latents=32, topk=k, auxk=8, dead_threshold=3).double()
    reference = OriginalCSR(32, k, 8, False, 5, 3).double()
    model.stats_last_nonzero.fill_(10)
    reference.load_state_dict(model.state_dict())
    # The only repair to the original model: don't corrupt autograd's saved
    # preactivation through x.data. Everything else remains its actual code.
    reference.auxk_mask_fn = lambda x: x * (reference.stats_last_nonzero > 3).to(x.dtype)
    x = F.normalize(torch.randn(7, 5, dtype=torch.float64), dim=1)
    labels = torch.tensor([0, 0, 1, 2, 2, 3, 4])
    mask = (labels[:, None] == labels[None, :]) & ~torch.eye(7, dtype=torch.bool)
    batch = dict(
        embeddings=x, positive_mask=mask, keys=[("task", "item", str(i)) for i in range(7)]
    )
    actual = author_loss(model, batch, k)
    _, _, z1, rec, aux = reference(x)
    _, _, _, rec4, _ = reference(x, topk=4 * k)
    upstream = upstream_modules()[1]
    auxloss = upstream.normalized_mse(
        aux, x - rec.detach() + reference.pre_bias.detach(), F.mse_loss
    )
    _, _, z2, _, _ = reference(x)
    expected = dict(
        reconstruction=F.mse_loss(rec, x),
        reconstruction_4k=F.mse_loss(rec4, x),
        auxiliary=auxloss,
        supervised=upstream.label_based_cl(z1, z2, labels),
    )
    expected["total"] = (
        expected["reconstruction"]
        + 0.125 * expected["reconstruction_4k"]
        + 0.1 * auxloss
        + expected["supervised"]
    )
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-12, atol=1e-12)
    actual["total"].backward()
    expected["total"].backward()
    for (n, a), (m, b) in zip(model.named_parameters(), reference.named_parameters()):
        assert n == m
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(
        model.stats_last_nonzero, reference.stats_last_nonzero, rtol=0, atol=0
    )


def test_singleton_identity_and_duplicate_rows_match_author_labels_and_scale_invariance():
    torch.manual_seed(9)
    first = torch.rand(6, 9, dtype=torch.float64, requires_grad=True)
    second = torch.rand(6, 9, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 2, 3, 4])
    keys = [("t", "item", str(i)) for i in labels.tolist()]
    empty = torch.zeros(6, 6, dtype=torch.bool)
    loss = author_contrastive(first, second, empty, keys)
    reference = upstream_modules()[1].label_based_cl(first, second, labels)
    torch.testing.assert_close(loss, reference, rtol=1e-12, atol=1e-12)
    for actual, expected in zip(
        torch.autograd.grad(loss, (first, second), retain_graph=True),
        torch.autograd.grad(reference, (first, second)),
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        assert actual[0].norm() > 0  # An unlabelled singleton gets instance discrimination.
    torch.testing.assert_close(
        author_contrastive(first * 20, second * 0.1, empty, keys), loss, rtol=1e-12, atol=1e-12
    )


def test_many_to_many_masks_do_not_merge_groups_transitively():
    items = [
        dict(
            key=("t", "d", str(i)), embedding=np.ones(3, dtype=np.float32), positive_query_groups=g
        )
        for i, g in enumerate([(("t", "a"),), (("t", "a"), ("t", "b")), (("t", "b"),), ()])
    ]
    batch = collate_training_items(items)
    assert batch["positive_mask"].tolist() == [
        [False, True, False, False],
        [True, False, True, False],
        [False, True, False, False],
        [False, False, False, False],
    ]
    z = torch.eye(4, dtype=torch.float64, requires_grad=True)
    value = author_contrastive(z, z, batch["positive_mask"], batch["keys"])
    # Identity-view similarity is exp(5), all other orthogonal pairs exp(0)=1.
    exp5 = torch.exp(torch.tensor(5.0, dtype=torch.float64))
    expected = -sum(torch.log((exp5 + 2 * n) / (exp5 + 6)) for n in [1, 2, 1, 0]) / 4
    torch.testing.assert_close(value, expected, rtol=1e-12, atol=1e-12)


def test_zero_variance_auxiliary_corner_has_finite_gradients():
    model = AuthorCSR(n_inputs=3, n_latents=16, topk=2, auxk=4, dead_threshold=3)
    batch = dict(
        embeddings=torch.ones(1, 3),
        keys=[("t", "d", "1")],
        positive_mask=torch.zeros(1, 1, dtype=torch.bool),
    )
    losses = author_loss(model, batch, 2)
    assert losses["auxiliary"] == 0
    losses["total"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_row_shuffle_preserves_duplicate_frequencies_tail_and_seed():
    sampler = RowFrequencySampler(ToyDataset(), batch_size=5, seed=1227)
    batches = list(sampler.batches(0))
    assert batches == list(sampler.batches(0))
    assert batches != list(sampler.batches(1))
    audit = sampler.audit(batches)
    assert audit["row_appearances"] == 16 and audit["batch_size_counts"] == {1: 1, 5: 3}
    assert Counter(i for b in batches for i in b.indices) == Counter(
        {i: int(n) for i, n in enumerate(sampler.expected_counts)}
    )
    # A frequent query need not force one batch per appearance anymore.
    sampler = RowFrequencySampler(ToyDataset(), batch_size=16)
    assert len(list(sampler.batches())) == 1
    assert sampler.audit(list(sampler.batches()))["batches_with_repeated_ids"] == 1
    with pytest.raises(ValueError, match="frequencies"):
        sampler.audit([])


def test_author_resume_is_exact_and_monitor_is_observational(tmp_path):
    torch.set_num_threads(1)
    cfg = dict(
        objective="author",
        seed=1227,
        epochs=2,
        embedding_dim=5,
        hidden_dim=16,
        auxk=4,
        initial_k=4,
        target_k=2,
        dead_threshold=3,
        lr=2e-5,
        weight_decay=1e-4,
        beta=0.1,
        gamma=1.0,
        log_every_steps=100,
        checkpoint_every_steps=3,
        checkpoint_every_seconds=600,
    )
    sampler = Sampler()
    schedule = prepare_schedule(sampler, 2)
    full = tmp_path / "full"
    interrupted = tmp_path / "interrupted"
    full.mkdir()
    interrupted.mkdir()
    visits = []
    train(cfg, Dataset(), sampler, schedule, full, {}, {}, device="cpu")
    train(
        cfg,
        Dataset(),
        sampler,
        schedule,
        interrupted,
        {},
        {},
        device="cpu",
        stop_after=2,
        monitor=lambda m, e, s, t: visits.append((e, s)),
    )
    train(cfg, Dataset(), sampler, schedule, interrupted, {}, {}, device="cpu", resume=True)
    a = torch.load(full / "checkpoint.pth", weights_only=True)
    b = torch.load(interrupted / "checkpoint.pth", weights_only=True)
    for key in ["state_dict", "optimizer", "cpu_rng_state"]:
        assert_nested_equal(a[key], b[key])
    assert visits == [(0, 0), (1, 2)]


def test_validation_monitor_never_enters_training_view_or_changes_model(artifact, tmp_path):
    data = RetrievalTrainingDataset(artifact[0])
    cfg = dict(
        dataset=str(artifact[0]),
        monitor_task="Official",
        embedding_dim=3,
        hidden_dim=16,
        target_k=2,
        initial_k=4,
        auxk=4,
        dead_threshold=3,
        objective="author",
    )
    before_queries = data.query_ids("Official")
    monitor = TrainingMonitor(data, cfg, tmp_path / "run")
    assert monitor.qids == ["val"] and data.query_ids("Official") == before_queries
    with pytest.raises(KeyError):
        data.query_vector("Official", "val")
    model = _model(cfg, 2, "cpu").train()
    before = copy.deepcopy(model.state_dict())
    rng = torch.get_rng_state()
    record = monitor(model, 0, 0, 10)
    assert model.training and record["partition"] == "official validation"
    assert_nested_equal(before, model.state_dict())
    torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
    assert record["queries"] == 1 and (tmp_path / "run/monitor/latest.json").exists()
