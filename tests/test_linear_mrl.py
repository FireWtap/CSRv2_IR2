import pytest
import torch
from torch.nn import functional as F

from csrv2_repro.linear_mrl import LinearMRL, epoch_batches, mrl_loss


def test_identity_and_inference_prefix():
    model = LinearMRL(8)
    x = torch.randn(4, 8)
    torch.testing.assert_close(model(x), x)
    z = model({'sentence_embedding': x}, max_active_dims=2)['sentence_embedding']
    torch.testing.assert_close(z[:, :2], x[:, :2])
    assert not z[:, 2:].count_nonzero()


def test_single_positive_reduces_to_cross_entropy_and_prefix_gradient():
    q, d = torch.randn(3, 6, requires_grad=True), torch.randn(3, 6, requires_grad=True)
    mask = torch.eye(3, dtype=torch.bool)
    loss = mrl_loss(q, d, mask, [2, 4], 0.2)
    expected = sum(F.cross_entropy(F.normalize(q[:, :k], dim=1) @
                   F.normalize(d[:, :k], dim=1).T / 0.2, torch.arange(3))
                   for k in [2, 4]) / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert q.grad[:, :4].abs().sum() > 0
    assert not q.grad[:, 4:].count_nonzero()
    assert torch.isfinite(d.grad).all()


def test_multi_positive_is_uniform_target_and_missing_positive_fails():
    q, d = torch.randn(2, 4), torch.randn(3, 4)
    mask = torch.tensor([[True, True, False], [False, True, False]])
    logits = F.normalize(q, dim=1) @ F.normalize(d, dim=1).T / 0.05
    expected = F.cross_entropy(logits, mask.float() / mask.sum(1, keepdim=True))
    torch.testing.assert_close(mrl_loss(q, d, mask, [4], 0.05), expected)
    mask[1] = False
    with pytest.raises(ValueError, match='every query'):
        mrl_loss(q, d, mask, [4], 0.05)


def test_batches_repeatable_unique_documents_and_complete_queries():
    pool = {'task': {str(i): (str(i), str((i + 1) % 9)) for i in range(9)}}
    batches = epoch_batches(pool, 4, 1227, 0)
    assert batches == epoch_batches(pool, 4, 1227, 0)
    assert sorted(q for _, qs, _ in batches for q in qs) == sorted(pool['task'])
    assert all(len(ds) == len(set(ds)) and len(qs) > 1 for _, qs, ds in batches)


def test_validation_uses_full_corpus_and_excludes_identical_ids(tmp_path):
    from csrv2_repro.linear_mrl_run import Validation
    validation = object.__new__(Validation)
    validation.tasks = {'FiQA2018': dict(
        qids=['q'], dids=['q', 'positive', 'negative'], qrels={'q': {'positive': 1}},
        queries=torch.tensor([[1., 0.]]),
        docs=torch.tensor([[1., 0.], [0.9, 0.1], [-1., 0.]]),
        ignore_identical_ids=True)}
    score = validation.score(LinearMRL(2), [2])
    assert score['selection_score'] == 100.0
    from csrv2_repro.linear_mrl_run import save_checkpoint
    save_checkpoint(tmp_path / 'best.pth', {'validation': score})
    assert torch.load(tmp_path / 'best.pth', weights_only=True)['validation'] == score


def test_selection_requires_complete_search_and_uses_validation_only(tmp_path):
    import json
    import hashlib
    from csrv2_repro.linear_mrl_run import select, trial_config
    cfg = dict(learning_rates=[0.01, 0.02], temperatures=[0.2], epochs=8,
               selection='validation')
    for trial, score in enumerate([12., 10.]):
        directory = tmp_path / f'trial-{trial}'
        directory.mkdir()
        checkpoint = b'checkpoint'
        (directory / 'best.pth').write_bytes(checkpoint)
        (directory / 'summary.json').write_text(json.dumps(dict(
            status='completed', config=trial_config(cfg, trial), completed_epochs=8,
            checkpoint_sha256=hashlib.sha256(checkpoint).hexdigest(),
            best_validation_score=score, best_epoch=8, identity={'data': 'same'},
            provenance={'source_sha256': {'source': 'same'}},
            test_score=1e6 if trial == 1 else 0)))
    record, _ = select(cfg, tmp_path)
    assert record['winner'] == 0
    (tmp_path / 'trial-1/best.pth').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='checksum'):
        select(cfg, tmp_path)


def test_cached_evaluator_projects_prefix_and_scores_identity(tmp_path):
    import numpy as np
    from csrv2_repro.e3_missing_queries import file_sha256
    from csrv2_repro.e5_evaluate import IndexedHeadEncoder, score_protocols
    from mteb.evaluation.evaluators.RetrievalEvaluator import DenseRetrievalExactSearch
    shards = []
    for side, ids, values in [
        ('query', ['q1', 'q2'], [[1., 0., 9.], [0., 1., 9.]]),
        ('document', ['d2', 'd1'], [[0., 1., -9.], [1., 0., -9.]])]:
        path = tmp_path / f'{side}.npy'
        array = np.array(values, dtype=np.float32)
        np.save(path, array)
        shards.append(dict(side=side, ids=ids, path=str(path), sha256=file_sha256(path),
                           shape=list(array.shape), dtype='float32'))
    task = dict(shards=shards, query_ids=['q1', 'q2'], heldout_ids=['q2'],
                corpus_ids=['d2', 'd1'], qrels={'q1': {'d1': 1}, 'q2': {'d2': 1}},
                ignore_identical_ids=False)
    encoder = IndexedHeadEncoder(task, LinearMRL(3), tmp_path / 'stage', 2)
    encoder.k = 2
    ranking = DenseRetrievalExactSearch(encoder, encode_kwargs={}).search(
        {d: d for d in task['corpus_ids']}, {q: q for q in task['query_ids']}, 100, 'toy')
    scores, _ = score_protocols(task, ranking)
    assert scores['full_test']['ndcg_at_10_x100'] == 100
    assert scores['heldout']['ndcg_at_10_x100'] == 100


@pytest.mark.parametrize('k', [2, 4])
def test_single_prefix_adam_changes_only_active_projection_rows(k):
    torch.manual_seed(1227)
    model = LinearMRL(8)
    before = model.projection.weight.detach().clone()
    q, d = torch.randn(5, 8), torch.randn(5, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=0.)
    loss = mrl_loss(model(q), model(d), torch.eye(5, dtype=torch.bool), [k], .2)
    expected = F.cross_entropy(F.normalize(model(q)[:, :k], dim=1) @
        F.normalize(model(d)[:, :k], dim=1).T / .2, torch.arange(5))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(model.projection.weight.grad).all()
    optimizer.step()
    assert not torch.equal(model.projection.weight[:k], before[:k])
    assert torch.equal(model.projection.weight[k:], before[k:])


def test_fixed_final_checkpoint_cannot_silently_be_validation_best(tmp_path):
    from csrv2_repro.common import write_json
    from csrv2_repro.e3_missing_queries import file_sha256
    from csrv2_repro.linear_mrl_run import evaluation_checkpoint, trial_config
    cfg = dict(learning_rates=[5e-4], temperatures=[.2], epochs=128, selection='validation')
    root = tmp_path / 'trial-0'
    root.mkdir()
    provenance = {'source_sha256': {'source': 'fixed'}}
    common = dict(config=trial_config(cfg, 0), identity={'dataset': 'same'}, provenance=provenance)
    torch.save(dict(**common, epoch=40, global_step=4440), root / 'best.pth')
    torch.save(dict(**common, epoch=128, global_step=14208), root / 'last.pth')
    write_json(root / 'summary.json', dict(**common, status='completed', completed_epochs=128,
        global_step=14208, best_epoch=40, best_validation_score=2.,
        checkpoint_sha256=file_sha256(root / 'best.pth')))
    best, _, _ = evaluation_checkpoint(cfg, tmp_path)
    final, _, _ = evaluation_checkpoint(cfg, tmp_path, 'last')
    assert best['checkpoint_epoch'] == 40 and final['checkpoint_epoch'] == 128
    torch.save(dict(**common, epoch=40, global_step=4440), root / 'last.pth')
    with pytest.raises(ValueError, match='metadata mismatch'):
        evaluation_checkpoint(cfg, tmp_path, 'last')
