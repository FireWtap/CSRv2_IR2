"""CPU-only data, schedule and identity checks for prefix-controls; no optimizer updates."""
import json
from pathlib import Path

import torch

from csrv2_repro.common import load_config, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.linear_mrl import LinearMRL, batch_vectors, epoch_batches, mrl_loss, training_queries
from csrv2_repro.linear_mrl_run import Validation, evaluation_checkpoint, trial_config
from csrv2_repro.splits import digest
from csrv2_repro.training_data import RetrievalTrainingDataset


def main():
    torch.set_num_threads(4)
    base = load_config('configs/E10_linear_mrl.toml')
    data = RetrievalTrainingDataset(base['dataset'])
    pool = training_queries(data)
    validation = Validation(data, base)
    assert len(validation.tasks['NFCorpus']['qids']) == 324
    previous = json.loads(Path('results/E10/trial-5/summary.json').read_text())
    assert {t: len(q) for t,q in pool.items()} == previous['train_queries']
    assert dict(dataset_sha256=data.dataset_sha256, manifest_sha256=data.manifest_sha256) == previous['identity']
    index = json.loads(Path(base['evaluation_index']).read_text())
    assert index['sha256'] == digest({k:v for k,v in index.items() if k != 'sha256'})
    assert index['training_dataset_sha256'] == data.dataset_sha256
    assert index['manifest_sha256'] == data.manifest_sha256
    checked = {}
    for task in index['tasks'].values():
        assert not set(task['heldout_ids']) & set(task['training_overlap_ids'])
        for shard in task['shards']:
            path = shard['path']
            if path not in checked:
                checked[path] = file_sha256(Path(path))
            assert checked[path] == shard['sha256']
    source_root = Path(json.loads(Path('results/E10/submission.json').read_text())['root'])
    reference, checkpoint, saved = evaluation_checkpoint(base, source_root, 'last')
    assert reference['winner'] == 5 and saved['epoch'] == 128 and saved['global_step'] == 14208
    assert saved['identity'] == previous['identity']
    assert all(torch.isfinite(w).all() for w in saved['state_dict'].values())
    def schedule(cfg):
        hashes, steps, queries = [], 0, 0
        for epoch in range(cfg['epochs']):
            plan = epoch_batches(pool, cfg['batch_queries'], cfg['seed'], epoch)
            assert len(plan) == 111
            assert sum(len(q) for _,q,_ in plan) == 13751
            hashes.append(digest(plan))
            steps += len(plan)
            queries += sum(len(q) for _,q,_ in plan)
        return dict(sha256=digest(hashes), steps=steps, query_appearances=queries)
    baseline_schedule = schedule(base)
    records = []
    for k in [2,4]:
        path = f'configs/E10_single_k{k}.toml'
        cfg = load_config(path)
        effective = trial_config(cfg, 0)
        comparator = trial_config(base, 5)
        ignored = {'run_name','dimensions','learning_rates','temperatures','trial'}
        assert {a:b for a,b in effective.items() if a not in ignored} == {a:b for a,b in comparator.items() if a not in ignored}
        assert cfg['dimensions'] == [k]
        plan = schedule(cfg)
        assert plan == baseline_schedule
        task, qids, dids = epoch_batches(pool, cfg['batch_queries'], cfg['seed'], 0)[0]
        q,d,mask = batch_vectors(data, task, qids, dids, 'cpu')
        torch.manual_seed(cfg['seed'])
        model = LinearMRL(cfg['embedding_dim'])
        loss = mrl_loss(model(q),model(d),mask,[k],.2)
        loss.backward()
        grad = model.projection.weight.grad
        assert torch.isfinite(loss) and torch.isfinite(grad).all()
        assert grad[:k].abs().sum() > 0 and not grad[k:].count_nonzero()
        records.append(dict(config=path, config_sha256=file_sha256(Path(path)),
            config_matches_selected_joint_except_prefix_and_run_metadata=True,
            schedule=plan, first_batch_task=task, first_batch_loss=float(loss.detach()),
            finite_active_prefix_gradient=True, zero_inactive_prefix_gradient=True))
        print(f'k{k}: data, all128 schedules and real-batch gradient pass',flush=True)
    files = ['src/csrv2_repro/linear_mrl.py','src/csrv2_repro/linear_mrl_run.py',
        'src/csrv2_repro/linear_mrl_controls.py','src/csrv2_repro/training_data.py',
        'src/csrv2_repro/staged_training_data.py','jobs/snellius/E10_single_prefix.job',
        'tests/test_linear_mrl.py','scripts/preflight_e10_controls.py','uv.lock']
    write_json(Path('results/E10/single_prefix/preflight.json'),dict(
        decision='prefix-controls', dataset_sha256=data.dataset_sha256,manifest_sha256=data.manifest_sha256,
        evaluation_index_sha256=index['sha256'], evaluation_shards_verified=len(checked),
        train_queries={t:len(q) for t,q in pool.items()},validation_queries={'NFCorpus':324},
        source_sha256={p:file_sha256(Path(p)) for p in files}, controls=records,
        joint_final_checkpoint=str(checkpoint),joint_final_checkpoint_sha256=reference['checkpoint_sha256'],
        joint_final_epoch=128,joint_final_global_step=14208,optimizer_updates=0,
        primary='fixed final128 matching k for joint and controls',
        secondary='single-prefix native-validation best; separate from joint all-prefix selection',
        time_limits={'train_and_two_evaluations':'00:39:00','joint_final_evaluation':'00:31:00'}))


if __name__ == '__main__':
    main()
