"""Verify E10 artifacts and collect small provenance/metric records (no training)."""
import json
import math
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytrec_eval
import torch

from csrv2_repro.common import load_config, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.linear_mrl import LinearMRL
from csrv2_repro.linear_mrl_run import select, trial_config
from csrv2_repro.splits import digest


def read(path):
    return json.loads(Path(path).read_text())


def main():
    cfg = load_config('configs/E10_linear_mrl.toml')
    submission = read('results/E10/submission.json')
    root = Path(submission['root'])
    out = Path('results/E10')
    torch.set_num_threads(8)
    trials = []
    for i in range(6):
        run = root / f'trial-{i}'
        s = read(run / 'summary.json')
        assert s['config'] == trial_config(cfg, i)
        assert s['status'] == 'completed' and s['completed_epochs'] == 128
        assert s['global_step'] == 14208 and len(s['history']) == 128
        assert all(math.isfinite(h['loss']) and h['steps'] == 111 for h in s['history'])
        for path, sha in s['provenance']['source_sha256'].items():
            assert file_sha256(Path(path)) == sha, path
        assert s['provenance']['slurm_job_id'] == submission['trials'][i]['job_id']
        assert s['provenance']['reviewed_source_commit'] == submission['reviewed_commit']
        validation = [read(p) for p in sorted((run / 'validation').glob('epoch-*.json'))]
        assert [v['epoch'] for v in validation] == list(range(0, 129, 8))
        for v in validation:
            expected = np.mean([x for t in v['per_task'].values() for x in t.values()])
            assert math.isclose(expected, v['selection_score'], abs_tol=1e-12)
        best = max(validation, key=lambda v: v['selection_score'])
        assert best['epoch'] == s['best_epoch']
        assert best['selection_score'] == s['best_validation_score']
        assert file_sha256(run / 'best.pth') == s['checkpoint_sha256']
        saved = torch.load(run / 'best.pth', map_location='cpu', weights_only=True)
        assert saved['config'] == s['config'] and saved['identity'] == s['identity']
        assert saved['validation'] == best and saved['epoch'] == s['best_epoch']
        assert all(torch.isfinite(v).all() for v in saved['state_dict'].values())
        target = out / f'trial-{i}'
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run / 'summary.json', target / 'summary.json')
        write_json(target / 'validation_history.json', validation)
        trials.append(dict(trial=i, job_id=submission['trials'][i]['job_id'], lr=s['config']['lr'],
            temperature=s['config']['temperature'], selected_epoch=s['best_epoch'],
            validation_score=s['best_validation_score'], first_loss=s['history'][0]['loss'],
            final_loss=s['history'][-1]['loss'], elapsed_seconds=s['elapsed_seconds']))

    selection, checkpoint = select(cfg, root)
    assert selection == read(root / 'evaluation/selection.json')
    summary = read(root / 'evaluation/summary.json')
    index = read(cfg['evaluation_index'])
    assert index['sha256'] == digest({k: v for k, v in index.items() if k != 'sha256'})
    assert summary['index_sha256'] == index['sha256']
    assert summary['status'] == 'completed' and summary['selected_trial'] == selection['winner']
    assert summary['checkpoint_sha256'] == file_sha256(checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert saved['epoch'] == summary['selected_epoch']
    assert saved['provenance'] == summary['training_provenance']
    assert saved['identity']['dataset_sha256'] == index['training_dataset_sha256']
    assert saved['identity']['manifest_sha256'] == index['manifest_sha256']
    assert summary['provenance']['slurm_job_id'] == submission['selection_evaluation']['job_id']
    hashes = []
    for name, task in index['tasks'].items():
        assert not (set(task['heldout_ids']) & set(task['training_overlap_ids']))
        corpus = set(task['corpus_ids'])
        for k in cfg['dimensions']:
            path = root / 'evaluation/predictions' / f'{name}-k{k}.json'
            ranking = read(path)
            assert set(ranking) == set(task['query_ids'])
            assert all(set(ds) <= corpus and all(math.isfinite(v) for v in ds.values()) for ds in ranking.values())
            if task['ignore_identical_ids']:
                assert all(q not in ds for q, ds in ranking.items())
            values = pytrec_eval.RelevanceEvaluator(task['qrels'], {'ndcg_cut.10'}).evaluate(ranking)
            per_query = read(root / 'evaluation/per_query' / f'{name}-k{k}.json')
            assert set(values) == set(per_query) == set(task['query_ids'])
            assert all(math.isclose(v['ndcg_cut_10'], per_query[q], abs_tol=1e-12) for q, v in values.items())
            for protocol, ids in [('full_test', task['query_ids']), ('heldout', task['heldout_ids'])]:
                recomputed = 100 * sum(values[q]['ndcg_cut_10'] for q in ids) / len(ids)
                actual = summary['per_task'][name]['per_k'][str(k)][protocol]
                assert actual['queries'] == len(ids)
                assert math.isclose(recomputed, actual['ndcg_at_10_x100'], abs_tol=1e-10)
            hashes.append(dict(task=name, k=k, sha256=file_sha256(path)))
    for k in cfg['dimensions']:
        for protocol in ['full_test', 'heldout']:
            recomputed = np.mean([t['per_k'][str(k)][protocol]['ndcg_at_10_x100'] for t in summary['per_task'].values()])
            assert math.isclose(recomputed, summary['per_k'][str(k)][protocol], abs_tol=1e-12)
    # Direct CPU prefix check against saved retrieval on one complete small task.
    model = LinearMRL(cfg['embedding_dim'])
    model.load_state_dict(saved['state_dict'])
    model.eval()
    task = index['tasks']['SciFact']
    vectors = {}
    for side in ['query', 'document']:
        parts = [s for s in task['shards'] if s['side'] == side]
        for part in parts:
            assert file_sha256(Path(part['path'])) == part['sha256']
        vectors[side] = torch.from_numpy(np.concatenate([np.load(s['path']) for s in parts]))
    with torch.no_grad():
        q, d = model(vectors['query']), model(vectors['document'])
        for k in [2, 4]:
            sim = torch.nn.functional.normalize(q[:, :k], dim=1) @ torch.nn.functional.normalize(d[:, :k], dim=1).T
            ranking = read(root / 'evaluation/predictions' / f'SciFact-k{k}.json')
            doc_rows = {did: j for j, did in enumerate(task['corpus_ids'])}
            error = max(abs(sim[i, doc_rows[did]].item() - score) for i, qid in enumerate(task['query_ids']) for did, score in ranking[qid].items())
            assert error < 1e-5, error
    (out / 'evaluation').mkdir(exist_ok=True)
    for file in ['summary.json', 'selection.json']:
        shutil.copy2(root / 'evaluation' / file, out / 'evaluation' / file)
    csr = read('results/E5/wd0_recipe/selected_reproduction.json')
    comparison = [dict(k=r['k'], mrl_full=summary['per_k'][str(r['k'])]['full_test'],
        mrl_heldout=summary['per_k'][str(r['k'])]['heldout'], csr_full=r['full_test'],
        csr_heldout=r['heldout']) for r in csr['rows']]
    verification = dict(verified_at_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint_sha256=summary['checkpoint_sha256'], index_sha256=index['sha256'],
        validation_selection_verified=True, six_trial_checkpoint_identities_verified=True,
        rankings_rescored=40, task_protocol_scores_verified=80, macros_verified=10,
        scifact_cpu_prefix_scores_match_saved_gpu_scores_at_k2_k4=True, rankings=hashes)
    write_json(out / 'evaluation/verification.json', verification)
    write_json(out / 'comparison.json', dict(trials=trials, selection=selection['winner'],
        selected_epoch=summary['selected_epoch'], rows=comparison,
        limitation='NFCorpus-only validation; different training, tuning and checkpoint-selection budgets from CSRv2.'))
    accounting = subprocess.check_output(['sacct', '-j', ','.join([t['job_id'] for t in submission['trials']] +
        [submission['selection_evaluation']['job_id']]), '--format=JobID,State,ExitCode,Elapsed,End', '-n', '-P'], text=True)
    write_json(out / 'accounting.json', dict(columns=['JobID','State','ExitCode','Elapsed','End'],
        timezone='Europe/Amsterdam', rows=[line.split('|') for line in accounting.splitlines() if line]))
    print(json.dumps(dict(trials=trials, comparison=comparison, verified=True), indent=2))


if __name__ == '__main__':
    main()
