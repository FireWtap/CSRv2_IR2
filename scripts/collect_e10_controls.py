"""Verify checkpoints and independently rescore every saved ranking."""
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
from csrv2_repro.linear_mrl_run import evaluation_checkpoint, trial_config
from csrv2_repro.splits import digest


def read(path):
    return json.loads(Path(path).read_text())


def main():
    torch.set_num_threads(4)
    out = Path('results/E10/single_prefix')
    submission = read(out / 'submission.json')
    preflight = read(out / 'preflight.json')
    original = read('results/E10/submission.json')
    index = read(load_config('configs/E10_linear_mrl.toml')['evaluation_index'])
    assert index['sha256'] == preflight['evaluation_index_sha256']
    assert index['sha256'] == digest({k:v for k,v in index.items() if k != 'sha256'})
    summaries, trainings, ranking_hashes = {}, {}, []
    for job in submission['jobs']:
        name, root = job['name'], Path(job['root'])
        cfg = load_config(job['config'])
        assert file_sha256(Path(job['config'])) == job['config_sha256']
        source = Path(original['root']) if name == 'joint-final' else root
        target = out / name
        target.mkdir(exist_ok=True)
        if name != 'joint-final':
            train = read(root / 'trial-0/summary.json')
            assert train['status'] == 'completed' and train['config'] == trial_config(cfg, 0)
            assert train['completed_epochs'] == 128 and train['global_step'] == 14208
            assert train['identity'] == {k:preflight[k] for k in ['dataset_sha256','manifest_sha256']}
            assert train['provenance']['slurm_job_id'] == job['job_id']
            assert train['provenance']['reviewed_source_commit'] == submission['reviewed_commit']
            for path, sha in train['provenance']['source_sha256'].items():
                assert file_sha256(Path(path)) == sha, path
            history = train['history']
            assert [h['epoch'] for h in history] == list(range(1,129))
            assert all(h['queries']==13751 and h['steps']==111 and math.isfinite(h['loss']) for h in history)
            vals = [read(p) for p in sorted((root / 'trial-0/validation').glob('epoch-*.json'))]
            assert [v['epoch'] for v in vals] == list(range(0,129,8))
            k = cfg['dimensions'][0]
            assert all(v['selection_score'] == v['per_task']['NFCorpus'][str(k)] for v in vals)
            best = max(vals,key=lambda v:v['selection_score'])
            assert best['epoch']==train['best_epoch'] and best['selection_score']==train['best_validation_score']
            write_json(target / 'training_summary.json',train)
            write_json(target / 'validation_history.json',vals)
            trainings[name] = dict(first_loss=history[0]['loss'],final_loss=history[-1]['loss'],
                best_epoch=train['best_epoch'],best_validation_score=train['best_validation_score'],
                initial_validation=vals[0]['selection_score'],final_validation=vals[-1]['selection_score'])
        summaries[name] = {}
        for suffix, choice in [('final','last')] + ([] if name=='joint-final' else [('best','best')]):
            folder = root / f'evaluation_{suffix}'
            s = read(folder / 'summary.json')
            selection, checkpoint, saved = evaluation_checkpoint(cfg,source,choice)
            assert selection == read(folder / 'selection.json')
            assert s['status']=='completed' and s['checkpoint_choice']==choice
            assert s['checkpoint_sha256']==file_sha256(checkpoint)
            assert s['selected_epoch']==saved['epoch'] and s['training_provenance']==saved['provenance']
            assert s['provenance']['slurm_job_id']==job['job_id']
            assert s['index_sha256']==index['sha256'] and s['manifest_sha256']==index['manifest_sha256']
            assert saved['identity']['dataset_sha256']==index['training_dataset_sha256']
            assert all(torch.isfinite(w).all() for w in saved['state_dict'].values())
            if name!='joint-final':
                weight=saved['state_dict']['projection.weight']
                k=cfg['dimensions'][0]
                assert torch.equal(weight[k:],torch.eye(cfg['embedding_dim'])[k:])
                if choice=='last':
                    assert saved['global_step']==14208
                    for state in saved['optimizer']['state'].values():
                        assert float(state['step'])==14208
                        assert torch.isfinite(state['exp_avg']).all() and torch.isfinite(state['exp_avg_sq']).all()
            elif choice=='last':
                assert s['checkpoint_sha256']==preflight['joint_final_checkpoint_sha256']
            ks=[2,4] if name=='joint-final' else cfg['dimensions']
            assert s['evaluation_dimensions']==ks and set(s['per_task'])==set(index['tasks'])
            for task_name, task in index['tasks'].items():
                assert not set(task['heldout_ids']) & set(task['training_overlap_ids'])
                corpus=set(task['corpus_ids'])
                for k in ks:
                    path=folder/'predictions'/f'{task_name}-k{k}.json'
                    ranking=read(path)
                    assert set(ranking)==set(task['query_ids'])
                    assert all(set(ds)<=corpus and all(math.isfinite(v) for v in ds.values()) for ds in ranking.values())
                    if task['ignore_identical_ids']:
                        assert all(q not in ds for q,ds in ranking.items())
                    values=pytrec_eval.RelevanceEvaluator(task['qrels'],{'ndcg_cut.10'}).evaluate(ranking)
                    per_query=read(folder/'per_query'/f'{task_name}-k{k}.json')
                    assert set(values)==set(per_query)==set(task['query_ids'])
                    assert all(math.isclose(v['ndcg_cut_10'],per_query[q],abs_tol=1e-12) for q,v in values.items())
                    for protocol,ids in [('full_test',task['query_ids']),('heldout',task['heldout_ids'])]:
                        metric=100*sum(values[q]['ndcg_cut_10'] for q in ids)/len(ids)
                        actual=s['per_task'][task_name]['per_k'][str(k)][protocol]
                        assert actual['queries']==len(ids) and math.isclose(metric,actual['ndcg_at_10_x100'],abs_tol=1e-10)
                    ranking_hashes.append(dict(run=name,checkpoint=suffix,task=task_name,k=k,sha256=file_sha256(path)))
            for k in ks:
                for protocol in ['full_test','heldout']:
                    macro=float(np.mean([t['per_k'][str(k)][protocol]['ndcg_at_10_x100'] for t in s['per_task'].values()]))
                    assert math.isclose(macro,s['per_k'][str(k)][protocol],abs_tol=1e-12)
            dest=target/f'evaluation_{suffix}'
            dest.mkdir(exist_ok=True)
            for filename in ['summary.json','selection.json']:
                shutil.copy2(folder/filename,dest/filename)
            summaries[name][suffix]=s
    rows=[]
    for k in [2,4]:
        joint=summaries['joint-final']['final']['per_k'][str(k)]
        single=summaries[f'k{k}']['final']['per_k'][str(k)]
        best=summaries[f'k{k}']['best']['per_k'][str(k)]
        rows.append(dict(k=k,epoch=128,joint=joint,single=single,
            single_minus_joint={p:single[p]-joint[p] for p in joint},
            secondary_single_best=dict(epoch=trainings[f'k{k}']['best_epoch'],**best)))
    accounting=subprocess.check_output(['sacct','-j',','.join(j['job_id'] for j in submission['jobs']),
        '--format=JobID,State,ExitCode,Elapsed,End','-n','-P'],text=True)
    records=[dict(zip(['job_id','state','exit_code','elapsed','end'],line.split('|'))) for line in accounting.splitlines() if line]
    for job in submission['jobs']:
        r=next(x for x in records if x['job_id']==job['job_id'])
        assert r['state']=='COMPLETED' and r['exit_code']=='0:0'
    write_json(out/'accounting.json',dict(timezone='Europe/Amsterdam',records=records))
    write_json(out/'comparison.json',dict(decision='prefix-controls',source_submission='results/E10/single_prefix/submission.json',
        metric='graded nDCG@10 x100; eight-task macro',primary='fixed epoch128 matching-k comparison',rows=rows,
        training=trainings,limitation='One seed and fixed joint-selected hyperparameters; best checkpoints use NFCorpus-only validation.'))
    write_json(out/'verification.json',dict(verified_at_utc=datetime.now(timezone.utc).isoformat(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        checkpoint_identities_verified=5,rankings_rescored=len(ranking_hashes),task_protocol_scores_verified=2*len(ranking_hashes),
        macros_verified=12,control_inactive_rows_unchanged=True,rankings=ranking_hashes))
    print(json.dumps(dict(rows=rows,training=trainings,verified=True),indent=2))


if __name__=='__main__':
    main()
