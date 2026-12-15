"""E10 validation-only search; test evaluation runs only after selecting a winner."""

import argparse
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pytrec_eval
import torch
from torch.nn import functional as F

from .common import REPO_ROOT, load_config, provenance, write_json
from .e3_missing_queries import file_sha256
from .linear_mrl import (LinearMRL, augment_candidates, batch_vectors, epoch_batches,
                         initialize_projection, mrl_loss, training_queries)
from .splits import digest
from .staged_training_data import StagedRetrievalTrainingDataset


def read(path):
    return json.loads(Path(path).read_text())


def save_checkpoint(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def trial_config(cfg, trial):
    choices = list(itertools.product(cfg['learning_rates'], cfg['temperatures']))
    lr, temperature = choices[trial]
    return {**cfg, 'trial': trial, 'lr': lr, 'temperature': temperature}


class Validation:
    """Only native validation labels; never loads the test evaluation index."""
    def __init__(self, dataset, cfg):
        bundle_path = Path(cfg['dataset'])
        bundle = read(bundle_path)
        overrides = read(cfg['validation_overrides']) if cfg.get('validation_overrides') else None
        if overrides:
            if overrides['sha256'] != digest({k:v for k,v in overrides.items() if k != 'sha256'}):
                raise ValueError('validation override corrupted')
            if overrides['manifest_sha256'] != bundle['manifest_sha256']:
                raise ValueError('validation override split mismatch')
        self.tasks = {}
        for task in cfg['validation_tasks']:
            spec = bundle['tasks'][task]
            path = bundle_path.parent / spec['index']
            if file_sha256(path) != spec['sha256']:
                raise ValueError('validation index changed')
            index = read(path)
            part = index['partitions']['validation']
            if overrides and task in overrides['tasks']:
                replacement = overrides['tasks'][task]
                if replacement['original_shard_sha256'] != part['shard']['sha256']:
                    raise ValueError('validation override source mismatch')
                shard = replacement['shard']
                for key in ['shape', 'dtype', 'ids_sha256', 'texts_sha256']:
                    if shard[key] != part['shard'][key]:
                        raise ValueError('validation override content identity mismatch')
                part = {**part, 'shard': shard}
            qids, dids = part['query_ids'], index['corpus']['ids']
            if not qids or set(qids) & set(dataset.query_ids(task)):
                raise ValueError('empty or overlapping validation')
            dataset._open_shard(part['shard'])
            self.tasks[task] = dict(
                qids=qids, dids=dids, qrels=part['qrels'],
                queries=torch.from_numpy(dataset._arrays[part['shard']['path']][part['rows']].copy()),
                docs=torch.from_numpy(np.stack([dataset.document_vector(task, d) for d in dids])),
                ignore_identical_ids=(task == 'FiQA2018'),
            )

    @torch.inference_mode()
    def score(self, model, dimensions):
        device = model.projection.weight.device
        scores = {}
        model.eval()
        for task, data in self.tasks.items():
            qz = model(data['queries'].to(device))
            dz = torch.cat([model(x.to(device)) for x in data['docs'].split(2048)])
            scores[task] = {}
            doc_rows = {d: i for i, d in enumerate(data['dids'])}
            evaluator = pytrec_eval.RelevanceEvaluator(data['qrels'], {'ndcg_cut.10'})
            for k in dimensions:
                q, d = F.normalize(qz[:, :k], dim=1), F.normalize(dz[:, :k], dim=1)
                rankings = {}
                for start in range(0, len(q), 64):
                    similarities = q[start:start + 64] @ d.T
                    if not torch.isfinite(similarities).all():
                        raise FloatingPointError('nonfinite validation scores')
                    if data['ignore_identical_ids']:
                        for row, qid in enumerate(data['qids'][start:start + 64]):
                            if qid in doc_rows:
                                similarities[row, doc_rows[qid]] = -torch.inf
                    values, indices = similarities.topk(min(100, len(d)), dim=1)
                    for qid, vs, ix in zip(data['qids'][start:start + 64], values.tolist(), indices.tolist()):
                        rankings[qid] = {data['dids'][j]: v for j, v in zip(ix, vs) if math.isfinite(v)}
                per_query = evaluator.evaluate(rankings)
                if set(per_query) != set(data['qids']):
                    raise ValueError('missing validation scores')
                scores[task][str(k)] = float(100 * np.mean([v['ndcg_cut_10'] for v in per_query.values()]))
            del qz, dz
        macro = float(np.mean([v for task in scores.values() for v in task.values()]))
        model.train()
        return {'selection_score': macro, 'per_task': scores}


def train(cfg, output, stage, *, config_path='configs/E10_linear_mrl.toml', extra_sources=()):
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    data = StagedRetrievalTrainingDataset(cfg['dataset'], stage)
    pool = training_queries(data)
    validation = Validation(data, cfg)
    model = LinearMRL(cfg['embedding_dim']).cuda()
    if cfg.get('initialization', 'identity') != 'identity':
        initialize_projection(model, cfg['initialization'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    source = provenance(cfg)
    source['reviewed_source_commit'] = os.environ.get('TRAIN_COMMIT')
    source['source_sha256'] = {p: file_sha256(REPO_ROOT / p) for p in [
        'src/csrv2_repro/linear_mrl.py', 'src/csrv2_repro/linear_mrl_run.py',
        'src/csrv2_repro/training_data.py', 'src/csrv2_repro/staged_training_data.py',
        str(config_path), 'uv.lock', *extra_sources]}
    if cfg.get('validation_overrides'):
        source['validation_overrides_sha256'] = file_sha256(Path(cfg['validation_overrides']))
    identity = dict(dataset_sha256=data.dataset_sha256, manifest_sha256=data.manifest_sha256)
    save_checkpoint(output / 'initial.pth', dict(state_dict=model.state_dict(), config=cfg,
        provenance=source, identity=identity, epoch=0, global_step=0))
    history, global_step, best = [], 0, -math.inf
    best_epoch = None
    def validate(epoch):
        nonlocal best, best_epoch
        result = {'epoch': epoch, 'global_step': global_step, **validation.score(model, cfg['dimensions'])}
        write_json(output / 'validation' / f'epoch-{epoch:03d}.json', result)
        if result['selection_score'] > best:
            best, best_epoch = result['selection_score'], epoch
            save_checkpoint(output / 'best.pth', dict(
                state_dict=model.state_dict(), config=cfg, provenance=source,
                identity=identity, epoch=epoch, global_step=global_step, validation=result))
        print(f"Validation epoch {epoch}: {result['selection_score']:.6f}; best={best:.6f} at {best_epoch}", flush=True)
    validate(0)
    for epoch in range(cfg['epochs']):
        batch_plan = epoch_batches(pool, cfg['batch_queries'], cfg['seed'], epoch)
        if cfg.get('document_candidates'):
            batch_plan = augment_candidates(batch_plan, pool, cfg['document_candidates'], cfg['seed'], epoch)
        if not batch_plan:
            raise ValueError('no usable training batches')
        loss_sum, query_count = 0.0, 0
        prefix_sums = np.zeros(len(cfg['dimensions']))
        candidate_sum = 0
        for task, qids, dids in batch_plan:
            q, d, positives = batch_vectors(data, task, qids, dids, 'cuda')
            optimizer.zero_grad(set_to_none=True)
            loss, components = mrl_loss(model(q), model(d), positives, cfg['dimensions'], cfg['temperature'], return_components=True)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite training loss')
            loss.backward()
            if not torch.isfinite(model.projection.weight.grad).all():
                raise FloatingPointError('nonfinite gradient')
            optimizer.step()
            loss_sum += loss.item() * len(qids)
            prefix_sums += components.detach().cpu().numpy() * len(qids)
            candidate_sum += len(dids) * len(qids)
            query_count += len(qids)
            global_step += 1
        history.append(dict(epoch=epoch + 1, steps=len(batch_plan), queries=query_count,
                            loss=loss_sum / query_count,
                            loss_per_k={str(k): float(v/query_count) for k,v in zip(cfg['dimensions'],prefix_sums)},
                            mean_document_candidates=candidate_sum/query_count))
        print(f'Epoch {epoch + 1}: {history[-1]}', flush=True)
        if (epoch + 1) % cfg['validate_every'] == 0 or epoch + 1 == cfg['epochs']:
            validate(epoch + 1)
        save_checkpoint(output / 'last.pth', dict(state_dict=model.state_dict(),
            optimizer=optimizer.state_dict(), config=cfg, provenance=source, identity=identity,
            epoch=epoch + 1, global_step=global_step))
        write_json(output / 'progress.json', dict(completed_epochs=epoch + 1, global_step=global_step,
            best_epoch=best_epoch, best_validation_score=best, elapsed_seconds=time.monotonic() - started))
    write_json(output / 'summary.json', dict(status='completed', config=cfg, provenance=source,
        identity=identity, completed_epochs=cfg['epochs'], global_step=global_step,
        best_epoch=best_epoch, best_validation_score=best,
        checkpoint_sha256=file_sha256(output / 'best.pth'), history=history,
        train_queries={t: len(qs) for t, qs in pool.items()},
        validation_queries={t: len(v['qids']) for t, v in validation.tasks.items()},
        elapsed_seconds=time.monotonic() - started))


def select(cfg, root):
    """Select without reading a test score; all trials must be complete."""
    count = len(cfg['learning_rates']) * len(cfg['temperatures'])
    trials = []
    for trial in range(count):
        directory = root / f'trial-{trial}'
        summary = read(directory / 'summary.json')
        if summary['status'] != 'completed' or summary['config'] != trial_config(cfg, trial):
            raise ValueError('incomplete or mismatched search trial')
        if summary['completed_epochs'] != cfg['epochs']:
            raise ValueError('incomplete training budget')
        if file_sha256(directory / 'best.pth') != summary['checkpoint_sha256']:
            raise ValueError('checkpoint checksum mismatch')
        score = summary['best_validation_score']
        if not math.isfinite(score):
            raise ValueError('invalid selection score')
        trials.append(summary)
    if len({digest(t['identity']) for t in trials}) != 1:
        raise ValueError('trial data identities differ')
    if len({digest(t['provenance']['source_sha256']) for t in trials}) != 1:
        raise ValueError('trial sources differ')
    winner = max(range(count), key=lambda i: trials[i]['best_validation_score'])
    record = dict(selection=cfg['selection'], winner=winner,
                  trials=[{k: t[k] for k in ['config', 'best_epoch', 'best_validation_score',
                           'checkpoint_sha256', 'provenance']} for t in trials])
    return record, root / f'trial-{winner}' / 'best.pth'


def evaluation_checkpoint(cfg, root, choice='best'):
    """Freeze validation-best or prespecified final checkpoint before reading test data."""
    if choice not in {'best', 'last'}:
        raise ValueError('unknown checkpoint choice')
    record, checkpoint = select(cfg, root)
    winner = record['trials'][record['winner']]
    if choice == 'last':
        checkpoint = root / f"trial-{record['winner']}" / 'last.pth'
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    expected_epoch = winner['best_epoch'] if choice == 'best' else cfg['epochs']
    if saved['config'] != winner['config'] or saved['epoch'] != expected_epoch:
        raise ValueError('selected checkpoint metadata mismatch')
    summary = read(root / f"trial-{record['winner']}" / 'summary.json')
    if saved['identity'] != summary['identity'] or saved['provenance'] != summary['provenance']:
        raise ValueError('checkpoint source/data identity mismatch')
    if choice == 'last' and saved['global_step'] != summary['global_step']:
        raise ValueError('final checkpoint budget mismatch')
    record.update(checkpoint_choice=choice, checkpoint_sha256=file_sha256(checkpoint),
                  checkpoint_epoch=expected_epoch)
    return record, checkpoint, saved


def final_evaluation(cfg, root, output, stage, *, checkpoint_choice='best', dimensions=None):
    record, checkpoint, saved = evaluation_checkpoint(cfg, root, checkpoint_choice)
    dimensions = cfg['dimensions'] if dimensions is None else dimensions
    if not dimensions or not set(dimensions) <= set(cfg['dimensions']):
        raise ValueError('evaluation dimensions must be trained prefixes')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'selection.json', record)  # Freeze the choice before loading test data.
    index = read(cfg['evaluation_index'])
    if index['sha256'] != digest({k: v for k, v in index.items() if k != 'sha256'}):
        raise ValueError('evaluation index corrupted')
    if (saved['identity']['dataset_sha256'] != index['training_dataset_sha256'] or
            saved['identity']['manifest_sha256'] != index['manifest_sha256']):
        raise ValueError('evaluation splits differ from training')
    model = LinearMRL(cfg['embedding_dim']).cuda().eval()
    model.load_state_dict(saved['state_dict'], strict=True)
    summary = dict(status='running', provenance=provenance(cfg),
        training_provenance=saved['provenance'], checkpoint_sha256=file_sha256(checkpoint),
        selected_trial=record['winner'], selected_epoch=saved['epoch'],
        checkpoint_choice=checkpoint_choice, evaluation_dimensions=dimensions,
        metric='graded nDCG@10 x100; eight-task macro',
        index_sha256=index['sha256'], manifest_sha256=index['manifest_sha256'],
        protocol_notes={'full_test': 'Training-query overlap in five fallback tasks; paper reference only.',
                        'heldout': 'D-007 protected evaluation queries; not used for model selection.'},
        per_task={}, per_k={})
    evaluate_retrieval(model, cfg, index, output, stage, summary, dimensions)


def evaluate_retrieval(model, cfg, index, output, stage, summary, dimensions):
    from mteb.evaluation.evaluators.RetrievalEvaluator import DenseRetrievalExactSearch
    from .e5_evaluate import IndexedHeadEncoder, score_protocols

    for name, task in index['tasks'].items():
        if set(task['heldout_ids']) & set(task['training_overlap_ids']):
            raise ValueError('test leakage')
        encoder = IndexedHeadEncoder(task, model, stage, 2048)
        summary['per_task'][name] = dict(per_k={})
        for k in dimensions:
            encoder.k = k
            search = DenseRetrievalExactSearch(encoder, encode_kwargs={},
                corpus_chunk_size=index['config']['corpus_chunk_size'])
            ranking = search.search({d: d for d in task['corpus_ids']},
                                   {q: q for q in task['query_ids']}, 100, name)
            scores, per_query = score_protocols(task, ranking)
            summary['per_task'][name]['per_k'][str(k)] = scores
            write_json(output / 'predictions' / f'{name}-k{k}.json', ranking)
            write_json(output / 'per_query' / f'{name}-k{k}.json', per_query)
            print(f'{name} k{k}: {scores}', flush=True)
        del encoder
    for k in dimensions:
        summary['per_k'][str(k)] = {p: float(np.mean([
            t['per_k'][str(k)][p]['ndcg_at_10_x100'] for t in summary['per_task'].values()]))
            for p in ['full_test', 'heldout']}
    summary['status'] = 'completed'
    write_json(output / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--trial', type=int)
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    if args.evaluate == (args.trial is not None):
        parser.error('choose --trial or --evaluate')
    cfg = load_config(args.config)
    torch.set_num_threads(8)
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError('run inside a GPU allocation')
    if args.evaluate:
        final_evaluation(cfg, args.root, args.root / 'evaluation', args.stage)
    else:
        count = len(cfg['learning_rates']) * len(cfg['temperatures'])
        if args.trial < 0 or args.trial >= count:
            parser.error('trial out of range')
        train(trial_config(cfg, args.trial), args.root / f'trial-{args.trial}', args.stage,
              config_path=args.config)


if __name__ == '__main__':
    main()
