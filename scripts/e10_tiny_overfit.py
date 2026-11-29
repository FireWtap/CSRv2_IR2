"""CPU diagnostic: fit 32 distinct SciFact training pairs, never validation/test."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from csrv2_repro.common import load_config, provenance, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.linear_mrl import mrl_loss


def main():
    torch.set_num_threads(1)
    cfg = load_config('configs/E10_linear_mrl.toml')
    base = Path(cfg['dataset'])
    bundle = json.loads(base.read_text())
    entry = bundle['tasks']['SciFact']
    path = base.parent / entry['index']
    assert file_sha256(path) == entry['sha256']
    index = json.loads(path.read_text()); part = index['partitions']['train']
    corpus = index['corpus']['ids']; drows = {d:i for i,d in enumerate(corpus)}
    def load(s):
        assert file_sha256(Path(s['path'])) == s['sha256']
        return np.load(s['path'])
    queries = load(part['shard'])[part['rows']]
    documents = np.concatenate([load(s) for s in index['corpus']['shards']])
    rng = np.random.default_rng(1227)
    pairs, used = [], set()
    for i in rng.permutation(len(part['query_ids'])):
        qid = part['query_ids'][i]
        positive = [d for d,g in part['qrels'][qid].items() if g > 0 and d in drows]
        if len(positive) == 1 and positive[0] not in used:
            pairs.append((int(i), qid, positive[0])); used.add(positive[0])
        if len(pairs) == 32:
            break
    assert len(pairs) == 32
    q = torch.from_numpy(np.stack([queries[i] for i,_,_ in pairs]))
    d = torch.from_numpy(np.stack([documents[drows[did]] for _,_,did in pairs]))
    positives = torch.tensor([[part['qrels'][qid].get(did,0)>0 for _,_,did in pairs] for _,qid,_ in pairs])
    assert torch.equal(positives,torch.eye(32,dtype=torch.bool))
    report = dict(dataset_sha256=bundle['sha256'],manifest_sha256=bundle['manifest_sha256'],
        provenance=provenance(cfg),loss_source_sha256=file_sha256(Path('src/csrv2_repro/linear_mrl.py')),
        source_script_sha256=file_sha256(Path(__file__)),task='SciFact',partition='train',
        pairs=[dict(query_id=qid,document_id=did) for _,qid,did in pairs],
        configuration=dict(seed=1227,lr=5e-4,temperature=.2,weight_decay=0,max_steps=5000),
        method='Exact active rows of the bias-free linear projector; inactive rows omitted on CPU, no effect on single-prefix forward/gradients.',runs={})
    x = torch.cat((q,d)).double()
    for k in [2,4]:
        started=time.monotonic()
        weight=torch.nn.Parameter(torch.eye(k,2560))
        optimizer=torch.optim.Adam([weight],lr=5e-4,weight_decay=0)
        history=[]; streak=0
        for step in range(5001):
            qz,dz=F.linear(q,weight),F.linear(d,weight)
            loss=mrl_loss(qz,dz,positives,[k],.2)
            sim=F.normalize(qz,dim=1)@F.normalize(dz,dim=1).T
            negative=sim.detach().clone();negative.fill_diagonal_(-torch.inf)
            margin=sim.diag()-negative.max(1).values
            correct=int((margin>1e-6).sum())
            streak=streak+1 if correct==32 else 0
            if step%100==0 or streak==50 or step==5000:
                history.append(dict(step=step,loss=float(loss.detach()),strict_top1_correct=correct,
                    minimum_margin=float(margin.min().detach())))
            if streak==50 or step==5000:
                break
            optimizer.zero_grad(); loss.backward()
            assert torch.isfinite(weight.grad).all()
            optimizer.step()
        # Feasibility check: the same linear map assigns each pair a distinct angle.
        angle=torch.arange(32,dtype=torch.float64)*2*torch.pi/32
        target=F.pad(torch.stack((angle.cos(),angle.sin()),1),(0,k-2)).repeat(2,1)
        solution=torch.linalg.lstsq(x,target,driver='gelsd')
        residual=float((x@solution.solution-target).abs().max())
        report['runs'][str(k)]=dict(steps=step,passed=streak==50,history=history,
            seconds=time.monotonic()-started,linear_system_rank=int(solution.rank),
            least_squares_max_target_error=residual)
        print(k,report['runs'][str(k)],flush=True)
    report['passed']=all(v['passed'] for v in report['runs'].values())
    write_json(Path('results/E10/targeted/tiny_overfit.json'),report)


if __name__=='__main__':
    main()
