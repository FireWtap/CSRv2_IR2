"""Compare frozen dense vectors and the completed head on official NFCorpus validation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytrec_eval
import torch
import torch.nn.functional as F
from mteb.evaluation.evaluators.RetrievalEvaluator import DenseRetrievalExactSearch

from csrv2_repro.common import provenance, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.sae_pilot import _model
from csrv2_repro.upstream_sae import _topk_relu


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    bundle_path = Path(cfg["dataset"])
    bundle = json.loads(bundle_path.read_text())
    loc = bundle["tasks"]["NFCorpus"]
    index_path = bundle_path.parent / loc["index"]
    assert file_sha256(index_path) == loc["sha256"]
    idx = json.loads(index_path.read_text())
    part = idx["partitions"]["validation"]
    qids = part["query_ids"]
    dids = idx["corpus"]["ids"]
    assert not set(qids) & set(idx["partitions"]["train"]["query_ids"])
    for spec in [part["shard"], *idx["corpus"]["shards"]]:
        assert file_sha256(Path(spec["path"])) == spec["sha256"]
    queries = torch.from_numpy(np.load(part["shard"]["path"])[part["rows"]])
    docs = torch.from_numpy(np.concatenate([np.load(s["path"]) for s in idx["corpus"]["shards"]]))
    model = _model(cfg, 2, "cpu").eval()
    model.load_state_dict(ckpt["state_dict"])
    with torch.inference_mode():
        qp = model.encode_pre_act(queries)
        dp = model.encode_pre_act(docs)

    class Encoder:
        def encode(self, sentences, *, prompt_type, **kwargs):
            expected = qids if prompt_type.value == "query" else dids
            assert list(sentences) == expected
            return self.q if prompt_type.value == "query" else self.d

        @staticmethod
        def similarity(a, b):
            return F.normalize(a, dim=1) @ F.normalize(b, dim=1).T

    encoder = Encoder()
    scores = {}
    for method in ["dense", 2, 4, 16, 64, 2560]:
        encoder.q, encoder.d = (
            (queries, docs)
            if method == "dense"
            else (_topk_relu(qp, method), _topk_relu(dp, method))
        )
        results = DenseRetrievalExactSearch(encoder, encode_kwargs={}).search(
            {d: d for d in dids}, {q: q for q in qids}, top_k=100, task_name="NFCorpus"
        )
        per_query = pytrec_eval.RelevanceEvaluator(part["qrels"], {"ndcg_cut.10"}).evaluate(results)
        assert set(per_query) == set(qids)
        scores[str(method)] = 100 * sum(v["ndcg_cut_10"] for v in per_query.values()) / len(qids)
    result = dict(
        provenance=provenance(cfg),
        checkpoint_sha256=file_sha256(Path(args.checkpoint)),
        script_sha256=file_sha256(Path(__file__)),
        task="NFCorpus",
        partition="official validation",
        queries=len(qids),
        documents=len(dids),
        index_sha256=loc["sha256"],
        source=idx["source"],
        metric="graded nDCG@10 x100",
        scores=scores,
        note="Same cached dense inputs, full corpus, no training or model selection; CPU exact MTEB search.",
    )
    write_json(Path(args.output), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
