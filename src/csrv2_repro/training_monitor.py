"""Fixed native-validation and train-feature diagnostics; never selects weights."""

import json
from pathlib import Path

import numpy as np
import pytrec_eval
import torch
from mteb.evaluation.evaluators.RetrievalEvaluator import DenseRetrievalExactSearch
from sentence_transformers.util import cos_sim

from .common import write_json
from .e3_missing_queries import file_sha256
from .upstream_sae import annealed_k


class _Vectors:
    def __init__(self, qids, dids, queries, docs):
        self.qids, self.dids, self.queries, self.docs = qids, dids, queries, docs

    def encode(self, sentences, *, prompt_type, **kwargs):
        query = prompt_type.value == "query"
        if list(sentences) != (self.qids if query else self.dids):
            raise ValueError("monitor retrieval ID order mismatch")
        return self.queries if query else self.docs

    similarity = staticmethod(cos_sim)


class TrainingMonitor:
    def __init__(self, dataset, cfg, output):
        self.cfg, self.output = cfg, Path(output)
        self.task = cfg.get("monitor_task", "NFCorpus")
        bundle_path = Path(cfg["dataset"])
        bundle = json.loads(bundle_path.read_text())
        location = bundle["tasks"][self.task]
        index_path = bundle_path.parent / location["index"]
        if file_sha256(index_path) != location["sha256"]:
            raise ValueError("monitor index checksum mismatch")
        index = json.loads(index_path.read_text())
        part = index["partitions"]["validation"]
        self.qids, self.dids = part["query_ids"], index["corpus"]["ids"]
        if not self.qids or set(self.qids) & set(dataset.query_ids(self.task)):
            raise ValueError("monitor requires disjoint native validation queries")
        self.qrels = part["qrels"]
        self.manifest_sha256 = dataset.manifest_sha256
        # Open/verify the validation shard separately. It never enters the
        # dataset's train-query index, sampling population or positive labels.
        dataset._open_shard(part["shard"])
        self.queries = torch.from_numpy(dataset._arrays[part["shard"]["path"]][part["rows"]].copy())
        self.docs = torch.from_numpy(
            np.stack([dataset.document_vector(self.task, d) for d in self.dids])
        )
        rng = np.random.default_rng(1227)
        probe = []
        for task in dataset.tasks:
            qids, dids = dataset.query_ids(task), dataset.document_ids(task)
            for q in rng.choice(qids, min(16, len(qids)), replace=False):
                probe.append(dataset.query_vector(task, str(q)))
            for d in rng.choice(dids, min(16, len(dids)), replace=False):
                probe.append(dataset.document_vector(task, str(d)))
        self.probe = torch.from_numpy(np.stack(probe))
        self.baseline = None

    def _score(self, queries, docs):
        encoder = _Vectors(self.qids, self.dids, queries, docs)
        ranking = DenseRetrievalExactSearch(encoder, encode_kwargs={}).search(
            {d: d for d in self.dids}, {q: q for q in self.qids}, 100, self.task
        )
        # NFCorpus keeps identical IDs; other tasks are not configured in the run.
        scores = pytrec_eval.RelevanceEvaluator(self.qrels, {"ndcg_cut.10"}).evaluate(ranking)
        if set(scores) != set(self.qids):
            raise ValueError("monitor scoring omitted validation queries")
        return 100 * sum(v["ndcg_cut_10"] for v in scores.values()) / len(scores)

    @torch.inference_mode()
    def __call__(self, model, epoch, step, total_steps):
        previous_training = model.training
        counters = model.stats_last_nonzero.clone()
        model.eval()
        try:
            param = next(model.parameters())
            queries, docs, probe = (x.to(param) for x in (self.queries, self.docs, self.probe))
            if self.baseline is None:
                self.baseline = self._score(queries, docs)
            current_k = annealed_k(
                step,
                self.cfg["initial_k"],
                self.cfg["target_k"],
                total_steps,
                self.cfg["hidden_dim"],
            )
            result = dict(
                epoch=epoch,
                global_step=step,
                task=self.task,
                partition="official validation",
                queries=len(self.qids),
                corpus_documents=len(self.dids),
                manifest_sha256=self.manifest_sha256,
                dense_ndcg_at_10_x100=self.baseline,
                checkpoint_selection="fixed budget",
                counter_active_features=int((counters <= model.dead_threshold).sum()),
                counter_window="30 training forwards, not 30 optimizer steps",
                probe_rows=len(probe),
                per_k={},
                warnings=[],
            )
            for k in sorted({current_k, self.cfg["target_k"]}):
                z = model.encode(probe, k)
                norms = z.norm(dim=1)
                normalized = torch.nn.functional.normalize(z, dim=1)
                effective = int((z > 1e-5).any(dim=0).sum())
                mse = (model.decode(z) - probe).square().mean().item()
                zero_mse = probe.square().mean().item()
                result["per_k"][str(k)] = dict(
                    ndcg_at_10_x100=self._score(model.encode(queries, k), model.encode(docs, k)),
                    probe_effective_features=effective,
                    mean_norm=norms.mean().item(),
                    zero_vectors=int((norms == 0).sum()),
                    reconstruction_mse=mse,
                    mse_over_zero_baseline=mse / zero_mse,
                    mean_offdiagonal_cosine=(
                        (normalized @ normalized.T).sum() - normalized.square().sum()
                    ).item()
                    / (len(probe) * (len(probe) - 1)),
                )
                if epoch and (effective < 0.01 * self.cfg["hidden_dim"] or mse > 10 * zero_mse):
                    result["warnings"].append(f"k{k}: low feature diversity or poor reconstruction")
            if not torch.equal(model.stats_last_nonzero, counters):
                raise RuntimeError("monitor changed training activity counters")
            write_json(self.output / "monitor" / f"step-{step:09d}.json", result)
            write_json(self.output / "monitor" / "latest.json", result)
            print(
                f"Validation epoch={epoch} step={step}: {result['per_k']}; "
                f"warnings={result['warnings']}",
                flush=True,
            )
            return result
        finally:
            model.train(previous_training)
