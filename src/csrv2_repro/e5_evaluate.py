"""Evaluate one frozen linear head on full-test and protected query sets.

Prepare an audited ID-to-cache index on CPU, then reuse MTEB's exact search and
pytrec_eval's graded nDCG on GPU. No backbone is instantiated or encoded.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import mteb
import pytrec_eval
import torch
from mteb.evaluation.evaluators.RetrievalEvaluator import DenseRetrievalExactSearch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder
from sentence_transformers.util import cos_sim

from .build_training_data import audit_shard, cache_path, text_map
from .common import REPO_ROOT, load_config, provenance, upstream_prompts, write_json
from .e3_missing_queries import file_sha256
from .splits import digest, load_manifest, load_source, load_source_qrels, select_qrels

logger = logging.getLogger(__name__)


def read_json(path):
    return json.loads(Path(path).read_text())


def prepare(cfg, output):
    """Verify pinned text/order/prompt cache keys and bind corpora to training inputs."""
    manifest = load_manifest(REPO_ROOT / cfg["split_manifest"])
    bundle = read_json(cfg["training_dataset"])
    if bundle["sha256"] != digest({k: v for k, v in bundle.items() if k != "sha256"}):
        raise ValueError("Training dataset checksum mismatch")
    if bundle["manifest_sha256"] != manifest["sha256"]:
        raise ValueError("Training and evaluation manifests differ")
    # A reusable evaluation index may be prepared before training a head.
    if cfg.get("checkpoint") and file_sha256(Path(cfg["checkpoint"])) != cfg["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    cache = Path(cfg["cache_root"])
    prompts = upstream_prompts()
    index = dict(
        config=cfg,
        manifest_sha256=manifest["sha256"],
        training_dataset_sha256=bundle["sha256"],
        tasks={},
    )
    for name in cfg["tasks"]:
        logger.info("Auditing full-test cache: %s", name)
        entry = manifest["tasks"][name]
        all_qrels = load_source_qrels(entry["source"])
        qrels = all_qrels["test"]
        heldout = select_qrels(entry, all_qrels, "test")
        queries = text_map(next(iter(load_source(entry["source"], "queries").values())))
        corpus = text_map(next(iter(load_source(entry["source"], "corpus").values())), True)
        query_ids = [q for q in queries if q in qrels]
        if set(query_ids) != set(qrels):
            raise ValueError(f"Missing test query texts: {name}")
        doc_ids = sorted(corpus, reverse=True)
        shards = []
        for side, ids, texts in [("query", query_ids, queries), ("document", doc_ids, corpus)]:
            chunk_size = len(ids) if side == "query" else cfg["corpus_chunk_size"]
            for start in range(0, len(ids), chunk_size):
                part = ids[start : start + chunk_size]
                sentences = [texts[i] for i in part]
                path = cache_path(cache, name, side, sentences, bundle["model_tag"], prompts[name])
                shards.append(
                    dict(
                        side=side,
                        ids=part,
                        **audit_shard(path, part, sentences, bundle["embedding_dim"]),
                    )
                )
        training_spec = bundle["tasks"][name]
        training_path = Path(cfg["training_dataset"]).parent / training_spec["index"]
        if file_sha256(training_path) != training_spec["sha256"]:
            raise ValueError(f"Training index checksum mismatch: {name}")
        training = read_json(training_path)
        docs = [s for s in shards if s["side"] == "document"]
        if doc_ids != training["corpus"]["ids"] or [s["sha256"] for s in docs] != [
            s["sha256"] for s in training["corpus"]["shards"]
        ]:
            raise ValueError(f"Evaluation corpus differs from training corpus: {name}")
        train_ids = set(training["partitions"]["train"]["query_ids"])
        if train_ids & set(heldout):
            raise ValueError(f"Held-out queries overlap training: {name}")
        missing = {
            q: {d: g for d, g in rels.items() if d not in corpus}
            for q, rels in qrels.items()
            if any(d not in corpus for d in rels)
        }
        index["tasks"][name] = dict(
            source=entry["source"],
            strategy=entry["strategy"],
            query_ids=query_ids,
            ignore_identical_ids=mteb.get_task(name).ignore_identical_ids,
            corpus_ids=doc_ids,
            shards=shards,
            qrels=qrels,
            heldout_ids=list(heldout),
            training_overlap_ids=sorted(train_ids & set(qrels)),
            missing_corpus_judgments=missing,
        )
    index["sha256"] = digest(index)
    write_json(output / "index.json", index)
    write_json(
        output / "preflight.json",
        dict(
            index_sha256=index["sha256"],
            checkpoint_sha256=cfg.get("checkpoint_sha256"),
            manifest_sha256=manifest["sha256"],
            provenance=provenance(cfg),
            tasks={
                n: dict(
                    full_test_queries=len(t["query_ids"]),
                    heldout_queries=len(t["heldout_ids"]),
                    training_query_overlap=len(t["training_overlap_ids"]),
                    corpus_documents=len(t["corpus_ids"]),
                    missing_judgments=sum(map(len, t["missing_corpus_judgments"].values())),
                )
                for n, t in index["tasks"].items()
            },
        ),
    )


def stage_shard(spec, stage):
    local = stage / (spec["sha256"] + ".npy")
    stage.mkdir(parents=True, exist_ok=True)
    if not local.exists():
        tmp = local.with_suffix(".tmp")
        shutil.copyfile(spec["path"], tmp)
        tmp.replace(local)
    if file_sha256(local) != spec["sha256"]:
        raise ValueError(f"Staged cache checksum mismatch: {local}")
    array = np.load(local, allow_pickle=False)  # Eager contiguous read; no GPFS random mmap.
    if list(array.shape) != spec["shape"] or str(array.dtype) != spec["dtype"]:
        raise ValueError(f"Staged cache shape/dtype mismatch: {local}")
    return array


class IndexedHeadEncoder:
    """MTEB encoder whose input strings are verified IDs, never model text inputs."""

    def __init__(self, task, head, stage, batch_size):
        self.head = head
        self.batch_size = batch_size
        self.k = 2
        self.shards = [(s, stage_shard(s, stage)) for s in task["shards"]]
        self.health = {}

    def encode(self, sentences, *, prompt_type, **kwargs):
        ids = list(sentences)
        matches = [
            (s, x) for s, x in self.shards if s["side"] == prompt_type.value and s["ids"] == ids
        ]
        if len(matches) != 1:
            raise ValueError("MTEB input IDs/order do not match audited cache shard")
        spec, values = matches[0]
        param = next(self.head.parameters())
        result = torch.empty((len(values), self.head.hidden_dim), device=param.device)
        with torch.inference_mode():
            for start in range(0, len(values), self.batch_size):
                x = torch.from_numpy(values[start : start + self.batch_size]).to(param)
                result[start : start + len(x)] = self.head(
                    {"sentence_embedding": x}, max_active_dims=self.k
                )["sentence_embedding"]
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite projected embeddings")
        self.health.setdefault(str(self.k), {})[spec["side"]] = {
            "rows": len(values),
            "zero_vectors": int((result.count_nonzero(dim=1) == 0).sum()),
        }
        return result

    @staticmethod
    def similarity(a, b):
        return cos_sim(a, b)


def score_protocols(task, rankings):
    """Score identical rankings with original graded judgments, then subset by ID."""
    if set(rankings) != set(task["qrels"]) or any(not v for v in rankings.values()):
        raise ValueError("Incomplete test rankings")
    # Match AbsTaskRetrieval: ArguAna and FiQA exclude a document with the query ID.
    if task["ignore_identical_ids"]:
        for q, docs in rankings.items():
            docs.pop(q, None)
    values = pytrec_eval.RelevanceEvaluator(task["qrels"], {"ndcg_cut.10"}).evaluate(rankings)
    if set(values) != set(task["qrels"]):
        raise ValueError("Metric omitted test queries")
    per_query = {q: v["ndcg_cut_10"] for q, v in values.items()}
    protocols = {}
    for name, ids in [("full_test", task["query_ids"]), ("heldout", task["heldout_ids"])]:
        if not ids or not set(ids) <= per_query.keys():
            raise ValueError(f"Invalid query subset: {name}")
        mean = sum(per_query[q] for q in ids) / len(ids)
        protocols[name] = dict(
            queries=len(ids),
            ndcg_at_10=mean,
            ndcg_at_10_x100=100 * mean,
            mteb_rounded_ndcg_at_10=round(mean, 5),
        )
    return protocols, per_query


def evaluate(cfg, index_path, output, stage):
    index = read_json(index_path)
    if index["sha256"] != digest({k: v for k, v in index.items() if k != "sha256"}):
        raise ValueError("Evaluation index checksum mismatch")
    if index["config"] != cfg:
        raise ValueError("Preflight configuration mismatch")
    if file_sha256(Path(cfg["checkpoint"])) != cfg["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("Full evaluation requires the allocated GPU")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=True)
    if checkpoint["identity"]["dataset_sha256"] != index["training_dataset_sha256"]:
        raise ValueError("Checkpoint training data identity mismatch")
    if checkpoint["identity"]["manifest_sha256"] != index["manifest_sha256"]:
        raise ValueError("Checkpoint split manifest mismatch")
    train_cfg = checkpoint["config"]
    head = SparseAutoEncoder(
        input_dim=train_cfg["embedding_dim"],
        hidden_dim=train_cfg["hidden_dim"],
        k=2,
        k_aux=train_cfg["auxk"],
        normalize=False,
    )
    head.load_state_dict(checkpoint["state_dict"], strict=True)
    head = head.to("cuda").eval()
    summary = dict(
        status="running",
        metric="graded nDCG@10; macro mean across tasks",
        checkpoint_sha256=cfg["checkpoint_sha256"],
        checkpoint_training_provenance=checkpoint["provenance"],
        index_sha256=index["sha256"],
        manifest_sha256=index["manifest_sha256"],
        provenance=provenance(cfg),
        per_task={},
        per_k={},
        protocol_notes={
            "full_test": "Original full test; training-query overlap in five fallback tasks.",
            "heldout": "held-out 20% for fallback tasks, official test for other tasks.",
            "shared": "Full corpus, same checkpoint/rankings, graded qrels; MTEB task ID exclusions.",
        },
    )
    started = time.monotonic()
    for name, task in index["tasks"].items():
        logger.info(
            "Evaluating %s: %d full / %d held-out queries",
            name,
            len(task["query_ids"]),
            len(task["heldout_ids"]),
        )
        encoder = IndexedHeadEncoder(task, head, stage, cfg["projection_batch_size"])
        summary["per_task"][name] = dict(
            training_query_overlap=len(task["training_overlap_ids"]),
            corpus_documents=len(task["corpus_ids"]),
            per_k={},
        )
        for k in cfg["ks"]:
            encoder.k = k
            search = DenseRetrievalExactSearch(
                encoder, encode_kwargs={}, corpus_chunk_size=cfg["corpus_chunk_size"]
            )
            rankings = search.search(
                {d: d for d in task["corpus_ids"]},
                {q: q for q in task["query_ids"]},
                top_k=100,
                task_name=name,
            )
            scores, per_query = score_protocols(task, rankings)
            write_json(output / "predictions" / f"{name}-k{k}.json", rankings)
            write_json(output / "per_query" / f"{name}-k{k}.json", per_query)
            summary["per_task"][name]["per_k"][str(k)] = scores
            summary["per_task"][name]["embedding_health"] = encoder.health
            logger.info("%s k=%d: %s", name, k, scores)
            write_json(output / "summary.json", summary)
        del encoder
    for k in cfg["ks"]:
        summary["per_k"][str(k)] = {
            p: sum(t["per_k"][str(k)][p]["ndcg_at_10_x100"] for t in summary["per_task"].values())
            / len(summary["per_task"])
            for p in ("full_test", "heldout")
        }
    summary.update(status="completed", elapsed_seconds=time.monotonic() - started)
    write_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--index")
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    output = Path(args.output)
    if args.prepare:
        prepare(cfg, output)
    else:
        if not args.index or not args.stage:
            parser.error("--index and --stage required for evaluation")
        if (output / "summary.json").exists():
            raise FileExistsError("Use a fresh evaluation output directory")
        evaluate(cfg, args.index, output, Path(args.stage))


if __name__ == "__main__":
    main()
