"""Canonical exact rankings and qrel metrics, entirely outside scoring timers."""

from __future__ import annotations

import json
import math

import torch

from . import data
from .measurement import save


def canonical_topk(scores: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select [B,K] by descending score then ascending corpus row, including cutoff ties."""
    width = min(width, scores.shape[1])
    best, ids = scores.topk(width, dim=1)
    cutoff = best[:, -1:]
    rows = torch.arange(scores.shape[1], device=scores.device).expand_as(scores)
    sentinel = scores.shape[1]
    ties = rows.masked_fill(scores != cutoff, sentinel).topk(width, dim=1, largest=False).values
    candidate_ids = torch.cat((ids, ties), dim=1)
    candidate_scores = torch.cat(
        (
            best.masked_fill(best <= cutoff, -torch.inf),
            cutoff.expand_as(ties).masked_fill(ties == sentinel, -torch.inf),
        ),
        dim=1,
    )
    order = candidate_ids.argsort(dim=1, stable=True)
    candidate_ids = candidate_ids.gather(1, order)
    candidate_scores = candidate_scores.gather(1, order)
    order = candidate_scores.argsort(dim=1, descending=True, stable=True)[:, :width]
    return candidate_scores.gather(1, order), candidate_ids.gather(1, order)


def metrics(document_ids: list[str], judgments: dict[str, int], width: int) -> dict:
    """Compute reciprocal rank and graded nDCG at a fixed cutoff; unjudged IDs have grade zero."""
    grades = [judgments.get(pid, 0) for pid in document_ids[:width]]
    rr = next((1 / (i + 1) for i, grade in enumerate(grades) if grade > 0), 0.0)
    dcg = sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))
    ideal = sorted(judgments.values(), reverse=True)[:width]
    idcg = sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(ideal))
    return dict(mrr_at_10=rr, ndcg_at_10=dcg / idcg if idcg else 0.0)


def load_labels(cfg: dict, rows: list[dict]) -> tuple[list[str], list[str], dict]:
    """Validate all query IDs and relevant-document coverage before GPU preparation."""
    qids = [r["id"] for r in rows if r["role"] == "query"]
    pids = [r["id"] for r in rows if r["role"] == "document"]
    qrels = data.path_value(cfg["qrels"])
    if cfg.get("qrels_sha256") and data.digest(qrels) != cfg["qrels_sha256"]:
        raise ValueError("Qrels checksum differs from the frozen dataset")
    labels = json.loads(qrels.read_text())
    if set(labels) != set(qids) or len(set(pids)) != len(pids):
        raise ValueError("Qrels/query identity or corpus IDs differ")
    required = {pid for grades in labels.values() for pid, grade in grades.items() if grade > 0}
    if not required.issubset(set(pids)) or any(
        not any(g > 0 for g in grades.values()) for grades in labels.values()
    ):
        raise ValueError("Missing relevant document or unjudged query")
    return qids, pids, labels


def fixtures(device: torch.device) -> dict:
    """Verify cutoff ties, negatives and zero queries on the actual execution device."""
    scores = torch.tensor([[0.0] * 25, [1.0, 2.0, 3.0, 4.0, 5.0] * 5, [-1.0] * 25], device=device)
    values, ids = canonical_topk(scores, 10)
    for row, actual in zip(scores.cpu().tolist(), ids.cpu().tolist()):
        expected = sorted(range(len(row)), key=lambda i: (-row[i], i))[:10]
        if actual != expected:
            raise AssertionError("Canonical top-10 tie fixture failed")
    torch.testing.assert_close(values, scores.gather(1, ids))
    return dict(device=str(device), cases=3, passed=True)


@torch.inference_mode()
def evaluate(
    cfg: dict, rows: list[dict], queries: torch.Tensor, documents: list[torch.Tensor], name: str
) -> dict:
    """Evaluate each real query once with native exact scoring and deterministic tie handling."""
    qids, pids, labels = load_labels(cfg, rows)
    if len(documents) != 1 or len(pids) != documents[0].shape[0] or len(qids) != len(queries):
        raise ValueError("Canonical quality requires one complete original corpus block")
    root = data.path_value(cfg["rankings_dir"])
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(".tmp")
    totals = dict(mrr_at_10=0.0, ndcg_at_10=0.0)
    block = documents[0]
    ties = 0
    with temporary.open("w") as stream:
        for start in range(0, len(queries), cfg["quality_batch_size"]):
            batch = queries[start : start + cfg["quality_batch_size"]]
            scores = (
                batch @ block.T
                if block.layout == torch.strided
                else torch.sparse.mm(block, batch.T.contiguous()).T.contiguous()
            )
            values, ids = canonical_topk(scores, cfg["top_n"])
            cutoff = values[:, -1:]
            tied = (scores == cutoff).sum(dim=1) > (values == cutoff).sum(dim=1)
            ties += int(tied.sum())
            values, ids = values.cpu().tolist(), ids.cpu().tolist()
            for offset, (v, indices) in enumerate(zip(values, ids)):
                qid = qids[start + offset]
                ranked = [pids[i] for i in indices]
                measured = metrics(ranked, labels[qid], cfg["top_n"])
                for metric, value in measured.items():
                    totals[metric] += value
                stream.write(
                    json.dumps(dict(query_id=qid, document_ids=ranked, scores=v, **measured)) + "\n"
                )
            del scores, values, ids, cutoff, tied
            if start % 1024 == 0:
                print(
                    f"Quality {name}: {min(start + cfg['quality_batch_size'], len(queries))}/{len(queries)} queries",
                    flush=True,
                )
    temporary.replace(path)
    result = dict(
        representation=name,
        queries=len(qids),
        documents=len(pids),
        metrics={key: value / len(qids) for key, value in totals.items()},
        rankings=str(path),
        rankings_sha256=data.digest(path),
        qrels_sha256=data.digest(data.path_value(cfg["qrels"])),
        ties_at_cutoff_queries=ties,
        tie_policy="score descending, original manifest document row ascending",
        scorer="canonical dense matmul / sparse-document x contiguous-dense-query; outside timing",
        top_n=cfg["top_n"],
    )
    save(root / f"{name}.json", result)
    return result
