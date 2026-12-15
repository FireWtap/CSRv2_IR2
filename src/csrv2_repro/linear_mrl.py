"""Frozen-vector linear MRL: averaged multi-positive query-to-document InfoNCE."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LinearMRL(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.hidden_dim = dimension  # Interface for the audited cached evaluator.
        self.projection = nn.Linear(dimension, dimension, bias=False)
        with torch.no_grad():
            self.projection.weight.copy_(torch.eye(dimension))

    def forward(self, features, max_active_dims=None):
        if isinstance(features, dict):
            z = self.projection(features['sentence_embedding'])
            if max_active_dims is not None:
                # Zero padding lets the existing evaluator keep a fixed allocation.
                z = F.pad(z[:, :max_active_dims], (0, z.shape[1] - max_active_dims))
            return {'sentence_embedding': z}
        return self.projection(features)


def initialize_projection(model, initialization):
    if initialization == 'identity':
        with torch.no_grad():
            model.projection.weight.copy_(torch.eye(model.hidden_dim, device=model.projection.weight.device))
    elif initialization == 'orthogonal':
        nn.init.orthogonal_(model.projection.weight)
    else:
        raise ValueError('unknown projection initialization')


def mrl_loss(queries, documents, positives, dimensions, temperature, *, return_components=False):
    """Uniform average over positive log probabilities, then queries and prefixes.

    Reduces exactly to ordinary in-batch cross entropy when each query has one
    positive. Documents must be deduplicated before this function. All known
    relevant documents present in the batch are positives, even when sampled by
    a different query. Unjudged in-batch documents are assumed negatives.
    """
    if temperature <= 0 or not dimensions or min(dimensions) < 1:
        raise ValueError('invalid temperature or dimensions')
    if max(dimensions) > queries.shape[1] or queries.shape[1] != documents.shape[1]:
        raise ValueError('prefix exceeds embedding width')
    if positives.dtype != torch.bool or positives.shape != (len(queries), len(documents)):
        raise ValueError('invalid positive mask')
    if not positives.any(1).all():
        raise ValueError('every query must have an available positive')
    losses = []
    for k in dimensions:
        q = F.normalize(queries[:, :k], dim=1)
        d = F.normalize(documents[:, :k], dim=1)
        logp = F.log_softmax(q @ d.T / temperature, dim=1)
        losses.append(-(logp * positives).sum(1).div(positives.sum(1)).mean())
    components = torch.stack(losses)
    return (components.mean(), components) if return_components else components.mean()


def training_queries(dataset):
    """Only training queries with at least one positive document in the corpus."""
    result = {}
    for task in dataset.tasks:
        corpus = set(dataset.document_ids(task))
        result[task] = {
            q: tuple(d for d, grade in dataset.judgments(task, q).items()
                     if grade > 0 and d in corpus)
            for q in dataset.query_ids(task)
        }
        result[task] = {q: ds for q, ds in result[task].items() if ds}
    return result


def epoch_batches(pool, batch_size, seed, epoch):
    """One positive per query per epoch; task-local negatives, no singleton tail."""
    rng = np.random.default_rng([seed, epoch])
    batches = []
    for task, queries in pool.items():
        ids = list(queries)
        rng.shuffle(ids)
        chunks = [ids[i:i + batch_size] for i in range(0, len(ids), batch_size)]
        if len(chunks) > 1 and len(chunks[-1]) == 1:
            chunks[-2].extend(chunks.pop())
        for qids in chunks:
            sampled = [queries[q][int(rng.integers(len(queries[q])))] for q in qids]
            dids = list(dict.fromkeys(sampled))
            if len(dids) < 2:
                # No usable in-batch negatives; never invent a false positive.
                continue
            batches.append((task, qids, dids))
    rng.shuffle(batches)
    return batches


def batch_vectors(dataset, task, qids, dids, device):
    queries = torch.from_numpy(np.stack([dataset.query_vector(task, q) for q in qids]))
    documents = torch.from_numpy(np.stack([dataset.document_vector(task, d) for d in dids]))
    positives = torch.from_numpy(dataset.positive_mask(
        [(task, q) for q in qids], [(task, d) for d in dids]))
    return queries.to(device), documents.to(device), positives.to(device)


def augment_candidates(batches, pool, target, seed, epoch):
    """Preserve query batches/primary positives; add distinct train-derived documents."""
    rng = np.random.default_rng([seed, epoch, 44033])
    documents = {task: sorted({d for ds in queries.values() for d in ds})
                 for task, queries in pool.items()}
    result = []
    for task, qids, dids in batches:
        seen = set(dids)
        available = [d for d in documents[task] if d not in seen]
        count = min(max(0, target-len(dids)), len(available))
        extra = rng.choice(available, count, replace=False).tolist() if count else []
        result.append((task, qids, dids + extra))
    return result
