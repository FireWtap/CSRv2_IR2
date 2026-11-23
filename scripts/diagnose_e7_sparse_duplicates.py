"""Measure sparse-query scoring with and without repeated document vectors."""

import hashlib
from collections.abc import Callable

import numpy as np
import torch

from csrv2_repro import e7_profiling as e7
from diagnose_e7_postings import query_features
from diagnose_e7_sparse_overlap import contributed_products, timed_score


def duplicate_corpora(
    rows: list[e7.TextRow], document_count: int, seed: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """Choose distinct cache rows and map each corpus to positions in that sample."""
    documents = [row for row in rows if row["role"] == "document"]
    tasks = np.asarray([row["task"] for row in documents])
    first_by_text: dict[str, int] = {}
    for index, row in enumerate(documents):
        first_by_text.setdefault(row["text"].strip(), index)
    if document_count % 4 or not 4 <= document_count <= len(first_by_text):
        raise ValueError("Expected a document count divisible by four within the distinct corpus")

    rng = np.random.default_rng(seed)
    distinct = rng.choice(list(first_by_text.values()), document_count, replace=False)
    # Random within each task. Round-robin allocation keeps every shard the same
    # size and balances each task count to within one document across shards.
    by_task = np.argsort(tasks[distinct], kind="stable")
    positions = {"distinct": np.arange(document_count)}
    for shard in range(4):
        repeated = np.tile(by_task[shard::4], 4)
        rng.shuffle(repeated)
        positions[f"repeated_{shard + 1}"] = repeated

    metadata = {}
    for name, indices in positions.items():
        cache_rows = distinct[indices]
        names, counts = np.unique(tasks[cache_rows], return_counts=True)
        metadata[name] = dict(
            documents=len(indices), distinct_documents=len(np.unique(cache_rows)),
            task_counts=dict(zip(names.tolist(), counts.tolist())),
            corpus_indices_sha256=hashlib.sha256(cache_rows.astype("<i8", copy=False)).hexdigest(),
        )
    return distinct, positions, metadata


def select_csr_rows(matrix: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather and repeat encoded CSR rows without densifying or recomputing them."""
    offsets = matrix.crow_indices().long()
    starts = offsets[rows]
    lengths = offsets[rows + 1] - starts
    pointers = torch.cat((offsets.new_zeros(1), lengths.cumsum(0)))
    nnz = int(pointers[-1])
    positions = torch.repeat_interleave(starts - pointers[:-1], lengths, output_size=nnz)
    positions += torch.arange(nnz, device=matrix.device)
    return torch.sparse_csr_tensor(
        pointers, matrix.col_indices()[positions], matrix.values()[positions],
        size=(len(rows), matrix.shape[1]),
    )


def duplicate_cases(
    queries: torch.Tensor, docs: list[torch.Tensor], positions: dict[str, np.ndarray],
    to_int32: Callable[[torch.Tensor], torch.Tensor],
    query_batch: Callable[[torch.Tensor, int], torch.Tensor],
) -> dict:
    """Time one native CSR product per case on real batches with fixed queries."""
    base = e7.join_csr_rows(docs)
    docs.clear()
    corpora, selections = {}, {}
    for name, indices in positions.items():
        selection = torch.as_tensor(indices, device=base.device)
        rows = base if name == "distinct" else select_csr_rows(base, selection)
        corpora[name] = to_int32(rows.transpose(0, 1).to_sparse_csr())
        selections[name] = selection
    del rows

    frequencies = {name: corpus.crow_indices().diff().long() for name, corpus in corpora.items()}
    torch.testing.assert_close(
        sum(frequencies[name] for name in corpora if name != "distinct"),
        4 * frequencies["distinct"],
    )
    warmup_starts = (0, 2048, 3072)
    for start in (0, 3072):
        probe = query_batch(queries, start)[:4]
        expected = e7.score_block(base, probe).T
        sparse = to_int32(probe.to_sparse_csr())
        for name, corpus in corpora.items():
            actual = torch.sparse.mm(sparse, corpus).to_dense()
            torch.testing.assert_close(actual, expected[:, selections[name]], atol=1e-6, rtol=1e-5)
    del base, actual, expected, selections
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    names = tuple(corpora)
    batches = []
    for round_index, start in enumerate((*warmup_starts, *range(0, len(queries), 512))):
        batch = query_batch(queries, start)
        operand = to_int32(batch.to_sparse_csr())
        feature_ids, weights = query_features(batch, 64)
        offset = round_index % len(names)
        records = {}
        for name in names[offset:] + names[:offset]:
            products = contributed_products(frequencies[name], feature_ids, weights)
            records[name] = dict(products=products, **timed_score(
                lambda: torch.sparse.mm(operand, corpora[name])
            ))
        repeated_products = sum(records[name]["products"] for name in names[1:])
        assert repeated_products == 4 * records["distinct"]["products"]
        if all("stored_scores" in record for record in records.values()):
            repeated_scores = sum(records[name]["stored_scores"] for name in names[1:])
            assert repeated_scores == 4 * records["distinct"]["stored_scores"]
        batches.append(dict(query_start=start, warmup=round_index < len(warmup_starts), variants=records))
    return dict(batches=batches, verified_queries_per_corpus=8, search_blocks=1, k=64)
