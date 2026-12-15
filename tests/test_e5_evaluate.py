import copy
import math

import numpy as np
import pytest
import torch
from mteb.encoder_interface import PromptType
from mteb.evaluation.evaluators.RetrievalEvaluator import (
    DenseRetrievalExactSearch,
    RetrievalEvaluator,
)
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder
from sentence_transformers.util import cos_sim

from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.e5_evaluate import IndexedHeadEncoder, score_protocols, stage_shard


def test_graded_subsets_missing_positives_and_mteb_id_exclusion():
    task = dict(
        query_ids=["train", "held", "absent"],
        heldout_ids=["held", "absent"],
        qrels={"train": {"a": 1}, "held": {"a": 3, "b": 1}, "absent": {"missing": 1}},
        ignore_identical_ids=True,
    )
    rankings = {
        "train": {"a": 1.0, "b": 0.1},
        "held": {"held": 10.0, "b": 2.0, "a": 1.0},
        "absent": {"b": 1.0, "a": 0.1},
    }
    scores, per_query = score_protocols(task, copy.deepcopy(rankings))
    # trec_eval uses graded linear gains, not a binary relevance conversion.
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert per_query["held"] == pytest.approx(expected)
    assert per_query["absent"] == 0  # Do not drop judgments absent from the corpus.
    assert scores["heldout"]["ndcg_at_10"] == pytest.approx(expected / 2)
    for name, ids in [("full_test", task["query_ids"]), ("heldout", task["heldout_ids"])]:
        reference = RetrievalEvaluator.evaluate(
            {q: task["qrels"][q] for q in ids},
            {q: copy.deepcopy(rankings[q]) for q in ids},
            [10],
            ignore_identical_ids=True,
        )[0]["NDCG@10"]
        assert scores[name]["mteb_rounded_ndcg_at_10"] == reference
    task["heldout_ids"] = task["query_ids"]  # Official splits use the exact same queries.
    scores, _ = score_protocols(task, copy.deepcopy(rankings))
    assert scores["heldout"] == scores["full_test"]
    with pytest.raises(ValueError, match="Incomplete"):
        score_protocols(task, {"train": rankings["train"]})


def make_shard(tmp_path, side, ids, values):
    path = tmp_path / (side + ".npy")
    np.save(path, values)
    return dict(
        path=str(path),
        sha256=file_sha256(path),
        shape=list(values.shape),
        dtype=str(values.dtype),
        side=side,
        ids=ids,
    )


def test_indexed_projection_and_mteb_search_match_direct_head_with_ties(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    head = SparseAutoEncoder(input_dim=3, hidden_dim=8, k=2, k_aux=0).eval()
    # Identical and zero vectors exercise ties and cosine's zero-vector handling.
    query = np.array([[1, 0, 0], [0, 0, 0]], dtype=np.float32)
    docs = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)
    qids, dids = ["q1", "q2"], ["d4", "d3", "d2", "d1"]
    task = dict(
        shards=[
            make_shard(tmp_path, "query", qids, query),
            make_shard(tmp_path, "document", dids, docs),
        ]
    )
    indexed = IndexedHeadEncoder(task, head, tmp_path / "stage", batch_size=1)

    class Direct:
        def encode(self, sentences, *, prompt_type, **kwargs):
            values = query if prompt_type == PromptType.query else docs
            with torch.inference_mode():
                return head(
                    {"sentence_embedding": torch.from_numpy(values)}, max_active_dims=indexed.k
                )["sentence_embedding"]

        similarity = staticmethod(cos_sim)

    for k in [2, 4, 8]:
        indexed.k = k
        for side, ids in [(PromptType.query, qids), (PromptType.document, dids)]:
            torch.testing.assert_close(
                indexed.encode(ids, prompt_type=side), Direct().encode(ids, prompt_type=side)
            )
        runs = [
            DenseRetrievalExactSearch(model, encode_kwargs={}).search(
                {d: d for d in dids}, {q: q for q in qids}, top_k=2, task_name="toy"
            )
            for model in [indexed, Direct()]
        ]
        assert runs[0] == runs[1]
    with pytest.raises(ValueError, match="IDs/order"):
        indexed.encode(list(reversed(qids)), prompt_type=PromptType.query)
    spec = task["shards"][0]
    (tmp_path / "stage" / (spec["sha256"] + ".npy")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        stage_shard(spec, tmp_path / "stage")
