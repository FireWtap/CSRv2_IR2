"""Independent ranking, metric and partial-batch checks for the scoring/quality sweep."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from unittest.mock import patch

from csrv2_repro.performance import benchmark, quality


def test_canonical_ties_and_zeros():
    """Match Python lexicographic ranking with all-zero, negative and cutoff-tied scores."""
    scores = torch.tensor(
        [[0.0] * 25, [1.0, 2.0, 3.0, 4.0, 5.0] * 5, [-1.0] * 25, [9.0, 8.0] + [1.0] * 23]
    )
    values, ids = quality.canonical_topk(scores, 10)
    for row, actual in zip(scores.tolist(), ids.tolist()):
        expected = sorted(range(len(row)), key=lambda i: (-row[i], i))[:10]
        assert actual == expected
    torch.testing.assert_close(values, scores.gather(1, ids))


def test_known_metrics():
    """Check reciprocal rank and binary nDCG against hand-computed results."""
    m = quality.metrics(["wrong", "a", "b"], {"a": 1, "b": 1}, 10)
    assert m["mrr_at_10"] == 0.5
    expected = (1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
    assert m["ndcg_at_10"] == pytest.approx(expected)
    assert quality.metrics(["wrong"], {"a": 1}, 10) == dict(mrr_at_10=0, ndcg_at_10=0)


@pytest.mark.parametrize("sparse", [False, True])
def test_evaluate_partial_queries(tmp_path, sparse):
    """Evaluate each query exactly once and preserve original IDs using a partial final batch."""
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    docs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    rows = [dict(id=f"q{i}", role="query") for i in range(3)] + [
        dict(id=f"p{i}", role="document") for i in range(3)
    ]
    qrels = tmp_path / "qrels.json"
    qrels.write_text(json.dumps({"q0": {"p0": 1}, "q1": {"p1": 1}, "q2": {"p0": 1}}))
    cfg = dict(
        qrels=str(qrels), rankings_dir=str(tmp_path / "rankings"), top_n=10, quality_batch_size=2
    )
    result = quality.evaluate(cfg, rows, q, [docs.to_sparse_csr() if sparse else docs], "fixture")
    assert result["queries"] == 3 and result["metrics"]["mrr_at_10"] == 1
    output = [json.loads(s) for s in Path(result["rankings"]).read_text().splitlines()]
    assert [r["query_id"] for r in output] == ["q0", "q1", "q2"]
    assert output[2]["document_ids"] == ["p0", "p1", "p2"]
    assert len(set(output[0]["document_ids"])) == 3
    qrels.write_text(json.dumps({"q0": {"missing": 1}, "q1": {"p1": 1}, "q2": {"p0": 1}}))
    with pytest.raises(ValueError, match="Missing relevant"):
        quality.load_labels(cfg, rows)


def test_sweep_case_count():
    """The actual config requests 25 scoring cases and no synthetic repetition."""
    import tomllib

    cfg = tomllib.loads(
        (
            Path(__file__).resolve().parents[1] / "configs/performance/msmarco/scoring.toml"
        ).read_text()
    )
    benchmark.validate_config(cfg)
    assert len(benchmark.cases(cfg)) == 25
    assert cfg.get("repeat_corpus_to") is None


def test_worker_quality_outside_timed_rounds(tmp_path):
    """A small real worker saves all timing rounds and exactly one canonical quality run."""
    from csrv2_repro.performance import data

    rows = [
        dict(id=str(i), text=str(i), role=role, task="fixture")
        for role, count in (("query", 3), ("document", 7))
        for i in range(count)
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    qrels = tmp_path / "qrels.json"
    qrels.write_text(json.dumps({str(i): {"0": 1} for i in range(3)}))
    cfg = dict(
        manifest=str(manifest),
        embedding_dim=3,
        dense=dict(model="fixture"),
        dtype="float32",
        device="cpu",
        prepare_batch_size=2,
        top_n=10,
        query_batch_size=2,
        preflight_batches=1,
        search_warmup=1,
        search_rounds=3,
        marker_pairs=1,
        marker_overhead_limit=0.99,
        profile_rounds=1,
        scope="scoring",
        quality_batch_size=2,
        qrels=str(qrels),
        rankings_dir=str(tmp_path / "rankings"),
        always_mark=True,
    )
    arrays = {
        ("dense", "query"): np.ones((3, 3), dtype=np.float32),
        ("dense", "document"): np.ones((7, 3), dtype=np.float32),
    }
    path = tmp_path / "case.json"
    with (
        patch.object(data, "load_vectors", return_value=(arrays, ["fixture"])),
        patch.object(data, "provenance", return_value={}),
    ):
        benchmark.worker(
            cfg, dict(method="mrl", k=2, block_size=7, selector="dense_topk"), path, False, False
        )
    result = json.loads(path.read_text())
    assert result["status"] == "complete" and len(result["samples"]) == 3
    assert result["quality"]["queries"] == 3
    assert result["quality"]["metrics"]["mrr_at_10"] == 1
    assert all("backend_ms" in r and "selection_ms" not in r for r in result["samples"])
