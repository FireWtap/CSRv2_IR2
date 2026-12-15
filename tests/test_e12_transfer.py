"""Small deterministic tests for both E12 follow-ups, independent of Snellius."""

import numpy as np
import pytest

from csrv2_repro.e12_benchmark import (
    compile_search,
    validate,
    InvertedIndex,
    scan,
    check_scores,
    metrics,
    measure,
)
from csrv2_repro.e12_run import conditions, deltas
from csrv2_repro.e12_transfer import (
    frequency,
    profiles,
    top,
    distribution,
    compare,
    shuffled_pairs,
    dense_centroids,
    text_key,
)


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    return compile_search(tmp_path_factory.mktemp("build"))[0]


def codes(x, cap):
    ix = np.argsort(-x, axis=1, kind="stable")[:, :cap].copy().astype(np.int32)
    return ix, np.take_along_axis(x, ix, axis=1).astype(np.float32)


def dense_ref(x, k, mask, replace, cosine):
    z = x.copy()
    if replace:
        z[:, mask] = -1
    j = np.argsort(-z, axis=1, kind="stable")[:, k:]
    np.put_along_axis(z, j, 0, axis=1)
    z[:, mask] = 0
    if cosine:
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    return z


@pytest.mark.parametrize("cosine", [True, False])
@pytest.mark.parametrize("replace", [True, False])
@pytest.mark.parametrize("k", [2, 16, 64])
def test_exact_against_raw_dense(lib, k, replace, cosine):
    rng = np.random.default_rng(42)
    x = rng.random((483, 192), dtype=np.float32)
    y = rng.random((12, 192), dtype=np.float32)
    x[:8] = 0
    y[:2] = 0
    x[10] = x[9]
    mask = np.arange(192) < 100
    docs = codes(x, k + 100)
    queries = codes(y, k + 100)
    validate(docs, 192, k + 100)
    index = InvertedIndex(lib, docs, k, mask, replace, cosine)
    di = dense_ref(x, k, mask, replace, cosine)
    qi = dense_ref(y, k, mask, replace, cosine)
    dense = qi @ di.T
    result, vals, work, t = index.search(queries, np.arange(len(y)))
    check_scores(dense, result, vals)
    expected = scan(docs, queries, k, mask, replace, cosine)
    np.testing.assert_allclose(expected, dense, atol=1e-5, rtol=1e-5)
    np.testing.assert_equal(result[0], np.arange(10))
    np.testing.assert_equal(work, (qi > 0) @ (di > 0).sum(axis=0))
    assert index.size == 8 * (len(mask) + 1 + np.count_nonzero(di))
    assert index.zeros == int((di.max(axis=1) == 0).sum())
    assert np.all(t > 0)
    assert np.array_equal(result, np.argsort(-expected, axis=1, kind="stable")[:, :10])


def test_sparse_zero_padding_ties(lib):
    x = np.eye(20, dtype=np.float32)
    x[12] = x[17]
    ix = InvertedIndex(lib, codes(x, 2), 2, np.zeros(20, bool), False, True)
    result, vals, work, _ = ix.search(codes(x, 2), [17, 19, 1])
    assert result[0].tolist() == [12, 17, 0, 1, 2, 3, 4, 5, 6, 7]
    assert work.tolist() == [2, 1, 1]
    assert vals[0].tolist() == [1, 1] + [0] * 8
    empty = InvertedIndex(lib, codes(x, 2), 2, np.ones(20, bool), False, False)
    assert empty.zeros == 20
    assert empty.search(codes(x, 2), [3])[0][0].tolist() == list(range(10))


def test_invalid_input():
    idx, val = codes(np.eye(11), 2)
    with pytest.raises(ValueError):
        validate((idx, val), 9, 2)
    val[0, 0] = np.nan
    with pytest.raises(ValueError):
        validate((idx, val), 11, 2)


def test_relevance():
    scores = metrics(np.tile(np.arange(10), (3, 1)), [{1, 2}, {0}, {11}])
    assert scores[:, 0].tolist() == [50, 100, 0]
    assert scores[0, 1] == pytest.approx(100 * (1 / np.log2(3) + 0.5) / (1 + 1 / np.log2(3)))
    assert scores[1:, 1].tolist() == [100, 0]


def test_cross_domain():
    rng = np.random.default_rng(22)
    x = rng.random((1024, 50))
    d = codes(x, 8)
    q = codes(x[:20], 8)
    cfg = dict(seed=42, width=50, mask=4, profile_size=4)
    dup = np.arange(len(x)) < 6
    stats, panel = distribution(d, d, q, [{i} for i in range(20)], dup, 4, cfg)
    assert stats["top100_overlap"] == 4 and stats["df_spearman"] == pytest.approx(1)
    assert stats["positive_pair_overlap"] == 1
    assert (panel["target_ids"] >= 6).all()
    ids = profiles(d, 4, 50, panel["features"], 4, dup)
    ref = dense_ref(x, 4, np.zeros(50, bool), False, False)
    ref[dup] = 0
    for j, f in enumerate(panel["features"]):
        np.testing.assert_equal(ids[j], np.argsort(-ref[:, f])[:4])
    np.testing.assert_equal(frequency(d, 4, 50, dup), (ref > 0).sum(axis=0))
    assert text_key("Aa b\n") == text_key("aa  B")
    assert top(np.array([1, 4, 4]), 1)[0] == 1


def test_controls_and_centroids(tmp_path):
    p = shuffled_pairs(35, 100, 12)
    assert (p != np.arange(35)).all() and (np.sort(p) == np.arange(35)).all()
    assert compare(np.eye(35), p, 12)["lift"] == 1.0
    x = np.random.default_rng(2).normal(size=(12, 2560)).astype(np.float32)
    paths = [tmp_path / "a.npy", tmp_path / "b.npy"]
    np.save(paths[0], x[:7])
    np.save(paths[1], x[7:])
    ids = np.array([[0, 6, 7], [11, 7, 3]])
    actual = dense_centroids(paths, ids)
    target = x[ids].mean(axis=1)
    np.testing.assert_allclose(
        actual, target / np.linalg.norm(target, axis=1, keepdims=True), atol=1e-6
    )


def test_all_conditions(lib):
    rng = np.random.default_rng(42)
    d = codes(rng.random((500, 32)), 10)
    q = codes(rng.random((60, 32)), 10)
    cfg = dict(mask=6, seed=1227, repeats=3, latency_queries=20, warmup=4, bootstrap=100)
    df = frequency(d, 4, 32)
    results = {}
    for c, (m, r) in conditions(df, cfg).items():
        row, raw = measure(lib, d, q, [{i} for i in range(60)], 4, m, r, True, cfg, np.arange(60))
        values = (np.median(raw["latency_us"], axis=0), *raw["scores"].T)
        results[c] = (row, values)
        deltas(row, results["baseline"][0], values, results["baseline"][1], cfg)
        assert raw["latency_us"].shape == (3, 20)
        assert m.sum() == (0 if c == "baseline" else 6)
    assert results["baseline"][0]["mrr10_delta_ci95"] == [0, 0]
    assert results["hub_drop"][0]["index_bytes_pct_change"] < 0
    assert results["hub_replace"][0]["index_bytes_pct_change"] == 0


def test_semantic_profile_pairing(tmp_path):
    import json
    from csrv2_repro.e12_transfer import semantic

    rng = np.random.default_rng(42)
    x = rng.random((64, 2560), dtype=np.float32)
    np.save(tmp_path / "dense_document.npy", x)
    ids = np.arange(64).reshape(16, 4)
    texts = [f"topic{i // 4} section{i // 4} other" for i in range(64)]
    with (tmp_path / "manifest.jsonl").open("w") as f:
        f.write("{}\n" * 6980)
        for t in texts:
            f.write(json.dumps({"text": t}) + "\n")
    data = {
        "tasks": {"a": {"shards": [{"path": tmp_path / "dense_document.npy", "side": "document"}]}}
    }
    cfg = dict(inputs_dir=tmp_path, artifact_dir=tmp_path, permutations=5, seed=12)
    panel = dict(features=np.arange(16), source_ids=ids, target_ids=ids)
    [result] = semantic(cfg, [panel], texts, data, ["a"])
    assert result["tfidf_cosine"]["same_feature"] == pytest.approx(1.0)
    assert result["tfidf_cosine"]["lift"] > 0.9
    assert result["qwen_centroid_cosine"]["same_feature"] == pytest.approx(1.0)
    assert result["qwen_centroid_cosine"]["lift"] > 0


def test_independent_rescoring():
    import pytrec_eval
    import runpy
    from pathlib import Path

    collect = runpy.run_path(str(Path(__file__).parents[1] / "scripts/collect_e12_transfer.py"))
    qids = ["10", "20", "30"]
    pids = [str(i) for i in range(20)]
    rels = [{2, 5}, {11}, {10, 12, 16, 19}]
    qrels = {q: {pids[j]: 1 for j in rr} for q, rr in zip(qids, rels)}
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"recip_rank", "ndcg_cut.10"})
    ids = np.stack([np.arange(10), np.arange(10), np.arange(16, 6, -1)])
    np.testing.assert_allclose(collect["rescore"](ids, qids, pids, ev), metrics(ids, rels))


def test_projection(tmp_path):
    import torch
    from csrv2_repro.e12_project import project

    x = np.random.default_rng(10).normal(size=(9, 2560)).astype(np.float32)
    project(lambda x: x, [x[:3], x[3:]], tmp_path / "sample", 9, 6, 2)
    vals, ids = torch.from_numpy(x).topk(6)
    np.testing.assert_equal(np.load(tmp_path / "sample_ids.npy"), ids.numpy())
    np.testing.assert_equal(np.load(tmp_path / "sample_values.npy"), vals.numpy())
