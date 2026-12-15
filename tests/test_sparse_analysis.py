"""Unit tests for E12 sparse mechanisms and interpretability metrics."""

from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from csrv2_repro.sparse_analysis import (
    SparseAnalysisHead,
    analyze_dead_and_hub_neurons,
    analyze_interpretability,
    cluster_nmi_and_purity,
    exact_gpu_topk_search,
    gini_coefficient,
    log_odds_distinctive_terms,
    normalized_entropy,
)


def _make_heads(d_in=16, d_hid=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(d_hid, d_in, generator=g) * 0.2
    pre_b = torch.randn(d_in, generator=g) * 0.05
    lat_b = torch.randn(d_hid, generator=g) * 0.05
    sae = SparseAnalysisHead("test_sae", "csrv2_linear", w, pre_bias=pre_b, latent_bias=lat_b)
    splade = SparseAnalysisHead("test_splade", "linear_splade", w, bias=lat_b)
    return sae.eval(), splade.eval()


def test_gini_and_entropy_bounds():
    assert abs(gini_coefficient(np.array([5, 5, 5, 5])) - 0.0) < 1e-12
    assert abs(gini_coefficient(np.array([0, 0, 0, 10])) - 0.75) < 1e-12
    assert gini_coefficient(np.array([0, 0, 0])) == 0.0
    assert abs(normalized_entropy(np.array([1, 1, 1, 1])) - 1.0) < 1e-12
    assert abs(normalized_entropy(np.array([10, 0, 0, 0])) - 0.0) < 1e-12


def test_cluster_nmi_and_purity_including_negative_zero_vector_cluster():
    y = np.array([0, 0, 1, 1, 2, 2])
    c_perfect = np.array([10, 10, 20, 20, 30, 30])
    res = cluster_nmi_and_purity(y, c_perfect)
    assert abs(res["nmi"] - 1.0) < 1e-12
    assert abs(res["purity"] - 1.0) < 1e-12

    c_with_neg = np.array([-1, 0, 1, 1, 2, -1])
    res2 = cluster_nmi_and_purity(y, c_with_neg)
    assert 0.0 <= res2["nmi"] <= 1.0
    assert 0.0 <= res2["purity"] <= 1.0


def test_encode_from_top_pre_matches_direct_masked_encode():
    sae, splade = _make_heads(d_in=16, d_hid=32, seed=7)
    g = torch.Generator().manual_seed(99)
    x = F.normalize(torch.randn(25, 16, generator=g), dim=-1)
    mask_idx = torch.tensor([0, 3, 7, 11, 15, 22], dtype=torch.long)
    mask_bool = torch.zeros(32, dtype=torch.bool)
    mask_bool[mask_idx] = True
    k = 4
    top_cap = k + len(mask_idx)

    for head in (sae, splade):
        pre = head.preactivations(x)
        top_v, top_i = pre.topk(top_cap, dim=-1, sorted=True)
        for mode in ("none", "post_topk", "pre_topk"):
            direct = head.encode(x, k, mask_idx if mode != "none" else None, mode)
            fast = head.encode_from_top_pre(
                top_v, top_i, k, mask_bool if mode != "none" else None, mode
            )
            torch.testing.assert_close(fast, direct, rtol=0, atol=1e-6)
            if mode != "none":
                assert (fast[:, mask_idx] == 0).all()
            assert (fast.count_nonzero(dim=1) <= k).all()


def test_dead_and_hub_analysis_matches_exact_counts():
    sae, splade = _make_heads(d_in=16, d_hid=32, seed=3)
    rng = np.random.RandomState(5)
    t1_q = rng.randn(6, 16).astype(np.float32)
    t1_d = rng.randn(20, 16).astype(np.float32)
    t2_q = rng.randn(4, 16).astype(np.float32)
    t2_d = rng.randn(15, 16).astype(np.float32)
    for arr in (t1_q, t1_d, t2_q, t2_d):
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    arrays = {"TaskA": (t1_q, t1_d), "TaskB": (t2_q, t2_d)}

    for head in (sae, splade):
        report, df_by_k, doc_df_task = analyze_dead_and_hub_neurons(
            head, arrays, ["TaskA", "TaskB"], [2, 4, 8], batch_size=7, device=torch.device("cpu")
        )
        all_d = torch.from_numpy(np.concatenate([t1_d, t2_d], axis=0))
        for k in (2, 4, 8):
            z = head.encode(all_d, k)
            expected_df = (z > 0).sum(dim=0).numpy()
            np.testing.assert_array_equal(df_by_k[k], expected_df)
            assert report["per_k"][str(k)]["doc_dead_count"] == int((expected_df == 0).sum())
            assert report["per_k"][str(k)]["doc_alive_count"] == int((expected_df > 0).sum())
        if head.kind == "linear_splade":
            assert "natural" in report["per_k"]
            z_nat = head.encode(all_d, None)
            expected_nat_dead = int(((z_nat > 0).sum(dim=0) == 0).sum())
            assert report["per_k"]["natural"]["doc_dead_count"] == expected_nat_dead


def test_exact_gpu_topk_search_excludes_identical_ids():
    q = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    d = torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 1.0, 0.0]])
    rankings = exact_gpu_topk_search(
        q,
        d,
        query_ids=["d0", "d2"],
        corpus_ids=["d0", "d1", "d2"],
        similarity="cosine",
        ignore_identical_ids=True,
        top_k=2,
        doc_chunk=2,
    )
    assert "d0" not in rankings["d0"]
    assert list(rankings["d0"].keys())[0] == "d1"
    assert "d2" not in rankings["d2"]
    assert list(rankings["d2"].keys())[0] == "d1"


def test_log_odds_distinctive_terms_ranks_topic_word_first():
    group = Counter({"cancer": 18, "tumor": 15, "study": 10, "paper": 5})
    bg = Counter({"cancer": 25, "tumor": 20, "study": 500, "paper": 600, "linux": 400})
    top = log_odds_distinctive_terms(group, bg, group_total=20, bg_total=1000, top_n=4)
    assert top[0]["term"] in {"cancer", "tumor"}
    assert top[1]["term"] in {"cancer", "tumor"}
    assert top[0]["z_score"] > top[-1]["z_score"]


def test_analyze_interpretability_end_to_end_synthetic():
    sae, _ = _make_heads(d_in=16, d_hid=32, seed=11)
    rng = np.random.RandomState(13)
    # Build two clearly separated synthetic task clusters.
    c0 = np.zeros(16, dtype=np.float32)
    c0[0] = 1.0
    c1 = np.zeros(16, dtype=np.float32)
    c1[1] = 1.0
    t0_d = c0 + 0.15 * rng.randn(30, 16).astype(np.float32)
    t0_q = c0 + 0.15 * rng.randn(4, 16).astype(np.float32)
    t1_d = c1 + 0.15 * rng.randn(30, 16).astype(np.float32)
    t1_q = c1 + 0.15 * rng.randn(4, 16).astype(np.float32)
    for arr in (t0_d, t0_q, t1_d, t1_q):
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    arrays = {"Bio": (t0_q, t0_d), "Tech": (t1_q, t1_d)}
    tasks_meta = {
        "Bio": {
            "query_ids": [f"bq{i}" for i in range(4)],
            "corpus_ids": [f"bd{i}" for i in range(30)],
            "qrels": {f"bq{i}": {f"bd{j}": 1 for j in range(6)} for i in range(4)},
            "ignore_identical_ids": False,
        },
        "Tech": {
            "query_ids": [f"tq{i}" for i in range(4)],
            "corpus_ids": [f"td{i}" for i in range(30)],
            "qrels": {f"tq{i}": {f"td{j}": 1 for j in range(6)} for i in range(4)},
            "ignore_identical_ids": False,
        },
    }
    task_texts = {
        "Bio": {
            "queries": {f"bq{i}": "cancer tumor therapy clinical trial" for i in range(4)},
            "corpus": {f"bd{i}": "cancer tumor therapy clinical trial oncology" for i in range(30)},
        },
        "Tech": {
            "queries": {f"tq{i}": "linux kernel bash shell filesystem" for i in range(4)},
            "corpus": {f"td{i}": "linux kernel bash shell filesystem ubuntu" for i in range(30)},
        },
    }
    _, _, doc_df_task = analyze_dead_and_hub_neurons(
        sae, arrays, ["Bio", "Tech"], [2, 16], batch_size=8, device=torch.device("cpu")
    )
    res = analyze_interpretability(
        sae,
        tasks_meta,
        arrays,
        task_texts,
        ["Bio", "Tech"],
        doc_df_task,
        interp_ks=[2],
        batch_size=8,
        device=torch.device("cpu"),
    )
    assert res["inverse_fine_qrels_micro_clusters"]["2"]["n_micro_clusters_ge5_pos"] == 8
    assert res["forward_query_positive_alignment"]["2"]["total_positive_pairs"] == 48
    assert "2" in res["forward_panel_monosemanticity"]
    assert len(res["forward_panel_monosemanticity"]["2"]["qualitative_profiles"]) > 0

