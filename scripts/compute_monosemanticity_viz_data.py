"""Compute dense Qwen3-4B baseline and detailed monosemanticity visualization data for E12.

Outputs compact JSON to results/E12/monosemanticity_visual_data.json containing:
  1. Raw Dense Qwen3-4B coordinate baseline (150 sampled coordinates): within-task dense
     coherence lift, top-50 task purity & balanced entropy, and peak Monroe log-odds z-score.
  2. Full 150-neuron distributions (coherence lift, balanced entropy, purity, peak log-odds z)
     at k=2 for CSRv2 (released), CSRv2-linear, and SPLADE-linear.
  3. Within-task 75x75 document dense-cosine block matrices (5 distinct concepts x 15 top docs
     within FiQA2018) for Dense Qwen3-4B, CSRv2 (released), CSRv2-linear, and SPLADE-linear.
  4. Balanced 24-neuron (3 per task x 8 tasks) x 8-domain activation fingerprint matrices with
     Monroe log-odds terms for CSRv2 (released), CSRv2-linear, and SPLADE-linear at k=2.
  5. Six diverse Concept Card profiles per model (top-6 terms + exact z-scores + 8-domain rates).
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from csrv2_repro.common import load_config, write_json
from csrv2_repro.selected_model_handoff import checked_index
from csrv2_repro.sparse_analysis import (
    load_sparse_head,
    log_odds_distinctive_terms,
    normalized_entropy,
    tokenize_doc_set,
)

logger = logging.getLogger(__name__)


def load_corpus_only(index: dict, task_names: list[str]) -> dict[str, np.ndarray]:
    """Load corpus embedding shards directly (contiguous fp32) per task."""
    out = {}
    for name in task_names:
        parts = []
        for s in index["tasks"][name]["shards"]:
            if s["side"] == "document":
                parts.append(np.load(s["path"], allow_pickle=False))
        out[name] = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    return out


def compute_random_task_baselines(arrays: dict[str, np.ndarray], task_names: list[str]) -> dict[str, float]:
    rng = np.random.RandomState(42)
    out = {}
    for name in task_names:
        d = arrays[name]
        draws = []
        for _ in range(50):
            idx = rng.choice(len(d), size=min(20, len(d)), replace=False)
            v = d[idx].astype(np.float32)
            v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            g = v @ v.T
            m = len(v)
            draws.append(float((g.sum() - m) / (m * (m - 1))))
        out[name] = float(np.mean(draws))
    return out


def top_m_stream_for_columns(
    arrays: dict[str, np.ndarray],
    task_names: list[str],
    col_ids: list[int],
    head=None,
    k: int = 2,
    top_g: int = 50,
    top_m_modal: int = 20,
    modal_task_for_col: list[int] | None = None,
    batch_size: int = 4096,
):
    """Stream through all 8 corpora to collect top-50 global & top-20 modal-task docs per feature."""
    n_cols = len(col_ids)
    col_t = torch.tensor(col_ids, dtype=torch.long)
    best_v = np.full((n_cols, top_g), -1e9, dtype=np.float32)
    best_t = np.full((n_cols, top_g), -1, dtype=np.int16)
    best_r = np.full((n_cols, top_g), -1, dtype=np.int32)

    if modal_task_for_col is not None:
        m_v = np.full((n_cols, top_m_modal), -1e9, dtype=np.float32)
        m_r = np.full((n_cols, top_m_modal), -1, dtype=np.int32)
    else:
        m_v = m_r = None

    with torch.inference_mode():
        for t_idx, name in enumerate(task_names):
            d_arr = arrays[name]
            for s in range(0, len(d_arr), batch_size):
                chunk = d_arr[s : s + batch_size]
                if head is None:
                    sub = chunk[:, col_ids]
                else:
                    x = torch.from_numpy(chunk).float()
                    z = head.encode(x, k)
                    sub = z[:, col_t].numpy()
                rows_abs = np.arange(s, s + len(chunk), dtype=np.int32)
                for c_i in range(n_cols):
                    vals = sub[:, c_i]
                    if head is not None:
                        mask = vals > 0
                        if not np.any(mask):
                            continue
                        p_vals = vals[mask]
                        p_rows = rows_abs[mask]
                    else:
                        p_vals = vals
                        p_rows = rows_abs
                    if p_vals.max() > best_v[c_i, -1]:
                        cat_v = np.concatenate([best_v[c_i], p_vals])
                        cat_t = np.concatenate([best_t[c_i], np.full(len(p_vals), t_idx, dtype=np.int16)])
                        cat_r = np.concatenate([best_r[c_i], p_rows])
                        ord_i = np.argsort(-cat_v)[:top_g]
                        best_v[c_i] = cat_v[ord_i]
                        best_t[c_i] = cat_t[ord_i]
                        best_r[c_i] = cat_r[ord_i]
                    if modal_task_for_col is not None and modal_task_for_col[c_i] == t_idx and p_vals.max() > m_v[c_i, -1]:
                        cat_v = np.concatenate([m_v[c_i], p_vals])
                        cat_r = np.concatenate([m_r[c_i], p_rows])
                        ord_i = np.argsort(-cat_v)[:top_m_modal]
                        m_v[c_i] = cat_v[ord_i]
                        m_r[c_i] = cat_r[ord_i]
    return best_v, best_t, best_r, m_v, m_r


def eval_feature_metrics(
    col_ids: list[int],
    best_v: np.ndarray,
    best_t: np.ndarray,
    best_r: np.ndarray,
    arrays: dict[str, np.ndarray],
    task_names: list[str],
    tasks_meta: dict[str, dict],
    task_texts: dict[str, dict],
    global_bg: Counter,
    total_docs: int,
    rand_coh: dict[str, float],
    m_v: np.ndarray | None = None,
    m_r: np.ndarray | None = None,
    modal_task_override: list[int] | None = None,
    per_task_df_mat: np.ndarray | None = None,
    task_doc_counts: np.ndarray | None = None,
) -> list[dict]:
    """Compute coherence lift, purity, entropy, and Monroe log-odds terms for each feature."""
    records = []
    for c_i, fid in enumerate(col_ids):
        valid = best_r[c_i] >= 0
        g_t = best_t[c_i][valid]
        g_r = best_r[c_i][valid]
        if len(g_r) < 10:
            continue

        # Determine modal task & purity/entropy.
        if per_task_df_mat is not None and task_doc_counts is not None:
            raw_c = per_task_df_mat[:, fid].astype(np.float64)
            bal_c = raw_c / task_doc_counts
            m_tidx = modal_task_override[c_i] if modal_task_override is not None else int(np.argmax(bal_c))
            purity_raw = float(raw_c.max() / raw_c.sum()) if raw_c.sum() > 0 else 0.0
            ent_bal = normalized_entropy(bal_c)
            top50_purity = float(np.bincount(g_t, minlength=len(task_names)).max() / len(g_t))
            top50_ent = normalized_entropy(np.bincount(g_t, minlength=len(task_names)).astype(np.float64))
            per_task_rates = {task_names[t]: float(bal_c[t]) for t in range(len(task_names))}
            doc_df = int(raw_c.sum())
        else:
            # For dense raw coords (no binary DF): use top-50 task distribution.
            tc = np.bincount(g_t, minlength=len(task_names)).astype(np.float64)
            m_tidx = int(np.argmax(tc))
            purity_raw = float(tc.max() / tc.sum())
            ent_bal = normalized_entropy(tc / task_doc_counts) if task_doc_counts is not None else normalized_entropy(tc)
            top50_purity = purity_raw
            top50_ent = normalized_entropy(tc)
            per_task_rates = {task_names[t]: float(tc[t] / tc.sum()) for t in range(len(task_names))}
            doc_df = int(total_docs)

        m_task = task_names[m_tidx]

        # Within-task dense coherence lift (on top-20 docs inside modal task).
        if m_r is not None and m_v is not None:
            rows_coh = m_r[c_i][m_r[c_i] >= 0]
        else:
            # Take top-20 activating docs within modal task directly from the dense task array!
            rows_coh = g_r[g_t == m_tidx][:20]
        coh = lift = None
        if len(rows_coh) >= 5:
            vecs = arrays[m_task][rows_coh].astype(np.float32)
            vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            gram = vecs @ vecs.T
            mc = len(vecs)
            coh = float((gram.sum() - mc) / (mc * (mc - 1)))
            lift = coh - rand_coh[m_task]

        # Monroe log-odds distinctive terms on top-50 global activating docs.
        term_counts: Counter = Counter()
        for t_i, r_i in zip(g_t.tolist(), g_r.tolist()):
            tn = task_names[t_i]
            did = tasks_meta[tn]["corpus_ids"][r_i]
            term_counts.update(tokenize_doc_set(task_texts[tn]["corpus"][did]))
        terms = log_odds_distinctive_terms(term_counts, global_bg, len(g_r), total_docs, top_n=8)
        peak_z = float(terms[0]["z_score"]) if terms else 0.0
        mean_top5_z = float(np.mean([t["z_score"] for t in terms[:5]])) if terms else 0.0

        records.append({
            "feature": int(fid),
            "doc_df": doc_df,
            "modal_task": m_task,
            "task_purity_raw": purity_raw,
            "task_entropy_balanced": ent_bal,
            "top50_purity": top50_purity,
            "top50_entropy": top50_ent,
            "coherence": coh,
            "coherence_lift": lift,
            "peak_log_odds_z": peak_z,
            "mean_top5_log_odds_z": mean_top5_z,
            "top_terms": terms[:6],
            "per_task_rates": per_task_rates,
        })
    return records


def build_within_task_block_matrix(
    task_name: str,
    d_arr: np.ndarray,
    corpus_ids: list[str],
    corpus_texts: dict[str, str],
    task_bg: Counter,
    head=None,
    k: int = 2,
    n_concepts: int = 5,
    docs_per_concept: int = 15,
    seed: int = 42,
) -> dict:
    """Select 5 distinct concepts inside one task and compute their 75x75 dense cosine matrix."""
    n_docs = len(d_arr)
    rng = np.random.RandomState(seed)

    if head is None:
        # Dense Qwen3-4B baseline: pick 5 coordinates with highest positive tail variance / random diverse axes.
        cand_ids = rng.choice(d_arr.shape[1], size=40, replace=False).tolist()
        selected = []
        used_docs: set[int] = set()
        for cid in cand_ids:
            vals = d_arr[:, cid]
            order = np.argsort(-vals)
            chosen_docs = [int(i) for i in order[:60] if int(i) not in used_docs][:docs_per_concept]
            if len(chosen_docs) < docs_per_concept:
                continue
            vecs = d_arr[chosen_docs].astype(np.float32)
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            g = vecs @ vecs.T
            m = len(vecs)
            coh = float((g.sum() - m) / (m * (m - 1)))
            selected.append((cid, chosen_docs, coh))
            used_docs.update(chosen_docs)
            if len(selected) == n_concepts:
                break
    else:
        # Compute exact k=2 activations on this single task (FiQA has 57,638 docs -> ~2s on CPU).
        df = np.zeros(head.hidden_dim, dtype=np.int64)
        top_v_store: dict[int, list[tuple[float, int]]] = {}
        with torch.inference_mode():
            for s in range(0, n_docs, 4096):
                x = torch.from_numpy(d_arr[s : s + 4096]).float()
                pre = head.preactivations(x)
                v, idx = pre.topk(k, dim=-1)
                pos = v > 0
                for j in idx[pos].numpy().tolist():
                    df[j] += 1
        # Candidate neurons with healthy within-task support (40 <= df <= 900).
        cands = np.flatnonzero((df >= 40) & (df <= 900))
        if len(cands) < 20:
            cands = np.flatnonzero(df >= 25)
        # Rank candidates by a seeded sample of up to 80 and pick 5 non-overlapping high-coherence concepts.
        cands = rng.choice(cands, size=min(80, len(cands)), replace=False).tolist()
        cand_t = torch.tensor(cands, dtype=torch.long)
        best_v = np.full((len(cands), 40), -1.0, dtype=np.float32)
        best_r = np.full((len(cands), 40), -1, dtype=np.int32)
        with torch.inference_mode():
            for s in range(0, n_docs, 4096):
                x = torch.from_numpy(d_arr[s : s + 4096]).float()
                sub = head.encode(x, k)[:, cand_t].numpy()
                rows_abs = np.arange(s, s + len(x), dtype=np.int32)
                for ci in range(len(cands)):
                    vals = sub[:, ci]
                    mask = vals > 0
                    if not np.any(mask):
                        continue
                    pv, pr = vals[mask], rows_abs[mask]
                    if pv.max() > best_v[ci, -1]:
                        cv = np.concatenate([best_v[ci], pv])
                        cr = np.concatenate([best_r[ci], pr])
                        oi = np.argsort(-cv)[:40]
                        best_v[ci], best_r[ci] = cv[oi], cr[oi]

        scored = []
        for ci, nid in enumerate(cands):
            rows = best_r[ci][best_v[ci] > 0][:docs_per_concept]
            if len(rows) < docs_per_concept:
                continue
            vecs = d_arr[rows].astype(np.float32)
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            g = vecs @ vecs.T
            m = len(vecs)
            coh = float((g.sum() - m) / (m * (m - 1)))
            scored.append((coh, int(nid), best_r[ci][best_v[ci] > 0].tolist()))
        scored.sort(reverse=True)

        selected = []
        used_docs = set()
        for coh, nid, pool in scored:
            chosen = [r for r in pool if r not in used_docs][:docs_per_concept]
            if len(chosen) < docs_per_concept:
                continue
            # Also ensure distinct concepts (centroid cosine < 0.75 with already selected).
            vecs = d_arr[chosen].astype(np.float32)
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            cent = vecs.mean(axis=0)
            cent /= np.linalg.norm(cent)
            if any(float(cent @ prev_c) > 0.72 for _, _, _, prev_c in selected):
                continue
            selected.append((nid, chosen, coh, cent))
            used_docs.update(chosen)
            if len(selected) == n_concepts:
                break
        selected = [(nid, chosen, coh) for nid, chosen, coh, _ in selected]

    # Build the (75 x 75) dense cosine matrix and compute Monroe log-odds concept labels within task!
    all_rows = []
    concepts_meta = []
    for fid, rows, coh in selected:
        all_rows.extend(rows)
        tc: Counter = Counter()
        for r in rows:
            tc.update(tokenize_doc_set(corpus_texts[corpus_ids[r]]))
        terms = log_odds_distinctive_terms(tc, task_bg, len(rows), n_docs, top_n=4)
        concepts_meta.append({
            "feature": int(fid),
            "within_block_cos": round(coh, 4),
            "terms": [t["term"] for t in terms[:3]],
            "top_z": round(terms[0]["z_score"], 2) if terms else 0.0,
        })
    vecs_all = d_arr[all_rows].astype(np.float32)
    vecs_all /= np.maximum(np.linalg.norm(vecs_all, axis=1, keepdims=True), 1e-12)
    sim_mat = np.round((vecs_all @ vecs_all.T).astype(np.float64), 4)

    # Compute mean within-block vs between-block cosine!
    n_tot = len(all_rows)
    within_vals, between_vals = [], []
    for i in range(n_tot):
        bi = i // docs_per_concept
        for j in range(i + 1, n_tot):
            bj = j // docs_per_concept
            if bi == bj:
                within_vals.append(sim_mat[i, j])
            else:
                between_vals.append(sim_mat[i, j])

    return {
        "task": task_name,
        "docs_per_concept": docs_per_concept,
        "concepts": concepts_meta,
        "mean_within_block_cos": float(np.mean(within_vals)),
        "mean_between_block_cos": float(np.mean(between_vals)),
        "block_contrast_gap": float(np.mean(within_vals) - np.mean(between_vals)),
        "matrix": sim_mat.tolist(),
    }


def main() -> None:
    t0 = time.monotonic()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    torch.set_num_threads(min(16, os.cpu_count() or 8))

    cfg = load_config("configs/E12_sparse_analysis.toml")
    scratch = Path(cfg["released_cache_root"]).parent.parent
    os.environ.setdefault("SCRATCH_ROOT", str(scratch))

    frozen_index = checked_index(cfg)
    released_index = json.loads(
        Path("/scratch-shared/scur0944/csrv2/evaluation/E12-preflight-20261208/released_index.json").read_text()
    )
    with gzip.open("/scratch-shared/scur0944/csrv2/evaluation/E12-preflight-20261208/task_texts.json.gz", "rt", encoding="utf-8") as gz:
        task_texts = json.load(gz)

    task_names = list(frozen_index["tasks"].keys())
    logger.info("Loading frozen and released corpus caches...")
    frozen_arrays = load_corpus_only(frozen_index, task_names)
    released_arrays = load_corpus_only(released_index, task_names)
    task_doc_counts = np.array([len(frozen_arrays[t]) for t in task_names], dtype=np.float64)
    total_docs = int(task_doc_counts.sum())

    logger.info("Computing background token DF across 240,884 documents...")
    global_bg: Counter = Counter()
    task_bg: dict[str, Counter] = {t: Counter() for t in task_names}
    for t in task_names:
        c_map = task_texts[t]["corpus"]
        tc = task_bg[t]
        for did in frozen_index["tasks"][t]["corpus_ids"]:
            tc.update(tokenize_doc_set(c_map[did]))
        global_bg.update(tc)

    rand_coh_frozen = compute_random_task_baselines(frozen_arrays, task_names)
    rand_coh_released = compute_random_task_baselines(released_arrays, task_names)

    # 1. Raw Dense Qwen3-4B Coordinate Baseline (150 sampled coordinates out of 2,560).
    logger.info("=== Computing Raw Dense Qwen3-4B baseline (150 coordinates) ===")
    rng = np.random.RandomState(42)
    dense_ids = sorted(rng.choice(2560, size=150, replace=False).tolist())
    # First find each dense coord's modal task from top-50 global, then compute top-20 within-modal-task!
    bv, bt, br, _, _ = top_m_stream_for_columns(
        frozen_arrays, task_names, dense_ids, head=None, top_g=50
    )
    dense_modal = [int(np.argmax(np.bincount(bt[i][br[i] >= 0], minlength=len(task_names)))) for i in range(len(dense_ids))]
    # Now get exact top-20 docs within each coord's modal task for apples-to-apples coherence lift!
    dense_mr = np.full((len(dense_ids), 20), -1, dtype=np.int32)
    dense_mv = np.full((len(dense_ids), 20), -1e9, dtype=np.float32)
    for t_idx, name in enumerate(task_names):
        d_arr = frozen_arrays[name]
        for ci, fid in enumerate(dense_ids):
            if dense_modal[ci] == t_idx:
                vals = d_arr[:, fid]
                top20 = np.argpartition(-vals, 20)[:20]
                top20 = top20[np.argsort(-vals[top20])]
                dense_mr[ci] = top20
                dense_mv[ci] = vals[top20]

    dense_records = eval_feature_metrics(
        dense_ids, bv, bt, br, frozen_arrays, task_names, frozen_index["tasks"],
        task_texts, global_bg, total_docs, rand_coh_frozen,
        m_v=dense_mv, m_r=dense_mr, modal_task_override=dense_modal,
        task_doc_counts=task_doc_counts,
    )
    dense_block = build_within_task_block_matrix(
        "FiQA2018", frozen_arrays["FiQA2018"], frozen_index["tasks"]["FiQA2018"]["corpus_ids"],
        task_texts["FiQA2018"]["corpus"], task_bg["FiQA2018"], head=None, seed=42,
    )
    logger.info(
        "Dense Qwen baseline: mean lift=%+.4f, mean top50_purity=%.3f, mean peak_z=%.2f, FiQA block gap=%+.4f",
        np.mean([r["coherence_lift"] for r in dense_records if r["coherence_lift"] is not None]),
        np.mean([r["top50_purity"] for r in dense_records]),
        np.mean([r["peak_log_odds_z"] for r in dense_records]),
        dense_block["block_contrast_gap"],
    )

    # 2. Primary 3 Sparse Models at k=2.
    out_models = {
        "dense_qwen": {
            "distribution_150": dense_records,
            "fiqa_block_matrix": dense_block,
        }
    }

    primary_specs = [s for s in cfg["models"] if s["role"] == "primary"]
    for spec in primary_specs:
        m_name = spec["name"]
        logger.info("=== Processing %s ===", m_name)
        idx_check = None if spec["kind"] == "sae_released" else frozen_index
        head, _ = load_sparse_head(spec, idx_check)
        arrays = released_arrays if spec["cache"] == "released_lora" else frozen_arrays
        tasks_meta = released_index["tasks"] if spec["cache"] == "released_lora" else frozen_index["tasks"]
        rand_coh = rand_coh_released if spec["cache"] == "released_lora" else rand_coh_frozen

        # Exact k=2 per-task DF matrix [8, 10240] (fast on CPU: ~12s).
        df_task = np.zeros((len(task_names), head.hidden_dim), dtype=np.int64)
        with torch.inference_mode():
            for t_idx, name in enumerate(task_names):
                d_arr = arrays[name]
                counts = torch.zeros(head.hidden_dim, dtype=torch.int64)
                for s in range(0, len(d_arr), 4096):
                    x = torch.from_numpy(d_arr[s : s + 4096]).float()
                    v, idx = head.preactivations(x).topk(2, dim=-1)
                    act = idx[v > 0]
                    if act.numel() > 0:
                        counts.scatter_add_(0, act, torch.ones_like(act, dtype=torch.int64))
                df_task[t_idx] = counts.numpy()

        df_global = df_task.sum(axis=0)
        rates_task = df_task.astype(np.float64) / task_doc_counts[:, None]

        # (a) 150-neuron stratified sample (matching E12 panel: 30 top hub + 30 mid + 30 low>=20 + 60 rand>=20).
        order = np.argsort(-df_global, kind="mergesort")
        eligible = np.flatnonzero(df_global >= 20)
        elig_sorted = eligible[np.argsort(-df_global[eligible], kind="mergesort")]
        n_el = len(elig_sorted)
        rng_m = np.random.RandomState(44)
        top30 = order[:30].tolist()
        mid30 = elig_sorted[max(0, n_el // 2 - 15) : max(0, n_el // 2 - 15) + 30].tolist()
        low30 = elig_sorted[max(0, n_el - 30) :].tolist()
        pool = [int(j) for j in eligible.tolist() if j not in set(top30 + mid30 + low30)]
        rand60 = rng_m.choice(pool, size=min(60, len(pool)), replace=False).tolist()
        sample_150 = sorted(set(top30 + mid30 + low30 + rand60))
        modal_150 = [int(np.argmax(rates_task[:, j])) for j in sample_150]

        # (b) Balanced 24 neurons (3 cleanest neurons per task across ALL 8 tasks, df >= 30).
        balanced_24 = []
        balanced_modal = []
        used_bal = set()
        for t_idx in range(len(task_names)):
            # Score neurons whose modal task is t_idx and task DF >= 30 by purity * log(1 + task_df).
            cands = []
            for j in np.flatnonzero(df_task[t_idx] >= 30).tolist():
                if j in used_bal:
                    continue
                if int(np.argmax(rates_task[:, j])) != t_idx:
                    continue
                tot_r = rates_task[:, j].sum()
                bal_pur = float(rates_task[t_idx, j] / tot_r) if tot_r > 0 else 0.0
                cands.append((bal_pur, int(df_task[t_idx, j]), int(j)))
            cands.sort(reverse=True)
            for _, _, j in cands[:3]:
                balanced_24.append(j)
                balanced_modal.append(t_idx)
                used_bal.add(j)

        # Stream ONCE for union of sample_150 and balanced_24!
        union_ids = sorted(set(sample_150) | set(balanced_24))
        union_modal = [int(np.argmax(rates_task[:, j])) for j in union_ids]
        bv, bt, br, mv, mr = top_m_stream_for_columns(
            arrays, task_names, union_ids, head=head, k=2, top_g=50, top_m_modal=20, modal_task_for_col=union_modal
        )
        all_recs = eval_feature_metrics(
            union_ids, bv, bt, br, arrays, task_names, tasks_meta,
            task_texts, global_bg, total_docs, rand_coh,
            m_v=mv, m_r=mr, modal_task_override=union_modal,
            per_task_df_mat=df_task, task_doc_counts=task_doc_counts,
        )
        rec_map = {r["feature"]: r for r in all_recs}
        dist_150 = [rec_map[j] for j in sample_150 if j in rec_map]
        bal_24_recs = [rec_map[j] for j in balanced_24 if j in rec_map]

        # Pick 6 diverse Concept Cards (best coherence lift from 6 different tasks in bal_24_recs!).
        cards = []
        seen_t = set()
        for r in sorted(bal_24_recs, key=lambda x: -(x["coherence_lift"] or -1.0)):
            if r["modal_task"] not in seen_t and len(r["top_terms"]) >= 5:
                cards.append(r)
                seen_t.add(r["modal_task"])
            if len(cards) == 6:
                break

        # Within-task 75x75 cosine block matrix on FiQA2018!
        fiqa_block = build_within_task_block_matrix(
            "FiQA2018", arrays["FiQA2018"], tasks_meta["FiQA2018"]["corpus_ids"],
            task_texts["FiQA2018"]["corpus"], task_bg["FiQA2018"], head=head, k=2, seed=42,
        )
        logger.info(
            "%s: mean lift=%+.4f, mean peak_z=%.2f, FiQA block gap=%+.4f",
            m_name,
            np.mean([r["coherence_lift"] for r in dist_150 if r["coherence_lift"] is not None]),
            np.mean([r["peak_log_odds_z"] for r in dist_150]),
            fiqa_block["block_contrast_gap"],
        )
        out_models[m_name] = {
            "distribution_150": dist_150,
            "balanced_24": bal_24_recs,
            "concept_cards_6": cards,
            "fiqa_block_matrix": fiqa_block,
        }
        del head

    out_path = Path("results/E12/monosemanticity_visual_data.json")
    write_json(
        out_path,
        {
            "task_order": task_names,
            "elapsed_seconds": time.monotonic() - t0,
            "models": out_models,
        },
    )
    logger.info("Done in %.1fs -> %s", time.monotonic() - t0, out_path)


if __name__ == "__main__":
    main()
