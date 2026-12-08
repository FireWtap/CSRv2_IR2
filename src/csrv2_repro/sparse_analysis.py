"""E12 (D-036): Phase 1 sparse mechanisms and in-domain SAE interpretability analysis.

Inference-only analysis over existing audited fp32 8-task retrieval caches (240,884 docs,
7,344 test queries; zero retraining and zero backbone encoding):
  - Module A: Dead neuron analysis across k grid (+ natural SPLADE), per-task and global,
              plus saved training-time stats_last_nonzero buffers.
  - Module B: Most-active ("hub / stopword") neuron DF skew, FLOPS collision cost, 8-task
              entropy, and causal top-m DF masking ablation (post-TopK & pre-TopK + random
              controls) scored with exact graded nDCG@10 on full-test and D-007 held-out.
  - Module C: Forward quantitative monosemanticity (task purity, within-task dense coherence
              lift, query-positive co-activation lift), deterministic log-odds/c-TF-IDF
              qualitative feature profiles, and inverse centroid-to-direction mapping on
              (1) 8 MTEB task centroids and (2) human-judged qrels micro-clusters (>=5 pos).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder
from torch import nn
from torch.nn import functional as F

from .build_training_data import audit_shard, cache_path, text_map
from .common import load_config, provenance, upstream_prompts, write_json
from .e3_missing_queries import file_sha256
from .e5_evaluate import score_protocols, stage_shard
from .selected_model_handoff import checked_index
from .splade_adapter import SpladeAdapter
from .splits import digest, load_source

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z][a-z0-9]{1,}")
STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
        "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
        "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during",
        "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her",
        "here", "hers", "herself", "him", "himself", "his", "how", "if", "in", "into", "is",
        "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor",
        "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
        "ourselves", "out", "over", "own", "same", "she", "should", "so", "some", "such",
        "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there",
        "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
        "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
        "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself",
        "yourselves", "also", "one", "two", "use", "using", "used", "may", "many", "much",
        "well", "like", "make", "get", "way", "even", "new", "first", "still", "since",
        "however", "without", "within", "must", "might", "shall", "whether", "thus", "yet",
    }
)


def gini_coefficient(values: np.ndarray) -> float:
    """Exact Gini coefficient for non-negative 1D array (0 = perfectly uniform)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if np.any(arr < 0):
        raise ValueError("Gini requires non-negative values")
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * arr)) / (n * total) - (n + 1.0) / n)


def normalized_entropy(counts: np.ndarray) -> float:
    """Normalized Shannon entropy in [0, 1] for non-negative class counts/weights."""
    arr = np.asarray(counts, dtype=np.float64)
    total = float(arr.sum())
    if total <= 0.0 or arr.size <= 1:
        return 0.0
    p = arr[arr > 0] / total
    ent = -float(np.sum(p * np.log(p)))
    return ent / math.log(arr.size)


def cluster_nmi_and_purity(true_labels: np.ndarray, pred_clusters: np.ndarray) -> dict[str, float]:
    """Compute NMI (arithmetic mean) and cluster purity for integer arrays."""
    y = np.asarray(true_labels, dtype=np.int64)
    c = np.asarray(pred_clusters, dtype=np.int64)
    if y.shape != c.shape or y.size == 0:
        raise ValueError("Mismatched or empty cluster arrays")
    n = float(y.size)
    # Build sparse contingency counts via unique pairs (shift c >= 0 for safety).
    c_min = int(c.min())
    c_nonneg = c - c_min
    max_y = int(y.max()) + 1
    pair_keys = c_nonneg * max_y + y
    uniq_pairs, pair_counts = np.unique(pair_keys, return_counts=True)
    c_ids = uniq_pairs // max_y + c_min
    y_ids = uniq_pairs % max_y

    uniq_y, y_counts = np.unique(y, return_counts=True)
    y_map = {int(k): float(v) for k, v in zip(uniq_y, y_counts)}
    uniq_c, c_counts = np.unique(c, return_counts=True)
    c_map = {int(k): float(v) for k, v in zip(uniq_c, c_counts)}

    # Purity: sum over each predicted cluster of its largest true-class count.
    max_per_c: dict[int, int] = {}
    mi = 0.0
    for cid, yid, cnt in zip(c_ids.tolist(), y_ids.tolist(), pair_counts.tolist()):
        if cnt > max_per_c.get(cid, 0):
            max_per_c[cid] = cnt
        p_xy = cnt / n
        mi += p_xy * math.log(p_xy / ((c_map[cid] / n) * (y_map[yid] / n)))
    purity = sum(max_per_c.values()) / n
    h_y = -sum((v / n) * math.log(v / n) for v in y_map.values())
    h_c = -sum((v / n) * math.log(v / n) for v in c_map.values())
    nmi = (2.0 * mi / (h_y + h_c)) if (h_y + h_c) > 0 else 0.0
    return {
        "nmi": float(nmi),
        "purity": float(purity),
        "unique_active_top1_neurons": int(len(uniq_c)),
        "h_task": float(h_y),
        "h_neuron": float(h_c),
        "mi": float(mi),
    }


def log_odds_distinctive_terms(
    group_counts: Counter,
    bg_counts: Counter,
    group_total: int,
    bg_total: int,
    top_n: int = 10,
    alpha_scale: float = 0.05,
) -> list[dict]:
    """Monroe et al. (2008) z-scored log-odds ratio with informative Dirichlet prior."""
    if group_total <= 0 or bg_total <= 0:
        return []
    vocab_size = max(len(bg_counts), 1)
    # Use smoothed background frequency as informative prior alpha_w.
    alpha_total = alpha_scale * bg_total
    scored = []
    for term, c_g in group_counts.items():
        if c_g < 2:
            continue
        c_bg = bg_counts.get(term, c_g)
        c_other = max(c_bg - c_g, 0)
        other_total = max(bg_total - group_total, 1)
        alpha_w = max(alpha_scale * c_bg, alpha_total / vocab_size * 0.01)
        num_g = c_g + alpha_w
        den_g = group_total + alpha_total - num_g
        num_o = c_other + alpha_w
        den_o = other_total + alpha_total - num_o
        if den_g <= 0 or den_o <= 0:
            continue
        delta = math.log(num_g / den_g) - math.log(num_o / den_o)
        var = 1.0 / num_g + 1.0 / num_o
        z = delta / math.sqrt(var)
        scored.append(
            {
                "term": term,
                "z_score": round(z, 3),
                "group_df": int(c_g),
                "bg_df": int(c_bg),
            }
        )
    scored.sort(key=lambda r: (-r["z_score"], -r["group_df"], r["term"]))
    return scored[:top_n]


def tokenize_doc_set(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) <= 32}


class SparseAnalysisHead(nn.Module):
    """Unified fp32 inference wrapper for released SAE, E5 CSRv2-linear, and E11 SPLADE."""

    def __init__(
        self,
        name: str,
        kind: str,
        weight: torch.Tensor,
        *,
        pre_bias: torch.Tensor | None = None,
        latent_bias: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        stats_last_nonzero: torch.Tensor | None = None,
    ):
        super().__init__()
        if kind not in {"sae_released", "csrv2_linear", "linear_splade"}:
            raise ValueError(f"Unsupported sparse head kind: {kind}")
        self.name = name
        self.kind = kind
        self.register_buffer("weight", weight.float().contiguous())
        self.hidden_dim, self.input_dim = self.weight.shape
        if kind in {"sae_released", "csrv2_linear"}:
            if pre_bias is None or latent_bias is None:
                raise ValueError("SAE heads require pre_bias and latent_bias")
            self.register_buffer("pre_bias", pre_bias.float().contiguous())
            self.register_buffer("latent_bias", latent_bias.float().contiguous())
            self.similarity = "cosine"
        else:
            if bias is None:
                raise ValueError("linear_splade requires bias")
            self.register_buffer("bias", bias.float().contiguous())
            self.similarity = "dot_product"
        self.stats_last_nonzero = (
            stats_last_nonzero.detach().cpu().to(torch.int64)
            if stats_last_nonzero is not None
            else None
        )

    @torch.inference_mode()
    def preactivations(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind in {"sae_released", "csrv2_linear"}:
            return F.linear(x - self.pre_bias, self.weight, self.latent_bias)
        return torch.log1p(F.relu(F.linear(x, self.weight, self.bias)))

    @torch.inference_mode()
    def encode(
        self,
        x: torch.Tensor,
        k: int | None,
        mask_indices: torch.Tensor | None = None,
        mask_mode: str = "none",
    ) -> torch.Tensor:
        pre = self.preactivations(x)
        if k is None:
            if self.kind != "linear_splade":
                raise ValueError("Natural sparsity (k=None) is only defined for linear_splade")
            out = pre.clone()
            if mask_indices is not None and mask_indices.numel() > 0:
                out[:, mask_indices] = 0.0
            return out
        if mask_mode == "pre_topk" and mask_indices is not None and mask_indices.numel() > 0:
            pre = pre.clone()
            pre[:, mask_indices] = -float("inf")
        vals, idx = pre.topk(k, dim=-1)
        vals = torch.clamp(vals, min=0.0)
        out = torch.zeros_like(pre).scatter(-1, idx, vals)
        if mask_mode == "post_topk" and mask_indices is not None and mask_indices.numel() > 0:
            out[:, mask_indices] = 0.0
        return out

    @torch.inference_mode()
    def encode_from_top_pre(
        self,
        top_vals: torch.Tensor,
        top_idx: torch.Tensor,
        k: int,
        mask_bool: torch.Tensor | None = None,
        mask_mode: str = "none",
    ) -> torch.Tensor:
        """Exact masked encoding from precomputed top-(k + max_m) pre-activations."""
        n = top_vals.shape[0]
        if mask_mode == "none" or mask_bool is None:
            vals = torch.clamp(top_vals[:, :k], min=0.0)
            idx = top_idx[:, :k]
        elif mask_mode == "post_topk":
            vals = torch.clamp(top_vals[:, :k], min=0.0)
            idx = top_idx[:, :k]
            blocked = mask_bool[idx]
            vals = vals.masked_fill(blocked, 0.0)
        elif mask_mode == "pre_topk":
            blocked = mask_bool[top_idx]
            masked_vals = top_vals.masked_fill(blocked, -float("inf"))
            # Top-k among the unmasked top-(k + max_m) is exact by pigeonhole principle.
            sub_vals, sub_pos = masked_vals.topk(k, dim=-1)
            vals = torch.clamp(sub_vals, min=0.0)
            idx = torch.gather(top_idx, 1, sub_pos)
        else:
            raise ValueError(f"Unknown mask_mode: {mask_mode}")
        out = torch.zeros((n, self.hidden_dim), dtype=torch.float32, device=top_vals.device)
        out.scatter_(1, idx, vals)
        return out


def load_sparse_head(spec: dict, index: dict | None = None) -> tuple[SparseAnalysisHead, dict]:
    """Load and checksum-verify a sparse head in fp32."""
    kind = spec["kind"]
    meta = {"name": spec["name"], "kind": kind, "role": spec.get("role", "primary")}
    if kind == "sae_released":
        sae_dir = Path(spec["sae_dir"])
        sf_path = sae_dir / "model.safetensors"
        sha = file_sha256(sf_path)
        if spec.get("safetensors_sha256") and sha != spec["safetensors_sha256"]:
            raise ValueError(f"Released SAE checksum mismatch: {sha}")
        sae = SparseAutoEncoder.load(str(sae_dir)).float().eval()
        raw = load_file(str(sf_path))
        stats = raw.get("stats_last_nonzero")
        head = SparseAnalysisHead(
            spec["name"],
            kind,
            sae.encoder.weight.detach(),
            pre_bias=sae.pre_bias.detach(),
            latent_bias=sae.latent_bias.detach(),
            stats_last_nonzero=stats,
        )
        # Verify exact forward parity with sentence_transformers SparseAutoEncoder.
        probe = F.normalize(torch.randn(8, head.input_dim, generator=torch.Generator().manual_seed(0)), dim=-1)
        with torch.inference_mode():
            expected = sae({"sentence_embedding": probe}, max_active_dims=2)["sentence_embedding"]
            actual = head.encode(probe, 2)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        meta.update(
            sae_dir=str(sae_dir),
            safetensors_sha256=sha,
            raw_weight_dtype=str(raw["decoder.linear.weight"].dtype),
            loaded_dtype="torch.float32",
        )
        return head.eval(), meta

    ckpt_path = Path(spec["checkpoint"])
    sha = file_sha256(ckpt_path)
    if sha != spec["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint SHA256 mismatch for {spec['name']}: {sha}")
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if index is not None and "identity" in saved:
        if saved["identity"]["dataset_sha256"] != index["training_dataset_sha256"]:
            raise ValueError(f"Dataset mismatch for {spec['name']}")
        if saved["identity"]["manifest_sha256"] != index["manifest_sha256"]:
            raise ValueError(f"Manifest mismatch for {spec['name']}")
    state = saved["state_dict"]
    if kind == "csrv2_linear":
        train_cfg = saved["config"]
        ref = SparseAutoEncoder(
            input_dim=train_cfg["embedding_dim"],
            hidden_dim=train_cfg["hidden_dim"],
            k=2,
            k_aux=train_cfg["auxk"],
            normalize=False,
        )
        ref.load_state_dict(state, strict=True)
        ref.eval()
        head = SparseAnalysisHead(
            spec["name"],
            kind,
            state["encoder.weight"],
            pre_bias=state["pre_bias"],
            latent_bias=state["latent_bias"],
            stats_last_nonzero=state.get("stats_last_nonzero"),
        )
        probe = F.normalize(torch.randn(8, head.input_dim, generator=torch.Generator().manual_seed(0)), dim=-1)
        with torch.inference_mode():
            expected = ref({"sentence_embedding": probe}, max_active_dims=2)["sentence_embedding"]
            actual = head.encode(probe, 2)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        ref = SpladeAdapter(2560, 10240)
        ref.load_state_dict(state, strict=True)
        ref.eval()
        head = SparseAnalysisHead(
            spec["name"],
            kind,
            state["projection.weight"],
            bias=state["projection.bias"],
        )
        probe = F.normalize(torch.randn(8, head.input_dim, generator=torch.Generator().manual_seed(0)), dim=-1)
        with torch.inference_mode():
            expected = ref({"sentence_embedding": probe}, max_active_dims=16)["sentence_embedding"]
            actual = head.encode(probe, 16)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    meta.update(
        checkpoint=str(ckpt_path),
        checkpoint_sha256=sha,
        epoch=saved.get("epoch", saved.get("progress", {}).get("sampler_epoch")),
        selection=spec.get("selection", ""),
    )
    return head.eval(), meta


def audit_released_cache_index(cfg: dict, frozen_index: dict) -> tuple[dict, dict[str, dict[str, str]]]:
    """Audit all 17 released_ckpt_fp32 shards against exact pinned texts/IDs/order,
    and return both the released-cache index and the loaded task corpus/query texts."""
    rel_root = Path(cfg["released_cache_root"])
    model_tag = cfg["released_model_tag"]
    prompts = upstream_prompts()
    released_tasks = {}
    task_texts: dict[str, dict[str, dict[str, str]]] = {}
    for name, task in frozen_index["tasks"].items():
        logger.info("Auditing released_ckpt_fp32 cache and loading texts: %s", name)
        queries = text_map(next(iter(load_source(task["source"], "queries").values())))
        corpus = text_map(next(iter(load_source(task["source"], "corpus").values())), True)
        task_texts[name] = {"queries": queries, "corpus": corpus}
        rel_shards = []
        for shard in task["shards"]:
            side = shard["side"]
            ids = shard["ids"]
            texts = [queries[i] if side == "query" else corpus[i] for i in ids]
            p = cache_path(rel_root, name, side, texts, model_tag, prompts[name])
            info = audit_shard(p, ids, texts, 2560)
            if info["shape"] != shard["shape"]:
                raise ValueError(f"Released cache shape mismatch for {name}/{side}")
            rel_shards.append({"side": side, "ids": ids, **info})
        released_tasks[name] = {**task, "shards": rel_shards}
    return {"tasks": released_tasks, "model_tag": model_tag, "root": str(rel_root)}, task_texts


def load_task_arrays(task: dict, stage: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load staged fp32 (queries [Q, 2560], corpus [D, 2560]) arrays in exact task ID order."""
    q_parts, d_parts = [], []
    for shard in task["shards"]:
        arr = stage_shard(shard, stage)
        if shard["side"] == "query":
            q_parts.append(arr)
        else:
            d_parts.append(arr)
    q_arr = np.concatenate(q_parts, axis=0) if len(q_parts) > 1 else q_parts[0]
    d_arr = np.concatenate(d_parts, axis=0) if len(d_parts) > 1 else d_parts[0]
    if q_arr.shape[0] != len(task["query_ids"]) or d_arr.shape[0] != len(task["corpus_ids"]):
        raise ValueError("Row count mismatch after loading task shards")
    return q_arr, d_arr


@torch.inference_mode()
def analyze_dead_and_hub_neurons(
    head: SparseAnalysisHead,
    tasks_arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    task_names: list[str],
    ks: list[int],
    batch_size: int,
    device: torch.device,
) -> tuple[dict, dict[int, np.ndarray], dict[str, np.ndarray]]:
    """Module A + Module B (DF/hub statistics) in a single batched pass per task!

    Returns:
      report: JSON-serializable dict of dead-neuron, DF-skew, FLOPS, and top-50 hub stats.
      df_by_k: dict mapping k -> global doc frequency counts int64[10240] (for Module B/C).
    """
    hidden = head.hidden_dim
    max_k = max(ks)
    n_tasks = len(task_names)
    include_natural = head.kind == "linear_splade"
    keys: list[str] = [str(k) for k in ks] + (["natural"] if include_natural else [])

    # Accumulators per key.
    doc_df_task = {key: np.zeros((n_tasks, hidden), dtype=np.int64) for key in keys}
    qry_df_task = {key: np.zeros((n_tasks, hidden), dtype=np.int64) for key in keys}
    doc_act_sum = {key: np.zeros(hidden, dtype=np.float64) for key in keys}
    doc_act_sq = {key: np.zeros(hidden, dtype=np.float64) for key in keys}
    doc_nnz_sum = {key: 0 for key in keys}
    qry_nnz_sum = {key: 0 for key in keys}
    doc_zeros = {key: 0 for key in keys}
    qry_zeros = {key: 0 for key in keys}
    task_doc_counts = np.zeros(n_tasks, dtype=np.int64)
    task_qry_counts = np.zeros(n_tasks, dtype=np.int64)

    for t_idx, name in enumerate(task_names):
        q_arr, d_arr = tasks_arrays[name]
        task_qry_counts[t_idx] = len(q_arr)
        task_doc_counts[t_idx] = len(d_arr)

        for side, arr in [("query", q_arr), ("document", d_arr)]:
            df_t = {key: torch.zeros(hidden, dtype=torch.int64, device=device) for key in keys}
            asum_t = {key: torch.zeros(hidden, dtype=torch.float64, device=device) for key in keys}
            asq_t = {key: torch.zeros(hidden, dtype=torch.float64, device=device) for key in keys}
            for start in range(0, len(arr), batch_size):
                x = torch.from_numpy(arr[start : start + batch_size]).to(device=device, dtype=torch.float32)
                pre = head.preactivations(x)
                top_vals, top_idx = pre.topk(max_k, dim=-1, sorted=True)
                for k in ks:
                    key = str(k)
                    v = top_vals[:, :k]
                    idx = top_idx[:, :k]
                    pos = v > 0
                    nnz_per_row = pos.sum(dim=1)
                    if side == "document":
                        doc_nnz_sum[key] += int(nnz_per_row.sum().item())
                        doc_zeros[key] += int((nnz_per_row == 0).sum().item())
                    else:
                        qry_nnz_sum[key] += int(nnz_per_row.sum().item())
                        qry_zeros[key] += int((nnz_per_row == 0).sum().item())
                    active_idx = idx[pos]
                    if active_idx.numel() > 0:
                        df_t[key].scatter_add_(0, active_idx, torch.ones_like(active_idx, dtype=torch.int64))
                        if side == "document":
                            active_v = v[pos].to(torch.float64)
                            asum_t[key].scatter_add_(0, active_idx, active_v)
                            asq_t[key].scatter_add_(0, active_idx, active_v * active_v)
                if include_natural:
                    key = "natural"
                    pos = pre > 0
                    nnz_per_row = pos.sum(dim=1)
                    if side == "document":
                        doc_nnz_sum[key] += int(nnz_per_row.sum().item())
                        doc_zeros[key] += int((nnz_per_row == 0).sum().item())
                    else:
                        qry_nnz_sum[key] += int(nnz_per_row.sum().item())
                        qry_zeros[key] += int((nnz_per_row == 0).sum().item())
                    df_t[key] += pos.sum(dim=0, dtype=torch.int64)
                    if side == "document":
                        pf = pre.to(torch.float64)
                        asum_t[key] += pf.sum(dim=0)
                        asq_t[key] += (pf * pf).sum(dim=0)
            for key in keys:
                if side == "document":
                    doc_df_task[key][t_idx] = df_t[key].cpu().numpy()
                    doc_act_sum[key] += asum_t[key].cpu().numpy()
                    doc_act_sq[key] += asq_t[key].cpu().numpy()
                else:
                    qry_df_task[key][t_idx] = df_t[key].cpu().numpy()

    total_docs = int(task_doc_counts.sum())
    total_qrys = int(task_qry_counts.sum())
    sample_ranks = sorted(
        {
            r
            for r in (
                list(range(1, 21))
                + [25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500, hidden]
            )
            if 1 <= r <= hidden
        }
    )

    per_k_report = {}
    df_by_k: dict[int, np.ndarray] = {}
    for key in keys:
        df = doc_df_task[key].sum(axis=0)
        qf = qry_df_task[key].sum(axis=0)
        if key != "natural":
            df_by_k[int(key)] = df.copy()
        df_frac = df / float(total_docs)
        qf_frac = qf / float(total_qrys)
        both_df = df + qf
        alive_mask = df > 0
        alive_count = int(alive_mask.sum())
        dead_count = int(hidden - alive_count)
        qry_dead = int((qf == 0).sum())
        both_dead = int((both_df == 0).sum())

        order = np.argsort(-df, kind="mergesort")
        df_sorted = df[order]
        total_postings = float(df.sum())
        total_energy = float(doc_act_sq[key].sum())

        # Per-task dead neuron ratio & all-alive task purity / balanced entropy.
        per_task_dead = {
            task_names[i]: {
                "dead_count": int((doc_df_task[key][i] == 0).sum()),
                "dead_ratio": float((doc_df_task[key][i] == 0).mean()),
                "docs": int(task_doc_counts[i]),
            }
            for i in range(n_tasks)
        }
        # Task-size-balanced per-task activation rate P(z_j>0 | task=t).
        task_rates = doc_df_task[key].astype(np.float64) / task_doc_counts[:, None]
        alive_indices = np.flatnonzero(alive_mask)
        raw_purities = []
        bal_purities = []
        bal_entropies = []
        for j in alive_indices:
            raw_c = doc_df_task[key][:, j].astype(np.float64)
            raw_purities.append(float(raw_c.max() / raw_c.sum()))
            bal_c = task_rates[:, j]
            bal_purities.append(float(bal_c.max() / bal_c.sum()))
            bal_entropies.append(normalized_entropy(bal_c))

        entry = {
            "total_docs": total_docs,
            "total_queries": total_qrys,
            "hidden_dim": hidden,
            "doc_dead_count": dead_count,
            "doc_dead_ratio": float(dead_count / hidden),
            "doc_alive_count": alive_count,
            "query_dead_count": qry_dead,
            "query_dead_ratio": float(qry_dead / hidden),
            "combined_dead_count": both_dead,
            "combined_dead_ratio": float(both_dead / hidden),
            "doc_ultra_rare_lt_1e4_ratio": float((df_frac < 1e-4).mean()),
            "doc_rare_lt_1e3_ratio": float((df_frac < 1e-3).mean()),
            "doc_mean_nnz": float(doc_nnz_sum[key] / total_docs),
            "query_mean_nnz": float(qry_nnz_sum[key] / total_qrys),
            "doc_zero_vectors": int(doc_zeros[key]),
            "query_zero_vectors": int(qry_zeros[key]),
            "max_doc_df_count": int(df_sorted[0]),
            "max_doc_df_fraction": float(df_sorted[0] / total_docs),
            "top1_posting_share": float(df_sorted[:1].sum() / total_postings) if total_postings > 0 else 0.0,
            "top10_posting_share": float(df_sorted[:10].sum() / total_postings) if total_postings > 0 else 0.0,
            "top100_posting_share": float(df_sorted[:100].sum() / total_postings) if total_postings > 0 else 0.0,
            "gini_all_10240": gini_coefficient(df),
            "gini_alive": gini_coefficient(df[alive_mask]),
            "doc_flops_collision": float(np.sum(df_frac * df_frac)),
            "qd_flops_collision": float(np.sum(qf_frac * df_frac)),
            "expected_postings_scanned_per_query": float(np.sum(qf_frac * df)),
            "mean_posting_len_alive": float(total_postings / alive_count) if alive_count > 0 else 0.0,
            "alive_task_purity_raw_mean": float(np.mean(raw_purities)) if raw_purities else 0.0,
            "alive_task_purity_balanced_mean": float(np.mean(bal_purities)) if bal_purities else 0.0,
            "alive_task_entropy_balanced_mean": float(np.mean(bal_entropies)) if bal_entropies else 0.0,
            "alive_task_entropy_balanced_median": float(np.median(bal_entropies)) if bal_entropies else 0.0,
            "per_task_dead": per_task_dead,
            "df_rank_curve": [
                {"rank": r, "doc_df": int(df_sorted[r - 1]), "doc_df_fraction": float(df_sorted[r - 1] / total_docs)}
                for r in sample_ranks
            ],
        }

        if key in {"2", "16", "64", "natural"}:
            top50 = []
            for rank_i, j in enumerate(order[: min(50, hidden)].tolist(), start=1):
                c_raw = doc_df_task[key][:, j].astype(np.float64)
                c_bal = task_rates[:, j]
                modal_raw = int(np.argmax(c_raw))
                modal_bal = int(np.argmax(c_bal))
                top50.append(
                    {
                        "rank": rank_i,
                        "neuron": int(j),
                        "doc_df": int(df[j]),
                        "doc_df_fraction": float(df[j] / total_docs),
                        "query_df": int(qf[j]),
                        "query_df_fraction": float(qf[j] / total_qrys),
                        "mean_active_value": float(doc_act_sum[key][j] / df[j]) if df[j] > 0 else 0.0,
                        "energy_share": float(doc_act_sq[key][j] / total_energy) if total_energy > 0 else 0.0,
                        "modal_task_raw": task_names[modal_raw],
                        "modal_task_raw_share": float(c_raw[modal_raw] / c_raw.sum()) if c_raw.sum() > 0 else 0.0,
                        "modal_task_balanced": task_names[modal_bal],
                        "modal_task_balanced_share": float(c_bal[modal_bal] / c_bal.sum()) if c_bal.sum() > 0 else 0.0,
                        "task_entropy_raw": normalized_entropy(c_raw),
                        "task_entropy_balanced": normalized_entropy(c_bal),
                        "per_task_df_fraction": {
                            task_names[t]: float(task_rates[t, j]) for t in range(n_tasks)
                        },
                    }
                )
            entry["top50_hub_neurons"] = top50
        per_k_report[key] = entry

    saved_stats_info = None
    if head.stats_last_nonzero is not None:
        s = head.stats_last_nonzero.numpy()
        saved_stats_info = {
            "count": int(s.size),
            "min": int(s.min()),
            "max": int(s.max()),
            "median": float(np.median(s)),
            "gt_30_count": int((s > 30).sum()),
            "gt_30_ratio": float((s > 30).mean()),
            "gt_0_count": int((s > 0).sum()),
            "gt_0_ratio": float((s > 0).mean()),
        }

    report = {
        "model": head.name,
        "kind": head.kind,
        "similarity": head.similarity,
        "saved_stats_last_nonzero": saved_stats_info,
        "per_k": per_k_report,
    }
    return report, df_by_k, doc_df_task


@torch.inference_mode()
def exact_gpu_topk_search(
    q_codes: torch.Tensor,
    d_codes: torch.Tensor,
    query_ids: list[str],
    corpus_ids: list[str],
    similarity: str,
    ignore_identical_ids: bool,
    top_k: int = 100,
    doc_chunk: int = 16384,
) -> dict[str, dict[str, float]]:
    """Exact GPU retrieval returning MTEB-format top-k ranking dicts."""
    if similarity == "cosine":
        q_mat = F.normalize(q_codes, p=2, dim=-1)
    else:
        q_mat = q_codes
    n_q = q_mat.shape[0]
    n_d = d_codes.shape[0]
    keep = min(top_k + (1 if ignore_identical_ids else 0), n_d)

    best_scores = torch.full((n_q, keep), -float("inf"), device=q_mat.device, dtype=torch.float32)
    best_indices = torch.full((n_q, keep), -1, device=q_mat.device, dtype=torch.int64)

    for start in range(0, n_d, doc_chunk):
        end = min(start + doc_chunk, n_d)
        chunk = d_codes[start:end]
        if similarity == "cosine":
            chunk = F.normalize(chunk, p=2, dim=-1)
        scores = q_mat @ chunk.T  # [Q, chunk]
        k_local = min(keep, end - start)
        c_scores, c_idx = scores.topk(k_local, dim=1)
        c_idx = c_idx + start
        merged_scores = torch.cat([best_scores, c_scores], dim=1)
        merged_indices = torch.cat([best_indices, c_idx], dim=1)
        best_scores, pos = merged_scores.topk(keep, dim=1)
        best_indices = torch.gather(merged_indices, 1, pos)

    scores_cpu = best_scores.cpu().tolist()
    indices_cpu = best_indices.cpu().tolist()
    rankings: dict[str, dict[str, float]] = {}
    for qi, qid in enumerate(query_ids):
        row = {}
        for sc, di in zip(scores_cpu[qi], indices_cpu[qi]):
            if di < 0:
                continue
            did = corpus_ids[di]
            if ignore_identical_ids and did == qid:
                continue
            row[did] = float(sc)
            if len(row) == top_k:
                break
        rankings[qid] = row
    return rankings


@torch.inference_mode()
def run_causal_hub_ablation(
    head: SparseAnalysisHead,
    tasks_meta: dict[str, dict],
    tasks_arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    task_names: list[str],
    df_by_k: dict[int, np.ndarray],
    ablation_ks: list[int],
    top_ms: list[int],
    random_ms: list[int],
    random_seeds: list[int],
    batch_size: int,
    device: torch.device,
) -> dict:
    """Module B: Causal top-m DF neuron masking ablation (post-TopK, pre-TopK, random controls)."""
    max_m = max(max(top_ms), max(random_ms))
    max_k = max(ablation_ks)
    top_cap = max_k + max_m

    # Build masking plan per k.
    plans: dict[int, list[tuple[str, str, int, int | None, np.ndarray]]] = {}
    for k in ablation_ks:
        df = df_by_k[k]
        order = np.argsort(-df, kind="mergesort")
        alive = np.flatnonzero(df > 0)
        conds = [("baseline", "none", 0, None, np.array([], dtype=np.int64))]
        for mode in ("post_topk", "pre_topk"):
            for m in top_ms:
                conds.append((f"top_df_{mode}_m{m}", mode, m, None, order[:m]))
        for mode in ("post_topk", "pre_topk"):
            for m in random_ms:
                for seed in random_seeds:
                    rng = np.random.RandomState(seed + 1000 * k + m)
                    take = min(m, len(alive))
                    chosen = rng.choice(alive, size=take, replace=False)
                    conds.append((f"random_{mode}_m{m}_s{seed}", mode, m, seed, chosen))
        plans[k] = conds

    # Precompute per-task results across all k & conditions cleanly (one task in GPU memory at a time).
    results_per_k: dict[str, dict] = {}
    for k in ablation_ks:
        results_per_k[str(k)] = {
            cond_id: {
                "mode": mode,
                "m": m,
                "seed": seed,
                "per_task": {},
                "doc_zero_vectors": 0,
                "query_zero_vectors": 0,
            }
            for cond_id, mode, m, seed, _ in plans[k]
        }

    for name in task_names:
        task = tasks_meta[name]
        q_arr, d_arr = tasks_arrays[name]
        n_q, n_d = len(q_arr), len(d_arr)
        # Precompute top-(max_k + max_m) preactivations ONCE per task on GPU!
        q_top_v = torch.empty((n_q, top_cap), dtype=torch.float32, device=device)
        q_top_i = torch.empty((n_q, top_cap), dtype=torch.int64, device=device)
        for s in range(0, n_q, batch_size):
            x = torch.from_numpy(q_arr[s : s + batch_size]).to(device=device, dtype=torch.float32)
            v, idx = head.preactivations(x).topk(top_cap, dim=-1, sorted=True)
            q_top_v[s : s + len(x)] = v
            q_top_i[s : s + len(x)] = idx

        d_top_v = torch.empty((n_d, top_cap), dtype=torch.float32, device=device)
        d_top_i = torch.empty((n_d, top_cap), dtype=torch.int64, device=device)
        for s in range(0, n_d, batch_size):
            x = torch.from_numpy(d_arr[s : s + batch_size]).to(device=device, dtype=torch.float32)
            v, idx = head.preactivations(x).topk(top_cap, dim=-1, sorted=True)
            d_top_v[s : s + len(x)] = v
            d_top_i[s : s + len(x)] = idx

        for k in ablation_ks:
            for cond_id, mode, m, seed, mask_idx in plans[k]:
                mask_bool = None
                if mask_idx.size > 0:
                    mask_bool = torch.zeros(head.hidden_dim, dtype=torch.bool, device=device)
                    mask_bool[torch.from_numpy(mask_idx).to(device)] = True
                q_codes = head.encode_from_top_pre(q_top_v, q_top_i, k, mask_bool, mode)
                d_codes = head.encode_from_top_pre(d_top_v, d_top_i, k, mask_bool, mode)
                q_zeros = int((q_codes.count_nonzero(dim=1) == 0).sum().item())
                d_zeros = int((d_codes.count_nonzero(dim=1) == 0).sum().item())
                rankings = exact_gpu_topk_search(
                    q_codes,
                    d_codes,
                    task["query_ids"],
                    task["corpus_ids"],
                    head.similarity,
                    task["ignore_identical_ids"],
                    top_k=100,
                )
                scores, _ = score_protocols(task, rankings)
                slot = results_per_k[str(k)][cond_id]
                slot["per_task"][name] = scores
                slot["query_zero_vectors"] += q_zeros
                slot["doc_zero_vectors"] += d_zeros
                del q_codes, d_codes
        del q_top_v, q_top_i, d_top_v, d_top_i
        torch.cuda.empty_cache()

    # Aggregate 8-task macros, deltas vs baseline, and random-seed means/SDs.
    summary_by_k = {}
    for k in ablation_ks:
        k_key = str(k)
        cond_map = results_per_k[k_key]
        for cond_id, slot in cond_map.items():
            for proto in ("full_test", "heldout"):
                slot[proto] = sum(
                    slot["per_task"][t][proto]["ndcg_at_10_x100"] for t in task_names
                ) / len(task_names)
        base_full = cond_map["baseline"]["full_test"]
        base_held = cond_map["baseline"]["heldout"]
        for cond_id, slot in cond_map.items():
            slot["delta_full_test"] = slot["full_test"] - base_full
            slot["delta_heldout"] = slot["heldout"] - base_held

        random_agg = {}
        for mode in ("post_topk", "pre_topk"):
            for m in random_ms:
                vals_f = [cond_map[f"random_{mode}_m{m}_s{s}"]["full_test"] for s in random_seeds]
                vals_h = [cond_map[f"random_{mode}_m{m}_s{s}"]["heldout"] for s in random_seeds]
                random_agg[f"random_{mode}_m{m}"] = {
                    "seeds": random_seeds,
                    "full_test_mean": float(np.mean(vals_f)),
                    "full_test_sd": float(np.std(vals_f, ddof=1)) if len(vals_f) > 1 else 0.0,
                    "delta_full_test_mean": float(np.mean(vals_f) - base_full),
                    "heldout_mean": float(np.mean(vals_h)),
                    "heldout_sd": float(np.std(vals_h, ddof=1)) if len(vals_h) > 1 else 0.0,
                    "delta_heldout_mean": float(np.mean(vals_h) - base_held),
                }
        summary_by_k[k_key] = {
            "conditions": cond_map,
            "random_controls_summary": random_agg,
        }
    return {"model": head.name, "similarity": head.similarity, "per_k": summary_by_k}


@torch.inference_mode()
def analyze_interpretability(
    head: SparseAnalysisHead,
    tasks_meta: dict[str, dict],
    tasks_arrays: dict[str, tuple[np.ndarray, np.ndarray]],
    task_texts: dict[str, dict[str, dict[str, str]]],
    task_names: list[str],
    doc_df_task: dict[str, np.ndarray],
    interp_ks: list[int],
    batch_size: int,
    device: torch.device,
) -> dict:
    """Module C: Forward quantitative/qualitative monosemanticity + Inverse centroid mapping."""
    n_tasks = len(task_names)
    hidden = head.hidden_dim

    # Build global flat corpus offset map & per-task dense centroids + random coherence baselines.
    offsets = {}
    cur = 0
    task_doc_centroids_raw = np.zeros((n_tasks, head.input_dim), dtype=np.float64)
    task_doc_centroids_unit = np.zeros((n_tasks, head.input_dim), dtype=np.float32)
    task_qry_centroids_unit = np.zeros((n_tasks, head.input_dim), dtype=np.float32)
    same_task_rand_coherence = {}
    rng_base = np.random.RandomState(42)

    for t_idx, name in enumerate(task_names):
        q_arr, d_arr = tasks_arrays[name]
        offsets[name] = cur
        cur += len(d_arr)
        mu_d = d_arr.astype(np.float64).mean(axis=0)
        task_doc_centroids_raw[t_idx] = mu_d
        task_doc_centroids_unit[t_idx] = (mu_d / np.linalg.norm(mu_d)).astype(np.float32)
        mu_q = q_arr.astype(np.float64).mean(axis=0)
        task_qry_centroids_unit[t_idx] = (mu_q / np.linalg.norm(mu_q)).astype(np.float32)

        # Random 20-doc within-task dense pairwise cosine baseline (50 draws).
        draws = []
        for _ in range(50):
            idx = rng_base.choice(len(d_arr), size=min(20, len(d_arr)), replace=False)
            vecs = d_arr[idx].astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(norms, 1e-12)
            gram = vecs @ vecs.T
            m = len(vecs)
            draws.append(float((gram.sum() - m) / (m * (m - 1))))
        same_task_rand_coherence[name] = {
            "mean": float(np.mean(draws)),
            "sd": float(np.std(draws, ddof=1)),
        }

    # --- C3 Part 1: Coarse 8-task inverse centroid -> weight geometry & encoding ---
    w_norm = F.normalize(head.weight.detach().float(), dim=-1).cpu().numpy()  # [10240, 2560]
    cos_task_w = task_doc_centroids_unit @ w_norm.T  # [8, 10240]
    task_centroid_geometry = {}
    top1_weight_neurons = []
    for t_idx, name in enumerate(task_names):
        sims = cos_task_w[t_idx]
        top5 = np.argsort(-sims)[:5]
        j_star = int(top5[0])
        top1_weight_neurons.append(j_star)
        other_max = float(np.max(np.delete(cos_task_w[:, j_star], t_idx)))
        task_centroid_geometry[name] = {
            "raw_centroid_norm": float(np.linalg.norm(task_doc_centroids_raw[t_idx])),
            "top1_weight_neuron": j_star,
            "top1_weight_cos": float(sims[j_star]),
            "top1_selectivity_gap": float(sims[j_star] - other_max),
            "top5_weight_neurons": [
                {"neuron": int(j), "cosine": float(sims[j])} for j in top5.tolist()
            ],
        }

    # Encode both unit-normalized and raw centroids at available k in {2, 16, 64}.
    centroid_encode_report = {}
    c_unit_t = torch.from_numpy(task_doc_centroids_unit).to(device)
    c_raw_t = torch.from_numpy(task_doc_centroids_raw.astype(np.float32)).to(device)
    avail_ks = [k for k in (2, 16, 64) if str(k) in doc_df_task and k <= hidden]
    for k in avail_ks:
        k_key = str(k)
        enc_unit = head.encode(c_unit_t, k).cpu().numpy()
        enc_raw = head.encode(c_raw_t, k).cpu().numpy()
        per_task_enc = {}
        recalls_unit, recalls_raw = [], []
        for t_idx, name in enumerate(task_names):
            emp_df = doc_df_task[k_key][t_idx]
            emp_topk = set(np.argsort(-emp_df)[:k].tolist())
            u_set = set(np.flatnonzero(enc_unit[t_idx] > 0).tolist())
            r_set = set(np.flatnonzero(enc_raw[t_idx] > 0).tolist())
            rec_u = len(u_set & emp_topk) / float(k)
            rec_r = len(r_set & emp_topk) / float(k)
            recalls_unit.append(rec_u)
            recalls_raw.append(rec_r)
            per_task_enc[name] = {
                "unit_centroid_neurons": sorted(u_set),
                "raw_centroid_neurons": sorted(r_set),
                "empirical_top_df_neurons": sorted(emp_topk),
                "unit_recall_vs_empirical_topk": rec_u,
                "raw_recall_vs_empirical_topk": rec_r,
                "unit_vs_raw_jaccard": (
                    len(u_set & r_set) / float(len(u_set | r_set)) if (u_set | r_set) else 0.0
                ),
            }
        centroid_encode_report[k_key] = {
            "mean_unit_recall_vs_empirical_topk": float(np.mean(recalls_unit)),
            "mean_raw_recall_vs_empirical_topk": float(np.mean(recalls_raw)),
            "per_task": per_task_enc,
        }

    # 8-task empirical clustering NMI & purity using each doc's single highest-activation neuron.
    all_true_task = np.concatenate(
        [np.full(len(tasks_arrays[name][1]), t_idx, dtype=np.int64) for t_idx, name in enumerate(task_names)]
    )
    top1_neurons_all = np.empty(len(all_true_task), dtype=np.int64)
    pos_ptr = 0
    for name in task_names:
        _, d_arr = tasks_arrays[name]
        for s in range(0, len(d_arr), batch_size):
            x = torch.from_numpy(d_arr[s : s + batch_size]).to(device=device, dtype=torch.float32)
            pre = head.preactivations(x)
            vals, idx = pre.topk(1, dim=-1)
            # Mark zero-vectors as -1 cluster.
            picked = torch.where(vals[:, 0] > 0, idx[:, 0], torch.full_like(idx[:, 0], -1))
            top1_neurons_all[pos_ptr : pos_ptr + len(x)] = picked.cpu().numpy()
            pos_ptr += len(x)
    top1_cluster_metrics = cluster_nmi_and_purity(all_true_task, top1_neurons_all)

    # --- C1 + C3 Part 2: Query-positive co-activation lift & qrels micro-clusters (>=5 pos) ---
    qrels_cluster_report = {}
    qpos_alignment_report = {}
    # Pre-build corpus ID -> row index maps per task.
    corpus_id_to_row = {
        name: {did: i for i, did in enumerate(tasks_meta[name]["corpus_ids"])} for name in task_names
    }
    rng_q = np.random.RandomState(1227)

    for k in avail_ks:
        k_key = str(k)
        total_pos_pairs = 0
        overlap_sum = 0.0
        recall_sum = 0.0
        rand_overlap_sum = 0.0
        neuron_q_pos_hits = np.zeros(hidden, dtype=np.int64)
        neuron_q_pos_total = np.zeros(hidden, dtype=np.int64)
        neuron_bg_expected = np.zeros(hidden, dtype=np.float64)

        # Micro-cluster metrics (queries with >= 5 judged positive docs in corpus).
        mc_count = 0
        mc_jacc_q, mc_rec_q, mc_rand_jacc_q = [], [], []
        mc_jacc_emp = []
        mc_top1_w_cos, mc_rand_w_cos = [], []
        mc_top1_precision, mc_top1_recall = [], []
        per_task_mc_counts = {}

        for t_idx, name in enumerate(task_names):
            task = tasks_meta[name]
            q_arr, d_arr = tasks_arrays[name]
            id_map = corpus_id_to_row[name]
            task_df = doc_df_task[k_key][t_idx]
            task_df_frac = task_df.astype(np.float64) / float(len(d_arr))

            # Collect all unique relevant doc rows for this task.
            q_pos_rows = []
            needed_docs = set()
            for qid in task["query_ids"]:
                rel = [id_map[d] for d, g in task["qrels"][qid].items() if g > 0 and d in id_map]
                q_pos_rows.append(rel)
                needed_docs.update(rel)
            needed_list = sorted(needed_docs)
            needed_pos = {row_i: pos_i for pos_i, row_i in enumerate(needed_list)}

            # Encode all queries and all judged-positive docs in this task.
            q_top_i_list = []
            for s in range(0, len(q_arr), batch_size):
                x = torch.from_numpy(q_arr[s : s + batch_size]).to(device=device, dtype=torch.float32)
                v, idx = head.preactivations(x).topk(k, dim=-1, sorted=True)
                idx = torch.where(v > 0, idx, torch.full_like(idx, -1))
                q_top_i_list.append(idx.cpu().numpy())
            q_supp = np.concatenate(q_top_i_list, axis=0)

            d_rel_arr = d_arr[needed_list]
            d_top_i_list, d_top_v_list = [], []
            for s in range(0, len(d_rel_arr), batch_size):
                x = torch.from_numpy(d_rel_arr[s : s + batch_size]).to(device=device, dtype=torch.float32)
                v, idx = head.preactivations(x).topk(k, dim=-1, sorted=True)
                pos = v > 0
                idx = torch.where(pos, idx, torch.full_like(idx, -1))
                v = torch.clamp(v, min=0.0)
                d_top_i_list.append(idx.cpu().numpy())
                d_top_v_list.append(v.cpu().numpy())
            d_supp = np.concatenate(d_top_i_list, axis=0)
            d_vals = np.concatenate(d_top_v_list, axis=0)

            # Random same-task docs for baseline overlap.
            rand_doc_rows = rng_q.choice(len(d_arr), size=min(1000, len(d_arr)), replace=False)
            x_r = torch.from_numpy(d_arr[rand_doc_rows]).to(device=device, dtype=torch.float32)
            rv, ri = head.preactivations(x_r).topk(k, dim=-1, sorted=True)
            rand_supp = torch.where(rv > 0, ri, torch.full_like(ri, -1)).cpu().numpy()

            # Positive-pair co-activation.
            eligible_clusters = []
            for qi, rel in enumerate(q_pos_rows):
                q_set = {int(j) for j in q_supp[qi] if j >= 0}
                if not q_set:
                    continue
                if len(rel) >= 5:
                    eligible_clusters.append((qi, q_set, rel))
                for r_i, doc_row in enumerate(rel):
                    d_set = {int(j) for j in d_supp[needed_pos[doc_row]] if j >= 0}
                    ov = len(q_set & d_set)
                    overlap_sum += ov
                    recall_sum += ov / float(len(q_set))
                    total_pos_pairs += 1
                    r_set = {int(j) for j in rand_supp[(qi + r_i) % len(rand_supp)] if j >= 0}
                    rand_overlap_sum += len(q_set & r_set)
                    for j in q_set:
                        neuron_q_pos_total[j] += 1
                        neuron_bg_expected[j] += task_df_frac[j]
                        if j in d_set:
                            neuron_q_pos_hits[j] += 1

            # Micro-cluster inverse centroid mapping for eligible queries (>= 5 relevant docs).
            per_task_mc_counts[name] = len(eligible_clusters)
            if len(eligible_clusters) >= 2:
                centroids = []
                for _, _, rel in eligible_clusters:
                    mu = d_arr[rel].astype(np.float64).mean(axis=0)
                    centroids.append((mu / np.linalg.norm(mu)).astype(np.float32))
                c_mat = np.stack(centroids, axis=0)
                c_t = torch.from_numpy(c_mat).to(device)
                cv, ci = head.preactivations(c_t).topk(k, dim=-1, sorted=True)
                c_supp = torch.where(cv > 0, ci, torch.full_like(ci, -1)).cpu().numpy()
                alive_global = np.flatnonzero(doc_df_task[k_key].sum(axis=0) > 0)

                for idx_c, (qi, q_set, rel) in enumerate(eligible_clusters):
                    c_set = {int(j) for j in c_supp[idx_c] if j >= 0}
                    if not c_set:
                        continue
                    mc_count += 1
                    union = len(c_set | q_set)
                    mc_jacc_q.append(len(c_set & q_set) / float(union) if union else 0.0)
                    mc_rec_q.append(len(c_set & q_set) / float(len(q_set)))
                    other_c = (idx_c + 1 + rng_q.randint(0, len(eligible_clusters) - 1)) % len(eligible_clusters)
                    if other_c == idx_c:
                        other_c = (idx_c + 1) % len(eligible_clusters)
                    o_set = {int(j) for j in c_supp[other_c] if j >= 0}
                    u_o = len(o_set | q_set)
                    mc_rand_jacc_q.append(len(o_set & q_set) / float(u_o) if u_o else 0.0)

                    # Empirical mean sparse code top-k of cluster docs.
                    emp_scores = Counter()
                    for doc_row in rel:
                        p_i = needed_pos[doc_row]
                        for j, val in zip(d_supp[p_i].tolist(), d_vals[p_i].tolist()):
                            if j >= 0 and val > 0:
                                emp_scores[j] += val
                    emp_set = {j for j, _ in emp_scores.most_common(k)}
                    u_e = len(c_set | emp_set)
                    mc_jacc_emp.append(len(c_set & emp_set) / float(u_e) if u_e else 0.0)

                    # Weight geometry of centroid's top-1 neuron vs random alive weight vector.
                    j_top1 = int(c_supp[idx_c, 0])
                    if j_top1 >= 0:
                        mc_top1_w_cos.append(float(c_mat[idx_c] @ w_norm[j_top1]))
                        j_rand = int(alive_global[rng_q.randint(0, len(alive_global))])
                        mc_rand_w_cos.append(float(c_mat[idx_c] @ w_norm[j_rand]))
                        # Selectivity of top-1 neuron on this cluster inside the same task.
                        hits_in_cluster = sum(
                            1 for doc_row in rel if j_top1 in d_supp[needed_pos[doc_row]]
                        )
                        df_t = int(task_df[j_top1])
                        mc_top1_recall.append(hits_in_cluster / float(len(rel)))
                        mc_top1_precision.append(hits_in_cluster / float(df_t) if df_t > 0 else 0.0)

        # Summarize per-neuron enrichment over neurons with >= 10 query-positive occurrences.
        valid_n = neuron_q_pos_total >= 10
        obs_rate = np.divide(
            neuron_q_pos_hits[valid_n],
            neuron_q_pos_total[valid_n],
            out=np.zeros(int(valid_n.sum())),
            where=neuron_q_pos_total[valid_n] > 0,
        )
        exp_rate = neuron_bg_expected[valid_n] / neuron_q_pos_total[valid_n]
        lifts = (obs_rate + 1e-6) / (exp_rate + 1e-6)
        log2_lifts = np.log2(lifts)
        qpos_alignment_report[k_key] = {
            "total_positive_pairs": int(total_pos_pairs),
            "mean_shared_active_neurons_pos": float(overlap_sum / total_pos_pairs) if total_pos_pairs else 0.0,
            "mean_shared_active_neurons_rand_same_task": float(rand_overlap_sum / total_pos_pairs) if total_pos_pairs else 0.0,
            "mean_query_active_recall_in_pos_doc": float(recall_sum / total_pos_pairs) if total_pos_pairs else 0.0,
            "neurons_with_ge10_qpos_evals": int(valid_n.sum()),
            "median_coactivation_lift_ratio": float(np.median(lifts)) if lifts.size else 0.0,
            "mean_log2_coactivation_lift": float(np.mean(log2_lifts)) if log2_lifts.size else 0.0,
            "median_log2_coactivation_lift": float(np.median(log2_lifts)) if log2_lifts.size else 0.0,
        }
        qrels_cluster_report[k_key] = {
            "n_micro_clusters_ge5_pos": int(mc_count),
            "per_task_cluster_counts": per_task_mc_counts,
            "centroid_vs_query_jaccard_mean": float(np.mean(mc_jacc_q)) if mc_jacc_q else 0.0,
            "centroid_vs_query_recall_mean": float(np.mean(mc_rec_q)) if mc_rec_q else 0.0,
            "random_same_task_centroid_vs_query_jaccard_mean": float(np.mean(mc_rand_jacc_q)) if mc_rand_jacc_q else 0.0,
            "centroid_vs_empirical_cluster_topk_jaccard_mean": float(np.mean(mc_jacc_emp)) if mc_jacc_emp else 0.0,
            "top1_neuron_weight_cos_mean": float(np.mean(mc_top1_w_cos)) if mc_top1_w_cos else 0.0,
            "random_alive_weight_cos_mean": float(np.mean(mc_rand_w_cos)) if mc_rand_w_cos else 0.0,
            "top1_neuron_cluster_recall_mean": float(np.mean(mc_top1_recall)) if mc_top1_recall else 0.0,
            "top1_neuron_cluster_precision_mean": float(np.mean(mc_top1_precision)) if mc_top1_precision else 0.0,
        }

    # --- C1/C2: Stratified neuron panel — within-task dense coherence lift + c-TF-IDF profiles ---
    # Build global background token DF across the 8 corpora (once per model call; fast ~5s).
    global_bg_terms: Counter = Counter()
    task_bg_terms: dict[str, Counter] = {name: Counter() for name in task_names}
    total_corpus_docs = 0
    for name in task_names:
        corpus_map = task_texts[name]["corpus"]
        t_counter = task_bg_terms[name]
        for did in tasks_meta[name]["corpus_ids"]:
            toks = tokenize_doc_set(corpus_map[did])
            t_counter.update(toks)
            total_corpus_docs += 1
        global_bg_terms.update(t_counter)

    forward_panel_report = {}
    for k in interp_ks:
        k_key = str(k)
        df_global = doc_df_task[k_key].sum(axis=0)
        order = np.argsort(-df_global, kind="mergesort")
        eligible = np.flatnonzero(df_global >= 20)
        rng_p = np.random.RandomState(42 + k)

        # Stratified selection: top-30 hub, 30 mid-DF, 30 low-DF (>=20), + up to 60 random eligible.
        top30 = order[:30].tolist()
        elig_sorted = eligible[np.argsort(-df_global[eligible], kind="mergesort")]
        n_el = len(elig_sorted)
        mid_start = max(0, n_el // 2 - 15)
        mid30 = elig_sorted[mid_start : mid_start + 30].tolist()
        low30 = elig_sorted[max(0, n_el - 30) :].tolist()
        pool_rest = [int(j) for j in eligible.tolist() if j not in set(top30 + mid30 + low30)]
        rand_extra = (
            rng_p.choice(pool_rest, size=min(60, len(pool_rest)), replace=False).tolist()
            if pool_rest
            else []
        )

        stratum_of: dict[int, str] = {}
        for j in top30:
            stratum_of[int(j)] = "top_hub"
        for j in mid30:
            stratum_of.setdefault(int(j), "medium_df")
        for j in low30:
            stratum_of.setdefault(int(j), "low_df_ge20")
        for j in rand_extra:
            stratum_of.setdefault(int(j), "random_alive_ge20")
        panel_ids = sorted(stratum_of)
        panel_tensor = torch.tensor(panel_ids, dtype=torch.long, device=device)
        n_panel = len(panel_ids)

        # Streaming top-50 activating documents globally AND within modal task for every panel neuron.
        top_m = 50
        best_v = np.full((n_panel, top_m), -1.0, dtype=np.float32)
        best_task = np.full((n_panel, top_m), -1, dtype=np.int16)
        best_row = np.full((n_panel, top_m), -1, dtype=np.int32)

        # Also track modal task per panel neuron (balanced by task size).
        task_counts_vec = np.array([len(tasks_arrays[n][1]) for n in task_names], dtype=np.float64)
        panel_modal_task = {}
        for p_idx, j in enumerate(panel_ids):
            rates = doc_df_task[k_key][:, j].astype(np.float64) / task_counts_vec
            panel_modal_task[p_idx] = int(np.argmax(rates))

        modal_v = np.full((n_panel, 20), -1.0, dtype=np.float32)
        modal_row = np.full((n_panel, 20), -1, dtype=np.int32)

        for t_idx, name in enumerate(task_names):
            _, d_arr = tasks_arrays[name]
            for s in range(0, len(d_arr), batch_size):
                x = torch.from_numpy(d_arr[s : s + batch_size]).to(device=device, dtype=torch.float32)
                z = head.encode(x, k)
                sub = z[:, panel_tensor]  # [B, n_panel]
                # Only update neurons that have at least one positive activation in this batch.
                col_max = sub.max(dim=0).values
                active_cols = torch.nonzero(col_max > 0, as_tuple=False).view(-1).cpu().tolist()
                if not active_cols:
                    continue
                sub_cpu = sub[:, active_cols].cpu().numpy()  # [B, len(active_cols)]
                b_len = sub_cpu.shape[0]
                rows_abs = np.arange(s, s + b_len, dtype=np.int32)
                for local_i, p_idx in enumerate(active_cols):
                    vals = sub_cpu[:, local_i]
                    pos_mask = vals > 0
                    if not np.any(pos_mask):
                        continue
                    p_vals = vals[pos_mask]
                    p_rows = rows_abs[pos_mask]
                    # Global top-50 merge.
                    if p_vals.max() > best_v[p_idx, -1]:
                        cat_v = np.concatenate([best_v[p_idx], p_vals])
                        cat_t = np.concatenate([best_task[p_idx], np.full(len(p_vals), t_idx, dtype=np.int16)])
                        cat_r = np.concatenate([best_row[p_idx], p_rows])
                        ord_i = np.argsort(-cat_v)[:top_m]
                        best_v[p_idx] = cat_v[ord_i]
                        best_task[p_idx] = cat_t[ord_i]
                        best_row[p_idx] = cat_r[ord_i]
                    # Modal-task top-20 merge.
                    if panel_modal_task[p_idx] == t_idx and p_vals.max() > modal_v[p_idx, -1]:
                        cat_v = np.concatenate([modal_v[p_idx], p_vals])
                        cat_r = np.concatenate([modal_row[p_idx], p_rows])
                        ord_i = np.argsort(-cat_v)[:20]
                        modal_v[p_idx] = cat_v[ord_i]
                        modal_row[p_idx] = cat_r[ord_i]

        # Compute within-task dense coherence lift & qualitative profiles.
        coherence_by_stratum: dict[str, list[dict]] = {}
        qualitative_profiles = []
        # Select top-15 hubs + 15 specific neurons (5 medium, 5 low, 5 random) for full profiles.
        profile_set = set(top30[:15])
        for grp in (mid30, low30, rand_extra):
            added = 0
            for j in grp:
                if j not in profile_set:
                    profile_set.add(j)
                    added += 1
                    if added == 5:
                        break

        for p_idx, j in enumerate(panel_ids):
            m_tidx = panel_modal_task[p_idx]
            m_task = task_names[m_tidx]
            valid_m = modal_v[p_idx] > 0
            m_rows = modal_row[p_idx][valid_m]
            coherence = None
            lift = None
            if len(m_rows) >= 5:
                vecs = tasks_arrays[m_task][1][m_rows].astype(np.float32)
                vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
                gram = vecs @ vecs.T
                m_cnt = len(vecs)
                coherence = float((gram.sum() - m_cnt) / (m_cnt * (m_cnt - 1)))
                lift = coherence - same_task_rand_coherence[m_task]["mean"]

            raw_c = doc_df_task[k_key][:, j].astype(np.float64)
            bal_c = raw_c / task_counts_vec
            rec = {
                "neuron": int(j),
                "stratum": stratum_of[j],
                "doc_df": int(df_global[j]),
                "modal_task": m_task,
                "modal_task_docs_found": int(len(m_rows)),
                "task_purity_raw": float(raw_c.max() / raw_c.sum()) if raw_c.sum() > 0 else 0.0,
                "task_entropy_balanced": normalized_entropy(bal_c),
                "within_task_dense_coherence": coherence,
                "same_task_random_coherence": same_task_rand_coherence[m_task]["mean"],
                "coherence_lift": lift,
            }
            coherence_by_stratum.setdefault(stratum_of[j], []).append(rec)

            if j in profile_set:
                # Compute log-odds distinctive terms from top-50 global activating docs.
                valid_g = best_v[p_idx] > 0
                g_tasks = best_task[p_idx][valid_g]
                g_rows = best_row[p_idx][valid_g]
                g_vals = best_v[p_idx][valid_g]
                term_counts: Counter = Counter()
                top5_docs = []
                for idx_g in range(len(g_rows)):
                    tn = task_names[int(g_tasks[idx_g])]
                    did = tasks_meta[tn]["corpus_ids"][int(g_rows[idx_g])]
                    txt = task_texts[tn]["corpus"][did]
                    term_counts.update(tokenize_doc_set(txt))
                    if idx_g < 5:
                        snippet = " ".join(txt.split())[:220]
                        top5_docs.append(
                            {
                                "task": tn,
                                "doc_id": did,
                                "activation": round(float(g_vals[idx_g]), 4),
                                "snippet": snippet,
                            }
                        )
                distinctive_global = log_odds_distinctive_terms(
                    term_counts, global_bg_terms, len(g_rows), total_corpus_docs, top_n=10
                )
                # Also compute within-modal-task distinctive terms to separate topic from domain!
                m_term_counts: Counter = Counter()
                for mr in m_rows:
                    did = tasks_meta[m_task]["corpus_ids"][int(mr)]
                    m_term_counts.update(tokenize_doc_set(task_texts[m_task]["corpus"][did]))
                distinctive_within_task = log_odds_distinctive_terms(
                    m_term_counts,
                    task_bg_terms[m_task],
                    len(m_rows),
                    len(tasks_meta[m_task]["corpus_ids"]),
                    top_n=8,
                )
                qualitative_profiles.append(
                    {
                        **rec,
                        "distinctive_terms_global": distinctive_global,
                        "distinctive_terms_within_modal_task": distinctive_within_task,
                        "top5_docs": top5_docs,
                    }
                )

        # Aggregate coherence stats per stratum.
        stratum_summary = {}
        all_lifts = []
        for st, recs in coherence_by_stratum.items():
            lifts = [r["coherence_lift"] for r in recs if r["coherence_lift"] is not None]
            cohs = [r["within_task_dense_coherence"] for r in recs if r["within_task_dense_coherence"] is not None]
            ents = [r["task_entropy_balanced"] for r in recs]
            all_lifts.extend(lifts)
            stratum_summary[st] = {
                "n_neurons": len(recs),
                "n_with_coherence": len(lifts),
                "mean_coherence": float(np.mean(cohs)) if cohs else None,
                "mean_coherence_lift": float(np.mean(lifts)) if lifts else None,
                "median_coherence_lift": float(np.median(lifts)) if lifts else None,
                "frac_positive_lift": float(np.mean([x > 0 for x in lifts])) if lifts else None,
                "mean_task_entropy_balanced": float(np.mean(ents)) if ents else None,
            }
        qualitative_profiles.sort(key=lambda r: (r["stratum"] != "top_hub", -r["doc_df"]))
        forward_panel_report[k_key] = {
            "stratum_summary": stratum_summary,
            "overall_mean_coherence_lift": float(np.mean(all_lifts)) if all_lifts else None,
            "overall_median_coherence_lift": float(np.median(all_lifts)) if all_lifts else None,
            "qualitative_profiles": qualitative_profiles,
        }

    return {
        "model": head.name,
        "same_task_random_dense_coherence": same_task_rand_coherence,
        "inverse_coarse_8task": {
            "unique_top1_weight_neurons_across_8_tasks": int(len(set(top1_weight_neurons))),
            "mean_top1_weight_cos": float(
                np.mean([v["top1_weight_cos"] for v in task_centroid_geometry.values()])
            ),
            "mean_top1_selectivity_gap": float(
                np.mean([v["top1_selectivity_gap"] for v in task_centroid_geometry.values()])
            ),
            "per_task_geometry": task_centroid_geometry,
            "centroid_encoding": centroid_encode_report,
            "empirical_top1_doc_clustering": top1_cluster_metrics,
        },
        "inverse_fine_qrels_micro_clusters": qrels_cluster_report,
        "forward_query_positive_alignment": qpos_alignment_report,
        "forward_panel_monosemanticity": forward_panel_report,
    }


def run_all(
    cfg: dict,
    output: Path,
    stage: Path,
    results_dir: Path,
    released_index_path: Path | None = None,
    task_texts_path: Path | None = None,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("E12 sparse analysis requires the allocated GPU")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing run dir: {output}")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")

    started = time.monotonic()
    frozen_index = checked_index(cfg)
    task_names = list(frozen_index["tasks"].keys())
    if released_index_path is not None:
        released_index = json.loads(released_index_path.read_text())
        expected_sha = digest({k: v for k, v in released_index.items() if k != "sha256"})
        if released_index.get("sha256") != expected_sha:
            raise ValueError("Pre-audited released_index checksum mismatch")
        if task_texts_path is not None:
            logger.info("Loading pre-bundled offline task texts from %s", task_texts_path)
            with gzip.open(task_texts_path, "rt", encoding="utf-8") as gz:
                task_texts = json.load(gz)
            for name, task in frozen_index["tasks"].items():
                if not set(task["corpus_ids"]) <= set(task_texts[name]["corpus"]):
                    raise ValueError(f"Bundled corpus texts incomplete for {name}")
                if not set(task["query_ids"]) <= set(task_texts[name]["queries"]):
                    raise ValueError(f"Bundled query texts incomplete for {name}")
        else:
            task_texts = {}
            for name, task in frozen_index["tasks"].items():
                logger.info("Loading offline texts for %s", name)
                task_texts[name] = {
                    "queries": text_map(next(iter(load_source(task["source"], "queries").values()))),
                    "corpus": text_map(next(iter(load_source(task["source"], "corpus").values())), True),
                }
    else:
        released_index, task_texts = audit_released_cache_index(cfg, frozen_index)

    output.mkdir(parents=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "audit.json",
        {
            "decision": cfg["decision"],
            "provenance": provenance(cfg),
            "frozen_index_sha256": frozen_index["sha256"],
            "released_cache_root": released_index["root"],
            "released_model_tag": released_index["model_tag"],
            "released_shards": {
                t: [{"side": s["side"], "sha256": s["sha256"], "shape": s["shape"]} for s in released_index["tasks"][t]["shards"]]
                for t in task_names
            },
        },
    )

    # Pre-load both caches from node-local NVMe staging (each ~2.5 GB fp32, fits easily in RAM!).
    logger.info("Staging frozen Qwen3-4B 8-task embeddings to %s", stage)
    frozen_arrays = {
        name: load_task_arrays(frozen_index["tasks"][name], stage / "frozen") for name in task_names
    }
    logger.info("Staging released CSRv2 LoRA-Qwen 8-task embeddings to %s", stage)
    released_arrays = {
        name: load_task_arrays(released_index["tasks"][name], stage / "released")
        for name in task_names
    }

    dead_hub_all = {}
    ablation_all = {}
    interp_all = {}
    anchor_checks = {}

    for spec in cfg["models"]:
        t0 = time.monotonic()
        logger.info("=== Running E12 analysis for %s (%s) ===", spec["name"], spec["role"])
        idx_for_check = None if spec["kind"] == "sae_released" else frozen_index
        head, meta = load_sparse_head(spec, idx_for_check)
        head = head.to(device).eval()

        if spec["cache"] == "released_lora":
            t_meta = released_index["tasks"]
            t_arrays = released_arrays
        else:
            t_meta = frozen_index["tasks"]
            t_arrays = frozen_arrays

        # Module A + B(DF stats) for ALL models (primary + diagnostic).
        report_ab, df_by_k, doc_df_task = analyze_dead_and_hub_neurons(
            head,
            t_arrays,
            task_names,
            cfg["ks_dead"],
            spec["batch_size"],
            device,
        )
        report_ab["metadata"] = meta
        dead_hub_all[spec["name"]] = report_ab
        write_json(results_dir / f"dead_hub_{spec['name']}.json", report_ab)

        # Module B (causal ablation) & Module C (interpretability) for primary 3 models.
        if spec["role"] == "primary":
            logger.info("Running Module B causal hub ablation for %s", spec["name"])
            ab_res = run_causal_hub_ablation(
                head,
                t_meta,
                t_arrays,
                task_names,
                df_by_k,
                cfg["ablation_ks"],
                cfg["ablation_top_ms"],
                cfg["ablation_random_ms"],
                cfg["ablation_random_seeds"],
                spec["batch_size"],
                device,
            )
            ablation_all[spec["name"]] = ab_res
            write_json(results_dir / f"ablation_{spec['name']}.json", ab_res)

            # Verify unmasked baseline against existing reference summaries when provided!
            if spec.get("anchor_summary"):
                ref = json.loads(Path(spec["anchor_summary"]).read_text())
                checks = []
                for k in cfg["ablation_ks"]:
                    for proto in ("full_test", "heldout"):
                        actual = ab_res["per_k"][str(k)]["conditions"]["baseline"][proto]
                        expected = ref["per_k"][str(k)][proto]
                        err = abs(actual - expected)
                        if err > 1e-4:
                            raise ValueError(
                                f"Anchor mismatch {spec['name']} k={k} {proto}: actual={actual} expected={expected}"
                            )
                        checks.append({"k": k, "protocol": proto, "actual": actual, "expected": expected, "abs_err": err})
                anchor_checks[spec["name"]] = {"status": "passed", "max_abs_err": max(c["abs_err"] for c in checks), "checks": checks}

            logger.info("Running Module C forward + inverse interpretability for %s", spec["name"])
            interp_res = analyze_interpretability(
                head,
                t_meta,
                t_arrays,
                task_texts,
                task_names,
                doc_df_task,
                cfg["interp_ks"],
                spec["batch_size"],
                device,
            )
            interp_all[spec["name"]] = interp_res
            write_json(results_dir / f"interpretability_{spec['name']}.json", interp_res)

        logger.info("Completed %s in %.1fs", spec["name"], time.monotonic() - t0)
        del head
        torch.cuda.empty_cache()

    # Write compact combined CSVs and master summary to results/E12/.
    dead_rows = []
    for name, rep in dead_hub_all.items():
        for k_key, stats in rep["per_k"].items():
            dead_rows.append(
                {
                    "model": name,
                    "role": rep["metadata"]["role"],
                    "k": k_key,
                    "doc_dead_ratio": stats["doc_dead_ratio"],
                    "doc_alive_count": stats["doc_alive_count"],
                    "query_dead_ratio": stats["query_dead_ratio"],
                    "doc_rare_lt_1e3_ratio": stats["doc_rare_lt_1e3_ratio"],
                    "doc_mean_nnz": stats["doc_mean_nnz"],
                    "max_doc_df_fraction": stats["max_doc_df_fraction"],
                    "top10_posting_share": stats["top10_posting_share"],
                    "top100_posting_share": stats["top100_posting_share"],
                    "gini_all_10240": stats["gini_all_10240"],
                    "gini_alive": stats["gini_alive"],
                    "doc_flops_collision": stats["doc_flops_collision"],
                    "qd_flops_collision": stats["qd_flops_collision"],
                    "expected_postings_scanned_per_query": stats["expected_postings_scanned_per_query"],
                    "alive_task_entropy_balanced_mean": stats["alive_task_entropy_balanced_mean"],
                }
            )
    with (results_dir / "dead_and_hub_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dead_rows[0]))
        w.writeheader()
        w.writerows(dead_rows)

    ablation_rows = []
    for name, ab in ablation_all.items():
        for k_key, block in ab["per_k"].items():
            for cond_id, slot in block["conditions"].items():
                if cond_id.startswith("random_"):
                    continue
                ablation_rows.append(
                    {
                        "model": name,
                        "k": k_key,
                        "condition": cond_id,
                        "mode": slot["mode"],
                        "m": slot["m"],
                        "full_test": slot["full_test"],
                        "delta_full_test": slot["delta_full_test"],
                        "heldout": slot["heldout"],
                        "delta_heldout": slot["delta_heldout"],
                        "doc_zero_vectors": slot["doc_zero_vectors"],
                        "query_zero_vectors": slot["query_zero_vectors"],
                    }
                )
            for rand_id, rslot in block["random_controls_summary"].items():
                ablation_rows.append(
                    {
                        "model": name,
                        "k": k_key,
                        "condition": rand_id,
                        "mode": "random_mean",
                        "m": int(rand_id.split("_m")[-1]),
                        "full_test": rslot["full_test_mean"],
                        "delta_full_test": rslot["delta_full_test_mean"],
                        "heldout": rslot["heldout_mean"],
                        "delta_heldout": rslot["delta_heldout_mean"],
                        "doc_zero_vectors": -1,
                        "query_zero_vectors": -1,
                    }
                )
    with (results_dir / "causal_ablation_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0]))
        w.writeheader()
        w.writerows(ablation_rows)

    master = {
        "status": "completed",
        "decision": cfg["decision"],
        "reviewed_source_commit": os.environ.get("EVAL_COMMIT", provenance(cfg)["git_commit"]),
        "provenance": provenance(cfg),
        "elapsed_seconds": time.monotonic() - started,
        "anchor_checks": anchor_checks,
        "models_analyzed": [s["name"] for s in cfg["models"]],
        "primary_models": [s["name"] for s in cfg["models"] if s["role"] == "primary"],
        "output_files": sorted(p.name for p in results_dir.iterdir() if p.is_file()),
    }
    write_json(results_dir / "summary.json", master)
    write_json(output / "summary.json", master)
    logger.info("E12 sparse analysis completed in %.1fs", master["elapsed_seconds"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results/E12"))
    parser.add_argument("--released-index", type=Path, default=None)
    parser.add_argument("--task-texts", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_all(
        load_config(args.config),
        args.root,
        args.stage,
        args.results_dir,
        args.released_index,
        args.task_texts,
    )


if __name__ == "__main__":
    main()
