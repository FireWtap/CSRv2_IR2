"""E11: CPU retrieval benchmark on MS MARCO 1M: CSRv2 codes + Seismic vs dense / MRL + FAISS (ledger D-010).

Extension beyond the paper. The paper times retrieval on GPU with batched sparse matmul (Tab. 2, E7); here
every method runs on the same CPU node, as search is usually served. Inputs are the E7 MS MARCO 1M
artifacts (Qwen3-4B dense + released CSRv2-retrieval adapter outputs, before the SAE; queries prompted,
passages raw). The released SAE (h=10240) turns the adapter outputs into k-sparse codes here.

Representations, each with an exact search (ground truth for ANN fidelity) and approximate indexes:
  dense   d=2560        FAISS IndexFlatIP (exact), IndexHNSWFlat (efSearch sweep), IndexIVFFlat (nprobe sweep)
  mrl     d=k           first k dims, renormalized (E2 protocol); flat + optional HNSW / IVF
  IVF (inverted file, k-means lists) is the dense counterpart of an inverted index: `dense_methods` faiss_ivf.
  csrv2   k nonzeros    exact inverted index (numpy, term-at-a-time), Seismic brute-force forward scan
                        (Rust, exact), Seismic index (n_postings x heap_factor sweep),
                        kANNolo HNSW over the sparse codes (efSearch sweep, same graph params as FAISS)
  splade  k nonzeros    naver/splade-v3 vectors encoded by the GPU part (E7/E10 artifacts), pruned exactly as there
                        (top-k positive weights of queries AND passages, ties to the lower vocab id, raw dot
                        product, no normalization); same sparse methods as csrv2 (numba exact, Seismic, kANNolo)
  csrv2_linear k nonzeros the GPU part's selected CSRv2-linear head (E5, D-030; one linear 2560->10240 sparse layer on
                        the cached fp32 Qwen vectors, no adapter): top-k pre-activations, ReLU, L2-normalized (cosine),
                        exactly as on GPU (E7 linear.py); same sparse methods as csrv2
  kANNolo HNSW is also run on chosen MRL dims (`kannolo_mrl_dims`) as a library control: if it matches FAISS
  HNSW there, the CSRv2-vs-MRL HNSW gap is the representation, not the library.
Codes are L2-normalized, so the inner product every index computes equals the cosine of E6b (mteb).

Per (method, setting) one row in points.csv: MRR@10, nDCG@10, Recall@10 against MS MARCO qrels, score-recall
against the exact search of the same representation, single-thread latency per query (mean/p50/p99),
batch throughput with all threads, index bytes, build time. This is what the Pareto plots read.

    uv run python -m csrv2_repro.e11_cpu_ann --config configs/E11_msmarco1m_cpu.toml
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from csrv2_repro.common import RESULTS, load_config, provenance, write_json

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------- data
def load_inputs(cfg: dict) -> dict:
    """Query/passage ids aligned with the embedding rows, qrels as row indices, optional subset."""
    art = Path(cfg["data"]["artifact_dir"])
    inp = Path(cfg["data"]["inputs_dir"])
    qids = []
    with open(inp / "manifest.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            if rec["role"] != "query":
                break
            qids.append(rec["id"])
    pids = (inp / "passage_ids.txt").read_text().split()
    meta = json.loads((art / "metadata.json").read_text())
    if not meta.get("complete"):
        raise RuntimeError(f"{art} is not complete")
    shapes = {n: np.load(art / f"{n}.npy", mmap_mode="r").shape for n in ("dense_query", "dense_document")}
    if shapes["dense_query"][0] != len(qids) or shapes["dense_document"][0] != len(pids):
        raise RuntimeError(f"row counts {shapes} do not match ids ({len(qids)} queries, {len(pids)} passages)")

    pid_row = {p: i for i, p in enumerate(pids)}
    qrels: dict[int, set[int]] = {}
    for line in (inp / "qrels.tsv").read_text().splitlines():
        qid, _, pid, rel = line.split("\t")
        if int(rel) > 0:
            qrels.setdefault(qid, set()).add(pid_row[pid])

    q_rows = np.array([i for i, q in enumerate(qids) if q in qrels])
    if cfg["data"].get("max_queries"):
        q_rows = q_rows[: cfg["data"]["max_queries"]]
    rel_rows = sorted({r for i in q_rows for r in qrels[qids[i]]})
    d_rows = np.arange(len(pids))
    if cfg["data"].get("max_docs"):  # smoke / scaling runs: judged passages + a prefix of the collection
        d_rows = np.union1d(np.arange(cfg["data"]["max_docs"]), rel_rows)
    remap = np.full(len(pids), -1, dtype=np.int64)
    remap[d_rows] = np.arange(len(d_rows))
    rels = [np.array(sorted(remap[list(qrels[qids[i]])])) for i in q_rows]
    logger.info("%d queries, %d passages, %d qrels", len(q_rows), len(d_rows), sum(map(len, rels)))
    return {"art": art, "q_rows": q_rows, "d_rows": d_rows, "rels": rels, "qids": qids, "pids": pids,
            "full_docs": len(d_rows) == len(pids), "meta": meta}


def load_rows(path: Path, rows: np.ndarray, full: bool, chunk: int = 65536) -> np.ndarray:
    a = np.load(path, mmap_mode="r")
    if full and len(rows) == a.shape[0]:
        out = np.empty(a.shape, dtype=np.float32)
        for i in range(0, a.shape[0], chunk):
            out[i : i + chunk] = a[i : i + chunk]
        return out
    return np.ascontiguousarray(a[rows], dtype=np.float32)


# ---------------------------------------------------------------------------------------- SPLADE
def load_splade_role(root: Path, role: str, want: list[str], dim: int) -> sp.csr_matrix:
    """Stack the CSR shards of one role (validated against their metadata) and reorder rows to `want` ids."""
    mats, ids = [], []
    for meta in sorted((root / role).glob("*.json")):
        rec = json.loads(meta.read_text())
        m = sp.load_npz(meta.with_suffix(".npz")).tocsr()
        if m.shape != (rec["rows"], dim) or m.nnz != rec["nnz"] or len(rec["ids"]) != rec["rows"]:
            raise RuntimeError(f"SPLADE shard differs from its metadata: {meta}")
        mats.append(m)
        ids.extend(rec["ids"])
    pos = {x: i for i, x in enumerate(ids)}
    if len(pos) != len(ids) or any(x not in pos for x in want):
        raise RuntimeError(f"SPLADE {role} ids do not cover the E11 inputs")
    m = sp.vstack(mats, format="csr")[np.array([pos[x] for x in want])]
    m.sort_indices()
    return m.astype(np.float32)


def load_splade(scfg: dict, inp: dict) -> tuple[sp.csr_matrix, sp.csr_matrix, dict]:
    """Unpruned SPLADE query/passage vectors in E11 row order; checks model, revision and manifest identity."""
    root = Path(scfg["artifact_dir"])
    meta = json.loads((root / "metadata.json").read_text())
    ident = json.loads((root / "identity.json").read_text())
    if meta["status"] != "complete":
        raise RuntimeError(f"{root} is not complete")
    for key in ("model", "revision", "manifest_sha256", "embedding_dim"):
        if ident[key] != scfg[key]:
            raise RuntimeError(f"SPLADE artifact {key}={ident[key]!r}, config expects {scfg[key]!r}")
    dim = ident["embedding_dim"]
    Q = load_splade_role(root, "query", [inp["qids"][i] for i in inp["q_rows"]], dim)
    D = load_splade_role(root, "document", [inp["pids"][i] for i in inp["d_rows"]], dim)
    return Q, D, {"identity": ident, "artifact_dir": str(root)}


def prune_topk(m: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Keep the k largest positive weights per row, ties to the lower feature id, no normalization.

    Same rule as the GPU part (E7 splade.prune, sources in predictions/E7/sparse_search_submission_20261204).
    """
    counts = np.minimum(np.diff(m.indptr), k)
    ptr = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    ind = np.empty(int(ptr[-1]), dtype=np.int32)
    val = np.empty(len(ind), dtype=np.float32)
    for r in range(m.shape[0]):
        b, e = m.indptr[r], m.indptr[r + 1]
        cols, vals = m.indices[b:e], m.data[b:e]
        if e - b > k:
            sel = np.lexsort((cols, -vals))[:k]
            sel.sort()
            cols, vals = cols[sel], vals[sel]
        ind[ptr[r] : ptr[r + 1]], val[ptr[r] : ptr[r + 1]] = cols, vals
    out = sp.csr_matrix((val, ind, ptr), shape=m.shape)
    out.eliminate_zeros()
    return out


# ------------------------------------------------------------------------------------- SAE codes
def load_sae(path: str):
    from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

    sae = SparseAutoEncoder.load(path)
    sae.eval()
    return sae


def sae_codes(sae, path: Path, rows: np.ndarray, kmax: int, batch: int = 8192):
    """Top-kmax SAE latents per row, sorted by pre-activation (descending), ReLU applied.

    Top-k of the SAE (TopK on pre-activations, then ReLU) is the first k of this list, so one pass serves
    every k <= kmax. Checked against SparseAutoEncoder.forward on the first batch.
    """
    import torch

    a = np.load(path, mmap_mode="r")
    idx = np.empty((len(rows), kmax), dtype=np.int32)
    val = np.empty((len(rows), kmax), dtype=np.float32)
    contiguous = len(rows) == a.shape[0]
    with torch.inference_mode():
        for s in range(0, len(rows), batch):
            x = torch.from_numpy(np.ascontiguousarray(
                a[s : s + batch] if contiguous else a[rows[s : s + batch]], dtype=np.float32))
            xp, _ = sae.preprocess(x)
            top = torch.topk(sae.encode_pre_act(xp), k=kmax, dim=-1)  # sorted=True
            idx[s : s + len(x)] = top.indices.numpy()
            val[s : s + len(x)] = torch.relu(top.values).numpy()
            if s == 0:
                for k in sorted({2, min(16, kmax), kmax}):
                    ref = sae({"sentence_embedding": x[:256].clone()}, max_active_dims=k)
                    ref = ref["sentence_embedding"].numpy()
                    mine = to_csr(idx[:256], val[:256], k, sae.hidden_dim, normalize=False).toarray()
                    if not np.allclose(ref, mine, atol=1e-5):
                        raise RuntimeError(f"prefix top-k codes differ from SAE forward at k={k}")
    return idx, val


def to_csr(idx: np.ndarray, val: np.ndarray, k: int, dim: int, normalize: bool = True) -> sp.csr_matrix:
    """k-sparse codes from the sorted top-kmax lists; drops ReLU zeros; rows L2-normalized (cosine)."""
    n = idx.shape[0]
    # explicit copies: with k == kmax the slices can be views, and sort_indices() below would reorder the caller's
    # val in place (happened for arrays of <= 256 rows, e.g. the CSRv2-linear canaries; full runs were unaffected)
    m = sp.csr_matrix(
        (np.array(val[:, :k], dtype=np.float32).ravel(), np.array(idx[:, :k], dtype=np.int64).ravel(),
         np.arange(0, n * k + 1, k)),
        shape=(n, dim),
    )
    m.eliminate_zeros()
    m.sort_indices()
    if normalize:
        norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        m = sp.diags(1.0 / norms).astype(np.float32) @ m
        m.sort_indices()
    return m.astype(np.float32)


def load_linear_head(lcfg: dict):
    """Portable CSRv2-linear head (weight, pre_bias, latent_bias) in a standard SparseAutoEncoder, after checking
    the file hashes and the exported cosine-score canaries (same checks as the GPU part's linear.py)."""
    import hashlib

    import torch
    from safetensors.torch import load_file
    from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

    root = Path(lcfg["head_dir"])

    def sha(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    for name, key in (("head.safetensors", "sha256"), ("metadata.json", "metadata_sha256"),
                      ("canaries.safetensors", "canaries_sha256")):
        if sha(root / name) != lcfg[key]:
            raise RuntimeError(f"changed CSRv2-linear file: {root / name}")
    meta = json.loads((root / "metadata.json").read_text())
    w = load_file(root / "head.safetensors", device="cpu")
    sae = SparseAutoEncoder(input_dim=meta["input_dim"], hidden_dim=meta["output_dim"], k=2, k_aux=0,
                            normalize=False).eval()
    with torch.no_grad():
        sae.encoder.weight.copy_(w["weight"])
        sae.pre_bias.copy_(w["pre_bias"])
        sae.latent_bias.copy_(w["latent_bias"])
    sae.requires_grad_(False)

    can = load_file(root / "canaries.safetensors", device="cpu")
    x = can["inputs"].numpy()
    checked = []
    with tempfile.TemporaryDirectory() as td:
        np.save(Path(td) / "x.npy", x)
        ci, cv = sae_codes(sae, Path(td) / "x.npy", np.arange(len(x)), max(lcfg["ks"]))
    for key, expected in can.items():
        if not key.startswith("csrv2_linear_k"):
            continue
        k = int(key.removeprefix("csrv2_linear_k").removesuffix("_scores"))
        if k > ci.shape[1]:
            continue
        c = to_csr(ci, cv, k, sae.hidden_dim).toarray()
        if not np.allclose(c[:8] @ c[8:].T, expected.numpy(), rtol=1e-5, atol=1e-5):
            raise RuntimeError(f"CSRv2-linear canary scores differ at k={k}")
        checked.append(k)
    if not set(lcfg["ks"]) <= set(checked):
        raise RuntimeError("missing CSRv2-linear canaries for the requested k")
    return sae, {"metadata": meta, "canary_ks": sorted(checked), "head_dir": str(root)}


def check_gpu_mrr(bench, n0: int, scfg: dict, k: int) -> None:
    """Exact rows of this k must reproduce the GPU part's MRR@10 for the same vectors (warning otherwise)."""
    gpu = scfg.get("gpu_mrr10", {}).get(str(k))
    for r in bench.rows[n0:]:
        if r["exact"] and gpu is not None:
            r["gpu_mrr10"], r["gpu_mrr10_diff"] = gpu, r["mrr@10"] - gpu
            if abs(r["mrr@10"] - gpu) > scfg.get("gpu_mrr10_tol", 0.05):
                logger.warning("%s: MRR@10 %.3f vs GPU %.3f", r["name"], r["mrr@10"], gpu)
    bench.flush()


def code_stats(D: sp.csr_matrix) -> dict:
    """What matters for an inverted index: nnz per doc, posting-list length distribution, dead dims."""
    nnz = np.diff(D.indptr)
    plen = np.bincount(D.indices, minlength=D.shape[1])
    live = np.sort(plen[plen > 0])[::-1]
    top1 = max(1, len(live) // 100)
    return {
        "docs": int(D.shape[0]), "nnz": int(D.nnz), "mean_nnz_per_doc": float(nnz.mean()),
        "empty_docs": int((nnz == 0).sum()), "live_dims": int(len(live)),
        "dead_dims": int(D.shape[1] - len(live)), "posting_len_mean": float(live.mean()),
        "posting_len_median": float(np.median(live)), "posting_len_max": int(live[0]),
        "posting_len_p99": float(np.percentile(live, 99)),
        "postings_share_top1pct_lists": float(live[:top1].sum() / live.sum()),
    }


# -------------------------------------------------------------------------------------- metrics
def topn_from_scores(scores: np.ndarray, n: int) -> np.ndarray:
    """Top n per row, ties broken by lower doc index (deterministic: k=2 codes tie a lot)."""
    out = np.empty((scores.shape[0], n), dtype=np.int64)
    for i, row in enumerate(scores):
        cand = np.argpartition(-row, n - 1)[:n] if n < len(row) else np.arange(len(row))
        thr = row[cand].min()
        cand = np.flatnonzero(row >= thr)
        order = np.lexsort((cand, -row[cand]))[:n]
        out[i] = cand[order]
    return out


def qrel_metrics(ids: np.ndarray, rels: list[np.ndarray], n: int = 10) -> dict:
    """MRR@n, nDCG@n (binary gains), Recall@n; x100. Unretrieved slots are -1."""
    mrr, ndcg, rec = [], [], []
    disc = 1.0 / np.log2(np.arange(2, n + 2))
    for row, rel in zip(ids[:, :n], rels):
        hit = np.isin(row, rel) & (row >= 0)
        first = np.flatnonzero(hit)
        mrr.append(1.0 / (first[0] + 1) if len(first) else 0.0)
        ndcg.append((hit * disc).sum() / disc[: min(len(rel), n)].sum())
        rec.append(hit.sum() / len(rel))
    return {f"mrr@{n}": 100 * float(np.mean(mrr)), f"ndcg@{n}": 100 * float(np.mean(ndcg)),
            f"recall@{n}": 100 * float(np.mean(rec))}


def score_recall(true_scores: np.ndarray, exact_kth: np.ndarray, eps: float = 1e-4) -> float:
    """Share of returned docs whose exact score reaches the exact n-th best: ANN fidelity, tie-proof."""
    return 100 * float((true_scores >= exact_kth[:, None] - eps).mean())


def latency_stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"lat_mean_ms": float(a.mean()), "lat_p50_ms": float(np.median(a)),
            "lat_p99_ms": float(np.percentile(a, 99))}


def time_single(fn, queries, warmup: int) -> dict:
    """fn(i) answers query i; single thread, one query at a time, after `warmup` untimed queries."""
    for i in range(min(warmup, len(queries))):
        fn(queries[i])
    ms = []
    for i in queries:
        t0 = time.perf_counter_ns()
        fn(i)
        ms.append((time.perf_counter_ns() - t0) / 1e6)
    return latency_stats(ms)


# --------------------------------------------------------------------------------------- runner
class Bench:
    def __init__(self, cfg: dict, inputs: dict, out_dir: Path):
        self.cfg, self.inp, self.out_dir = cfg, inputs, out_dir
        self.n = cfg.get("top_n", 10)
        self.threads = cfg.get("threads") or os.cpu_count()
        nq = len(inputs["q_rows"])
        rng = np.random.default_rng(cfg.get("seed", 42))
        self.lat_q = np.sort(rng.choice(nq, size=min(cfg.get("latency_queries", 500), nq), replace=False))
        self.warmup = cfg.get("warmup_queries", 50)
        self.rows: list[dict] = []
        (out_dir / "rankings").mkdir(parents=True, exist_ok=True)

    def record(self, row: dict, ids: np.ndarray, true_scores: np.ndarray | None, kth: np.ndarray | None):
        row.update(qrel_metrics(ids, self.inp["rels"], self.n))
        row["score_recall"] = score_recall(true_scores, kth) if kth is not None else 100.0
        np.save(self.out_dir / "rankings" / f"{row['name']}.npy", ids.astype(np.int32))
        logger.info("%s", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}))
        self.rows.append(row)
        self.flush()

    def flush(self):
        keys = sorted({k for r in self.rows for k in r}, key=lambda k: (k not in FIRST_COLS, k))
        keys = [k for k in FIRST_COLS if k in keys] + [k for k in keys if k not in FIRST_COLS]
        with open(self.out_dir / "points.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)

    # ---------------------------------------------------------------- dense (FAISS)
    def run_dense(self, rep: str, dim: int, Q: np.ndarray, D: np.ndarray, hnsw: dict | None):
        import faiss

        faiss.omp_set_num_threads(self.threads)
        t0 = time.perf_counter()
        flat = faiss.IndexFlatIP(dim)
        flat.add(D)
        build = time.perf_counter() - t0
        t0 = time.perf_counter()
        scores, ids = flat.search(Q, self.n)
        qps = len(Q) / (time.perf_counter() - t0)
        kth = scores[:, -1].copy()
        faiss.omp_set_num_threads(1)
        lat = time_single(lambda i: flat.search(Q[i : i + 1], self.n), self.lat_q[: self.cfg.get(
            "latency_queries_flat", 200)], self.warmup)
        base = {"rep": rep, "dim_or_k": dim, "threads_batch": self.threads}
        self.record({**base, "name": f"{rep}{dim}_flat", "method": "faiss_flat", "exact": True, "param": "",
                     "build_s": build, "index_bytes": int(D.nbytes), "qps_batch": qps, **lat}, ids, None, None)
        flat = None  # free before the HNSW build
        gc.collect()

        if rep == "mrl" and dim in self.cfg.get("kannolo_mrl_dims", []):
            self.run_kannolo(base, f"{rep}{dim}", D, Q, lambda i: Q[i], kth, true_scores=lambda ids: np.where(
                ids >= 0, np.einsum("qd,qnd->qn", Q, D[np.where(ids >= 0, ids, 0)]), -np.inf))
        ivf = self.cfg.get("ivf")
        if ivf and "faiss_ivf" in self.cfg.get("dense_methods", []) and (rep == "dense" or dim >= ivf.get("min_dim", 0)):
            self.run_ivf(base, rep, dim, Q, D, ivf, kth)
        if not hnsw or "faiss_hnsw" not in self.cfg.get("dense_methods", ["faiss_hnsw"]):
            return
        cache = self.cfg.get("index_cache_dir")
        tag = f"{rep}{dim}_hnsw_M{hnsw['M']}_efc{hnsw['ef_construction']}_n{len(D)}.faiss"
        path = Path(cache) / tag if cache else None
        faiss.omp_set_num_threads(self.threads)
        t0 = time.perf_counter()
        if path is not None and path.exists():
            index = faiss.read_index(str(path))
            build = json.loads(path.with_suffix(".json").read_text())["build_s"]
        else:
            index = faiss.IndexHNSWFlat(dim, hnsw["M"], faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = hnsw["ef_construction"]
            index.add(D)
            build = time.perf_counter() - t0
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                faiss.write_index(index, str(path))
                path.with_suffix(".json").write_text(json.dumps({"build_s": build, "threads": self.threads}))
        nbytes = int(faiss.serialize_index(index).nbytes)
        for ef in hnsw["ef_search"]:
            index.hnsw.efSearch = max(ef, self.n)
            faiss.omp_set_num_threads(self.threads)
            t0 = time.perf_counter()
            sc, ids = index.search(Q, self.n)
            qps = len(Q) / (time.perf_counter() - t0)
            faiss.omp_set_num_threads(1)
            lat = time_single(lambda i: index.search(Q[i : i + 1], self.n), self.lat_q, self.warmup)
            self.record({**base, "name": f"{rep}{dim}_hnsw_ef{ef}", "method": "faiss_hnsw", "exact": False,
                         "param": f"M={hnsw['M']},efC={hnsw['ef_construction']},efS={ef}",
                         "build_s": build, "index_bytes": nbytes, "qps_batch": qps, **lat},
                        ids, np.where(ids >= 0, sc, -np.inf), kth)
        index = None
        gc.collect()

    def run_ivf(self, base: dict, rep: str, dim: int, Q: np.ndarray, D: np.ndarray, ivf: dict, kth: np.ndarray):
        """FAISS IndexIVFFlat (inner product): k-means lists over the passages, nprobe lists scanned per query.

        Trained on a seeded sample of `train_per_list` x nlist passages (all passages if fewer); stores the full
        vectors, so returned scores are exact inner products.
        """
        import faiss

        nlist = ivf["nlist"]
        faiss.omp_set_num_threads(self.threads)
        t0 = time.perf_counter()
        quant = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quant, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        n_train = min(len(D), ivf.get("train_per_list", 64) * nlist)
        rows = np.sort(np.random.default_rng(self.cfg.get("seed", 42)).choice(len(D), n_train, replace=False))
        index.cp.seed = self.cfg.get("seed", 42)
        index.train(np.ascontiguousarray(D[rows]))
        index.add(D)
        build = time.perf_counter() - t0
        nbytes = int(faiss.serialize_index(index).nbytes)
        for nprobe in ivf["nprobe"]:
            index.nprobe = min(nprobe, nlist)
            faiss.omp_set_num_threads(self.threads)
            t0 = time.perf_counter()
            sc, ids = index.search(Q, self.n)
            qps = len(Q) / (time.perf_counter() - t0)
            faiss.omp_set_num_threads(1)
            lat = time_single(lambda i: index.search(Q[i : i + 1], self.n), self.lat_q, self.warmup)
            self.record({**base, "name": f"{rep}{dim}_ivf{nlist}_np{nprobe}", "method": "faiss_ivf", "exact": False,
                         "param": f"nlist={nlist},nprobe={nprobe},train={n_train}",
                         "build_s": build, "index_bytes": nbytes, "qps_batch": qps, **lat},
                        ids, np.where(ids >= 0, sc, -np.inf), kth)
        index = None
        gc.collect()

    # ---------------------------------------------------------------- sparse (numpy, Seismic)
    def run_sparse(self, k: int, Qs: sp.csr_matrix, Ds: sp.csr_matrix, scfg: dict, rep: str = "csrv2"):
        import seismic

        base = {"rep": rep, "dim_or_k": k, "threads_batch": self.threads}
        n = self.n

        # exact: chunked Q @ D^T (scipy, single-threaded), tie-broken top-n
        t0 = time.perf_counter()
        DT = Ds.T.tocsr()
        ids = np.empty((Qs.shape[0], n), dtype=np.int64)
        for s in range(0, Qs.shape[0], 512):
            ids[s : s + 512] = topn_from_scores((Qs[s : s + 512] @ DT).toarray(), n)
        qps = Qs.shape[0] / (time.perf_counter() - t0)
        true = self.sparse_scores(Qs, Ds, ids)
        kth = true[:, -1].copy()

        methods = self.cfg.get("sparse_methods", ["python_taat", "seismic_bruteforce", "seismic"])
        Dc = Ds.tocsc()
        Dc.sort_indices()
        ind, ptr, dat = Dc.indices, Dc.indptr, Dc.data
        inv_bytes = int(ind.nbytes + ptr.nbytes + dat.nbytes)

        if "python_taat" in methods:
            # exact, single query: term-at-a-time over the inverted index (posting lists = CSC columns)
            def taat(i):
                q = Qs.getrow(i)
                parts = [(ind[ptr[j] : ptr[j + 1]], dat[ptr[j] : ptr[j + 1]] * v) for j, v in zip(q.indices, q.data)]
                if not parts:
                    return
                docs = np.concatenate([p[0] for p in parts])
                w = np.concatenate([p[1] for p in parts])
                if len(parts) > 1:
                    docs, inv = np.unique(docs, return_inverse=True)
                    w = np.bincount(inv, weights=w)
                return docs[np.argpartition(-w, n - 1)[:n]] if len(w) > n else docs

            lat = time_single(taat, self.lat_q, self.warmup)
            self.record({**base, "name": f"{rep}_k{k}_exact_inverted", "method": "numpy_inverted_exact",
                         "exact": True, "param": "", "build_s": 0.0, "index_bytes": inv_bytes,
                         "qps_batch": qps, **lat, "threads_batch": 1}, ids, None, None)

        if "numba_taat" in methods:
            self.run_numba_taat(k, Qs, Ds, ind, ptr, dat, ids, kth, inv_bytes, base, rep)

        if "kannolo_hnsw" in methods:
            qptr = Qs.indptr
            qone = [(Qs.indices[qptr[i] : qptr[i + 1]], Qs.data[qptr[i] : qptr[i + 1]]) for i in range(Qs.shape[0])]
            self.run_kannolo(base, f"{rep}_k{k}", Ds, Qs, lambda i: qone[i], kth,
                             true_scores=lambda b: self.sparse_scores(Qs, Ds, b))

        if not {"seismic_bruteforce", "seismic"} & set(methods):
            return None

        # Seismic dataset: components are integer ids, addressed as strings at query time
        t0 = time.perf_counter()
        ds = seismic.SeismicDataset(dim=Ds.shape[1])
        doc_ids = [str(i) for i in range(Ds.shape[0])]
        added = ds.add_documents_by_id(doc_ids, Ds.indices.astype(np.int64), Ds.data.astype(np.float32),
                                       Ds.indptr.astype(np.int64))
        ds_build = time.perf_counter() - t0
        sstr = seismic.get_seismic_string()
        qc = [Qs.indices[Qs.indptr[i] : Qs.indptr[i + 1]].astype(str).astype(sstr) for i in range(Qs.shape[0])]
        qv = [Qs.data[Qs.indptr[i] : Qs.indptr[i + 1]].astype(np.float32) for i in range(Qs.shape[0])]
        qid = np.array([str(i) for i in range(Qs.shape[0])], dtype=sstr)
        live = [i for i in range(Qs.shape[0]) if len(qc[i])]

        def to_ids(res) -> np.ndarray:
            out = np.full((Qs.shape[0], n), -1, dtype=np.int64)
            for r in res:
                if r:
                    qi = int(r[0][0])
                    out[qi, : len(r)] = [int(d) for _, _, d in r]
            return out

        if "seismic_bruteforce" in methods and scfg.get("bruteforce", True):
            t0 = time.perf_counter()
            res = ds.batch_search(qid[live], [qc[i] for i in live], [qv[i] for i in live], n,
                                  num_threads=self.threads)
            qps = len(live) / (time.perf_counter() - t0)
            bids = to_ids(res)
            lat = time_single(lambda i: ds.search(qid[i], qc[i], qv[i], n), self.lat_q, self.warmup)
            self.record({**base, "name": f"{rep}_k{k}_seismic_bruteforce", "method": "seismic_bruteforce",
                         "exact": True, "param": "", "build_s": ds_build, "index_bytes": inv_bytes,
                         "qps_batch": qps, **lat}, bids, self.sparse_scores(Qs, Ds, bids), kth)

        for npost in scfg["n_postings"] if "seismic" in methods else []:
            t0 = time.perf_counter()
            index = seismic.SeismicIndex.build_from_dataset(
                ds, n_postings=npost, centroid_fraction=scfg["centroid_fraction"],
                min_cluster_size=scfg["min_cluster_size"], summary_energy=scfg["summary_energy"],
                max_fraction=scfg["max_fraction"], doc_cut=scfg.get("doc_cut", 15),
                num_threads=self.threads)
            build = time.perf_counter() - t0 + ds_build
            with tempfile.TemporaryDirectory(dir=self.cfg.get("tmp_dir")) as td:
                index.save(str(Path(td) / "idx"))
                nbytes = sum(p.stat().st_size for p in Path(td).iterdir())
            for hf in scfg["heap_factor"]:
                t0 = time.perf_counter()
                res = index.batch_search(qid[live], [qc[i] for i in live], [qv[i] for i in live], n,
                                         query_cut=k, heap_factor=hf, num_threads=self.threads)
                qps = len(live) / (time.perf_counter() - t0)
                sids = to_ids(res)
                lat = time_single(lambda i: index.search(qid[i], qc[i], qv[i], n, query_cut=k, heap_factor=hf),
                                  self.lat_q, self.warmup)
                self.record({**base, "name": f"{rep}_k{k}_seismic_np{npost}_hf{hf}", "method": "seismic",
                             "exact": False, "param": f"n_postings={npost},heap_factor={hf}",
                             "build_s": build, "index_bytes": nbytes, "qps_batch": qps, **lat},
                            sids, self.sparse_scores(Qs, Ds, sids), kth)
            index = None
            gc.collect()
        return added

    def run_kannolo(self, base: dict, tag: str, D, Q, one_query, kth: np.ndarray, true_scores):
        """kANNolo HNSW (inner product), same M / efConstruction / efSearch grid as the FAISS HNSW.

        D, Q: dense float32 arrays or scipy CSR (sparse, u16 component ids since h < 65536). one_query(i) is the
        single-query input (1-D array, or (components, values)); latency is 1 thread, batch QPS all threads.
        The graph is stored "permuted" (reordered for locality; same results as "standard", per kANNolo).
        """
        import kannolo

        kc = {**self.cfg["hnsw"], **self.cfg.get("kannolo", {})}
        sparse = sp.issparse(D)
        t0 = time.perf_counter()
        index = kannolo.build(D, metric="ip",
                              representation=kannolo.Sparse() if sparse else kannolo.Dense(),
                              index=kannolo.HNSW(kc["M"], kc["ef_construction"], graph=kc.get("graph", "permuted")))
        build = time.perf_counter() - t0
        nbytes = int(index.nbytes)
        for ef in kc["ef_search"]:
            ef = max(ef, self.n)
            t0 = time.perf_counter()
            _, ids = index.search(Q, self.n, ef_search=ef, num_threads=self.threads)
            qps = Q.shape[0] / (time.perf_counter() - t0)
            ids = np.asarray(ids, dtype=np.int64)
            lat = time_single(lambda i: index.search(one_query(i), self.n, ef_search=ef, num_threads=1),
                              self.lat_q, self.warmup)
            self.record({**base, "name": f"{tag}_kannolo_hnsw_ef{ef}", "method": "kannolo_hnsw", "exact": False,
                         "param": f"M={kc['M']},efC={kc['ef_construction']},efS={ef},graph={kc.get('graph', 'permuted')}",
                         "build_s": build, "index_bytes": nbytes, "qps_batch": qps, **lat},
                        ids, true_scores(ids), kth)
        index = None
        gc.collect()

    def run_numba_taat(self, k, Qs, Ds, ind, ptr, dat, ids, kth, inv_bytes, base, rep="csrv2"):
        """Compiled exact term-at-a-time (sparse_kernels): same ranking as the scipy ground truth, id for id."""
        import numba as nb

        from csrv2_repro import sparse_kernels as sk

        n, n_docs = self.n, Ds.shape[0]
        ind64, ptr64 = ind.astype(np.int64), ptr.astype(np.int64)
        dat32 = dat.astype(np.float32)
        qptr, qind, qval = Qs.indptr.astype(np.int64), Qs.indices.astype(np.int64), Qs.data.astype(np.float32)
        qi = [qind[qptr[i] : qptr[i + 1]] for i in range(Qs.shape[0])]
        qv = [qval[qptr[i] : qptr[i + 1]] for i in range(Qs.shape[0])]
        st = sk.TaatState.new(n_docs, n)
        args = (ptr64, ind64, dat32, st.acc, st.stamp, st.epoch, st.touched, n, st.out_i, st.out_s)

        t0 = time.perf_counter()  # compile (or load the on-disk cache) outside every timing
        sk.taat_topn(qi[0], qv[0], *args)
        sk.noop(qi[0], qv[0], *args)
        threads = min(self.threads, nb.config.NUMBA_NUM_THREADS)
        nb.set_num_threads(threads)
        sk.taat_batch(qptr[:2], qind, qval, ptr64, ind64, dat32, n_docs, n, 1)
        compile_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        bids, _ = sk.taat_batch(qptr, qind, qval, ptr64, ind64, dat32, n_docs, n, threads)
        qps = Qs.shape[0] / (time.perf_counter() - t0)
        mismatch = int((bids != ids).any(axis=1).sum())
        if mismatch:
            logger.warning(rep + " numba_taat k=%d: %d/%d queries differ from the scipy ground truth", k, mismatch, len(ids))

        lat = time_single(lambda i: sk.taat_topn(qi[i], qv[i], *args), self.lat_q, self.warmup)
        ovh = time_single(lambda i: sk.noop(qi[i], qv[i], *args), self.lat_q, self.warmup)
        merged = np.array([sk.taat_topn(qi[i], qv[i], *args) for i in self.lat_q])
        self.record({**base, "name": f"{rep}_k{k}_exact_numba", "method": "numba_taat_exact", "exact": True,
                     "param": "", "build_s": 0.0, "index_bytes": inv_bytes, "qps_batch": qps, **lat,
                     "threads_batch": threads, "id_mismatch_queries": mismatch,
                     "call_overhead_ms": ovh["lat_mean_ms"], "docs_scored_mean": float(merged.mean()),
                     "compile_s": compile_s}, bids, self.sparse_scores(Qs, Ds, bids), kth)

    @staticmethod
    def sparse_scores(Qs: sp.csr_matrix, Ds: sp.csr_matrix, ids: np.ndarray) -> np.ndarray:
        safe = np.where(ids >= 0, ids, 0)
        qrep = Qs[np.repeat(np.arange(ids.shape[0]), ids.shape[1])]
        s = np.asarray(Ds[safe.ravel()].multiply(qrep).sum(axis=1)).reshape(ids.shape)
        return np.where(ids >= 0, s, -np.inf)


FIRST_COLS = ["name", "rep", "dim_or_k", "method", "exact", "param", "mrr@10", "ndcg@10", "recall@10",
              "score_recall", "lat_mean_ms", "lat_p50_ms", "lat_p99_ms", "qps_batch", "index_bytes", "build_s"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", choices=["dense", "mrl", "csrv2", "splade", "csrv2_linear"], nargs="*", help="subset of representations")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    reps = args.only or cfg.get("representations", ["dense", "mrl", "csrv2"])
    out_dir = RESULTS / cfg["exp_id"] / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch

    torch.set_num_threads(cfg.get("threads") or os.cpu_count())
    inp = load_inputs(cfg)
    bench = Bench(cfg, inp, out_dir)
    summary = {"exp_id": cfg["exp_id"], "run_name": cfg["run_name"], "provenance": provenance(cfg),
               "queries": int(len(inp["q_rows"])), "documents": int(len(inp["d_rows"])),
               "latency_queries": int(len(bench.lat_q)), "threads_batch": bench.threads, "code_stats": {}}
    import faiss
    import seismic  # noqa: F401  (fail early if missing)

    summary["provenance"]["packages"].update({"faiss-cpu": faiss.__version__})
    from importlib.metadata import version

    summary["provenance"]["packages"]["pyseismic-lsr"] = version("pyseismic-lsr")
    if "kannolo_hnsw" in cfg.get("sparse_methods", []) or cfg.get("kannolo_mrl_dims"):
        summary["provenance"]["packages"]["kannolo"] = version("kannolo")
    write_json(out_dir / "summary.json", summary)

    art = inp["art"]
    if "dense" in reps or "mrl" in reps:
        Qd = load_rows(art / "dense_query.npy", inp["q_rows"], False)
        Dd = load_rows(art / "dense_document.npy", inp["d_rows"], inp["full_docs"])
        if "dense" in reps:
            bench.run_dense("dense", Dd.shape[1], Qd, Dd, cfg.get("hnsw"))
        if "mrl" in reps:
            for d in cfg["mrl_dims"]:
                q = np.ascontiguousarray(Qd[:, :d])
                q /= np.linalg.norm(q, axis=1, keepdims=True)
                x = np.ascontiguousarray(Dd[:, :d])
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                bench.run_dense("mrl", d, q, x, cfg.get("hnsw") if d >= cfg.get("mrl_hnsw_min_dim", 9999) else None)
                del q, x
        del Qd, Dd
        gc.collect()

    if "csrv2" in reps:
        sae = load_sae(cfg["sae_path"])
        kmax = max(cfg["ks"])
        t0 = time.perf_counter()
        qi, qv = sae_codes(sae, art / "csrv2_query.npy", inp["q_rows"], kmax)
        di, dv = sae_codes(sae, art / "csrv2_document.npy", inp["d_rows"], kmax)
        summary["sae_encode_s"] = time.perf_counter() - t0
        for k in cfg["ks"]:
            Qs, Ds = to_csr(qi, qv, k, sae.hidden_dim), to_csr(di, dv, k, sae.hidden_dim)
            summary["code_stats"][str(k)] = {"documents": code_stats(Ds), "queries": code_stats(Qs)}
            write_json(out_dir / "summary.json", summary)
            added = bench.run_sparse(k, Qs, Ds, cfg["seismic"])
            summary["code_stats"][str(k)]["seismic_docs_added"] = added
            del Qs, Ds
            gc.collect()

    if "splade" in reps:
        scfg = cfg["splade"]
        t0 = time.perf_counter()
        Qf, Df, summary["splade"] = load_splade(scfg, inp)
        summary["splade"]["load_s"] = time.perf_counter() - t0
        for k in scfg["ks"]:
            Qs, Ds = prune_topk(Qf, k), prune_topk(Df, k)
            Ds.sort_indices()
            Qs.sort_indices()
            stats = {"documents": code_stats(Ds), "queries": code_stats(Qs)}
            summary["splade"].setdefault("code_stats", {})[str(k)] = stats
            write_json(out_dir / "summary.json", summary)
            n0 = len(bench.rows)
            added = bench.run_sparse(k, Qs, Ds, cfg["seismic"], rep="splade")
            stats["seismic_docs_added"] = added
            check_gpu_mrr(bench, n0, scfg, k)  # same pruned vectors as E7 spladev3 scoring
            del Qs, Ds
            gc.collect()
        del Qf, Df
        gc.collect()

    if "csrv2_linear" in reps:
        lcfg = cfg["csrv2_linear"]
        sae, summary["csrv2_linear"] = load_linear_head(lcfg)
        t0 = time.perf_counter()
        qi, qv = sae_codes(sae, art / "dense_query.npy", inp["q_rows"], max(lcfg["ks"]))
        di, dv = sae_codes(sae, art / "dense_document.npy", inp["d_rows"], max(lcfg["ks"]))
        summary["csrv2_linear"]["encode_s"] = time.perf_counter() - t0
        for k in lcfg["ks"]:
            Qs, Ds = to_csr(qi, qv, k, sae.hidden_dim), to_csr(di, dv, k, sae.hidden_dim)
            stats = {"documents": code_stats(Ds), "queries": code_stats(Qs)}
            summary["csrv2_linear"].setdefault("code_stats", {})[str(k)] = stats
            write_json(out_dir / "summary.json", summary)
            n0 = len(bench.rows)
            stats["seismic_docs_added"] = bench.run_sparse(k, Qs, Ds, cfg["seismic"], rep="csrv2_linear")
            check_gpu_mrr(bench, n0, lcfg, k)  # same codes as E7 msmarco_1m_linear_scoring
            del Qs, Ds
            gc.collect()
        del qi, qv, di, dv
        gc.collect()

    summary["points"] = bench.rows
    summary["status"] = "complete"
    write_json(out_dir / "summary.json", summary)
    logger.info("wrote %s", out_dir)


if __name__ == "__main__":
    main()
