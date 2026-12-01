"""E11.2 (ledger D-011) two-stage feasibility check: can a tiny prefix index find the candidates that k=64 CSRv2 codes rank top?

No timing here, only how much work each setting needs and what quality it can reach. Stage 1 scores
passages with a partial dot product: the query's top `q_dims` dimensions against an index of each passage's
top `d_dims` dimensions (prefixes of the normalized k=64 codes, which nest by construction). Stage 2 rescores
the top C stage-1 candidates with the full k=64 codes. Reported per (d_dims, q_dims, C):
  touched        passages sharing at least one indexed dimension with the query (stage-1 work)
  candidates     passages rescored (min(C, touched))
  cand_rel_cov   share of relevant passages inside the candidate set (upper bound for stage 2)
  agreement      share of the final top 10 that k=64 exact search also ranks in its top 10
  mrr@10 ...     final quality against the MS MARCO qrels

    uv run python -m csrv2_repro.e11_2_cascade_check --config configs/E11.2_cascade_check.toml
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import time

import numpy as np
import scipy.sparse as sp

from csrv2_repro.common import RESULTS, load_config, provenance, write_json
from csrv2_repro.e11_cpu_ann import load_inputs, load_sae, qrel_metrics, sae_codes, to_csr, topn_from_scores

logger = logging.getLogger(__name__)


def prefix_csr(idx: np.ndarray, val: np.ndarray, p: int, norm: np.ndarray, dim: int) -> sp.csr_matrix:
    """First p entries of each sorted top-kmax code, scaled by the full k-code norm (= prefix of the k-code)."""
    v = val[:, :p] / norm[:, None]
    n = idx.shape[0]
    m = sp.csr_matrix((v.ravel().astype(np.float32), idx[:, :p].ravel().astype(np.int64),
                       np.arange(0, n * p + 1, p)), shape=(n, dim))
    m.eliminate_zeros()
    m.sort_indices()
    return m


def rerank_top(cand: np.ndarray, full_row: np.ndarray, n: int) -> np.ndarray:
    s = full_row[cand]
    order = np.lexsort((cand, -s))[:n]
    out = np.full(n, -1, dtype=np.int64)
    out[: len(order)] = cand[order]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    out_dir = RESULTS / cfg["exp_id"] / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch

    torch.set_num_threads(cfg.get("threads") or os.cpu_count())
    inp = load_inputs(cfg)
    n, K = cfg.get("top_n", 10), cfg.get("full_k", 64)
    sae = load_sae(cfg["sae_path"])
    H = sae.hidden_dim
    qi, qv = sae_codes(sae, inp["art"] / "csrv2_query.npy", inp["q_rows"], K)
    di, dv = sae_codes(sae, inp["art"] / "csrv2_document.npy", inp["d_rows"], K)
    qn = np.sqrt((qv[:, :K] ** 2).sum(1))
    qn[qn == 0] = 1
    dn = np.sqrt((dv[:, :K] ** 2).sum(1))
    dn[dn == 0] = 1
    Q, D = to_csr(qi, qv, K, H), to_csr(di, dv, K, H)
    DT = D.T.tocsr()

    d_dims, q_dims, Cs = cfg["d_dims"], cfg["q_dims"], cfg["candidates"]
    Dp = {d: prefix_csr(di, dv, d, dn, H).T.tocsr() for d in d_dims}
    Qp = {q: prefix_csr(qi, qv, q, qn, H) for q in q_dims}
    rels = inp["rels"]
    nq = Q.shape[0]

    exact = np.empty((nq, n), dtype=np.int64)
    res = {(d, q, c): np.empty((nq, n), dtype=np.int64) for d in d_dims for q in q_dims for c in Cs}
    touched = {(d, q): np.empty(nq) for d in d_dims for q in q_dims}
    cand_cov = {(d, q, c): np.empty(nq) for d in d_dims for q in q_dims for c in Cs}

    t0 = time.perf_counter()
    for s in range(0, nq, 512):
        e = min(s + 512, nq)
        F = (Q[s:e] @ DT).toarray()                      # full k=64 scores, the ground truth
        exact[s:e] = topn_from_scores(F, n)
        for d in d_dims:
            for q in q_dims:
                S1 = (Qp[q][s:e] @ Dp[d]).tocsr()         # stage-1 partial scores, sparse
                for r in range(e - s):
                    a, b = S1.indptr[r], S1.indptr[r + 1]
                    docs, sc = S1.indices[a:b], S1.data[a:b]
                    touched[(d, q)][s + r] = len(docs)
                    rel = rels[s + r]
                    for c in Cs:
                        cand = docs if (c == 0 or len(docs) <= c) else docs[np.argpartition(-sc, c - 1)[:c]]
                        cand_cov[(d, q, c)][s + r] = np.isin(rel, cand).mean() if len(rel) else 0.0
                        res[(d, q, c)][s + r] = rerank_top(cand, F[r], n) if len(cand) else -1
        logger.info("queries %d/%d (%.0f s)", e, nq, time.perf_counter() - t0)

    ex_set = [set(r) for r in exact]
    rows = []
    base = qrel_metrics(exact, rels, n)
    plen = np.bincount(D.indices, minlength=H)          # k=64 exact search reads every posting of the query's dims
    reads = np.add.reduceat(plen[Q.indices], Q.indptr[:-1]) if Q.nnz else np.zeros(nq)
    rows.append({"d_dims": K, "q_dims": K, "candidates": "all", "touched_mean": float(reads.mean()),
                 "touched_p99": float(np.percentile(reads, 99)), "candidates_mean": float(reads.mean()),
                 "cand_rel_cov": 100.0, "agreement": 100.0, **base})
    for (d, q, c), ids in res.items():
        agree = 100 * np.mean([len(ex_set[i] & set(ids[i])) / n for i in range(nq)])
        t = touched[(d, q)]
        rows.append({"d_dims": d, "q_dims": q, "candidates": c or "all", "touched_mean": float(t.mean()),
                     "touched_p99": float(np.percentile(t, 99)),
                     "candidates_mean": float(np.minimum(t, c).mean() if c else t.mean()),
                     "cand_rel_cov": 100 * float(cand_cov[(d, q, c)].mean()), "agreement": float(agree),
                     **qrel_metrics(ids, rels, n)})
        logger.info("%s", {k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items()})

    keys = list(rows[1])
    with open(out_dir / "cascade.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    write_json(out_dir / "summary.json", {"exp_id": cfg["exp_id"], "run_name": cfg["run_name"],
                                          "provenance": provenance(cfg), "queries": nq,
                                          "documents": int(D.shape[0]), "rows": rows, "status": "complete"})
    logger.info("wrote %s", out_dir)


if __name__ == "__main__":
    main()
