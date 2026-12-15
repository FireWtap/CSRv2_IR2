"""Compiled exact sparse retrieval (E11, ledger D-010): term-at-a-time over CSC posting lists, in Numba.

Same scores and the same tie-break as the scipy ground truth in e11_cpu_ann (higher score first, then lower
document index; zero-score documents fill a short list in index order), so results can be compared id for id.
Per query nothing is allocated and nothing is cleared: `stamp[d] == epoch` marks the documents this query
touched, and the epoch counter lives in a 1-element array so the kernel advances it itself.

    state = TaatState.new(n_docs)
    ids, scores = state.out_i, state.out_s
    taat_topn(q_idx, q_val, indptr, indices, data, state.acc, state.stamp, state.epoch, state.touched, 10, ids, scores)
"""

from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np


@nb.njit(cache=True, inline="always")
def _insert(top_s, top_i, s, d, n):
    """Keep top_s/top_i sorted by (score desc, id asc); drop (s, d) if it ranks below the last slot."""
    last = n - 1
    if s < top_s[last] or (s == top_s[last] and d > top_i[last]):
        return
    j = last
    while j > 0 and (top_s[j - 1] < s or (top_s[j - 1] == s and top_i[j - 1] > d)):
        top_s[j] = top_s[j - 1]
        top_i[j] = top_i[j - 1]
        j -= 1
    top_s[j] = s
    top_i[j] = d


@nb.njit(cache=True)
def taat_topn(q_idx, q_val, indptr, indices, data, acc, stamp, epoch, touched, n, out_i, out_s):
    """Exact top-n for one sparse query. Returns the number of documents scored (posting entries merged)."""
    epoch[0] += 1
    ep = epoch[0]
    m = 0
    for t in range(q_idx.shape[0]):
        j = q_idx[t]
        v = q_val[t]
        for p in range(indptr[j], indptr[j + 1]):
            d = indices[p]
            if stamp[d] != ep:
                stamp[d] = ep
                acc[d] = 0.0
                touched[m] = d
                m += 1
            acc[d] += v * data[p]
    for r in range(n):
        out_s[r] = -np.inf
        out_i[r] = np.iinfo(np.int64).max
    for u in range(m):
        d = touched[u]
        _insert(out_s, out_i, acc[d], d, n)
    if m < n:  # fewer than n documents share a dimension with the query: pad with score-0 docs by index
        filled = m
        d = 0
        while filled < n and d < stamp.shape[0]:
            if stamp[d] != ep:
                out_i[filled] = d
                out_s[filled] = 0.0
                filled += 1
            d += 1
    return m


@nb.njit(cache=True)
def noop(q_idx, q_val, indptr, indices, data, acc, stamp, epoch, touched, n, out_i, out_s):
    """Same signature as taat_topn, no work: the fixed cost of one call from Python."""
    return 0


@nb.njit(cache=True, parallel=True)
def taat_batch(qptr, qind, qval, indptr, indices, data, n_docs, n, n_threads):
    """All queries (CSR qptr/qind/qval), split across n_threads workers with private scratch arrays."""
    nq = qptr.shape[0] - 1
    out_i = np.empty((nq, n), dtype=np.int64)
    out_s = np.empty((nq, n), dtype=np.float32)
    for w in nb.prange(n_threads):
        acc = np.zeros(n_docs, dtype=np.float32)
        stamp = np.zeros(n_docs, dtype=np.int32)
        touched = np.empty(n_docs, dtype=np.int32)
        epoch = np.zeros(1, dtype=np.int32)
        for qi in range(w, nq, n_threads):
            a, b = qptr[qi], qptr[qi + 1]
            taat_topn(qind[a:b], qval[a:b], indptr, indices, data, acc, stamp, epoch, touched, n,
                      out_i[qi], out_s[qi])
    return out_i, out_s


@dataclass
class TaatState:
    """Scratch arrays for single-query calls (one thread)."""

    acc: np.ndarray
    stamp: np.ndarray
    epoch: np.ndarray
    touched: np.ndarray
    out_i: np.ndarray
    out_s: np.ndarray

    @classmethod
    def new(cls, n_docs: int, n: int = 10) -> "TaatState":
        return cls(np.zeros(n_docs, np.float32), np.zeros(n_docs, np.int32), np.zeros(1, np.int32),
                   np.empty(n_docs, np.int32), np.empty(n, np.int64), np.empty(n, np.float32))
