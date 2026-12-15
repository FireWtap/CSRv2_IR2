"""Measure exact inverted index costs and verify top ten against a direct scan."""

import ctypes as ct
import subprocess
import time
from pathlib import Path

import numpy as np
from .e12_project import check, sha


def compile_search(directory):
    source = Path(__file__).with_name("e12_inverted.cpp")
    lib = directory / "inverted.so"
    flags = ["-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC"]
    subprocess.run(["g++", *flags, str(source), "-o", str(lib)], check=True)
    obj = ct.CDLL(str(lib.resolve()))
    ptr, num = ct.c_void_p, ct.c_int
    obj.build_index.argtypes = [ptr, ptr, num, num, num, num, ptr, num, num, ptr, ptr]
    obj.build_index.restype = ct.c_int64
    obj.search_index.argtypes = [
        ptr,
        ptr,
        ptr,
        ptr,
        num,
        num,
        ptr,
        num,
        num,
        num,
        ptr,
        num,
        ptr,
        ptr,
        ptr,
        ptr,
    ]
    obj.search_index.restype = None
    return obj, dict(
        source_sha256=sha(source),
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        flags=flags,
    )


def validate(pair, width, cap):
    ix, v = pair
    check(ix.shape == v.shape and ix.ndim == 2 and ix.shape[1] >= cap and len(ix) > 0, "shape")
    check(
        ix.flags.c_contiguous
        and ix.dtype == np.int32
        and v.flags.c_contiguous
        and v.dtype == np.float32,
        "storage",
    )
    check(ix.min() >= 0 and ix.max() < width and ix.size < 2**31, "bounds")
    for start in range(0, len(v), 8192):
        chunk = v[start : start + 8192]
        check(
            np.isfinite(chunk).all()
            and (chunk[:, -1] >= 0).all()
            and (chunk[:, 1:] <= chunk[:, :-1]).all(),
            "ranked values",
        )


class InvertedIndex:
    """Single-threaded, uncompressed index. Caller validates the immutable codes once."""

    def __init__(self, lib, docs, k, mask, replace, cosine):
        self.lib = lib
        self.n = len(docs[0])
        self.k = k
        self.mask = np.ascontiguousarray(mask, dtype=np.uint8)
        self.replace = replace
        self.cosine = cosine
        self.width = len(mask)
        self.cap = k + (int(self.mask.sum()) if replace else 0)
        check(
            1 <= k <= 64 and self.n >= 10 and self.mask.ndim == 1 and docs[0].shape[1] >= self.cap,
            "invalid budget",
        )
        start = time.perf_counter()
        self.offsets = np.zeros(self.width + 1, np.int64)
        args = (
            docs[0].ctypes.data,
            docs[1].ctypes.data,
            self.n,
            docs[0].shape[1],
            k,
            self.width,
            self.mask.ctypes.data,
            replace,
            cosine,
            self.offsets.ctypes.data,
        )
        self.zeros = lib.build_index(*args, None)
        self.postings = np.empty(int(self.offsets[-1]), dtype=[("row", "i4"), ("value", "f4")])
        check(lib.build_index(*args, self.postings.ctypes.data) == self.zeros, "postings mismatch")
        self.build_s = time.perf_counter() - start
        self.size = self.offsets.nbytes + self.postings.nbytes

    def search(self, queries, order):
        order = np.ascontiguousarray(order, dtype=np.int32)
        qi, qv = queries
        check(
            order.ndim == 1
            and order.min() >= 0
            and order.max() < len(qi)
            and qi.shape[1] >= self.cap,
            "invalid query",
        )
        ids = np.empty((len(order), 10), np.int32)
        values = np.empty_like(ids, dtype=np.float32)
        work = np.empty(len(order), np.int64)
        us = np.empty(len(order), np.float64)
        self.lib.search_index(
            self.offsets.ctypes.data,
            self.postings.ctypes.data,
            qi.ctypes.data,
            qv.ctypes.data,
            qi.shape[1],
            self.k,
            self.mask.ctypes.data,
            self.replace,
            self.cosine,
            self.n,
            order.ctypes.data,
            len(order),
            ids.ctypes.data,
            values.ctypes.data,
            work.ctypes.data,
            us.ctypes.data,
        )
        return ids, values, work, us


def masked(pair, k, mask, replace, cosine):
    """Independent NumPy reference implementation for fixed-size chunks."""
    ix, v = pair
    if replace:
        use = ~mask[ix]
        r, c = np.nonzero(use & (np.cumsum(use, axis=1, dtype=np.int32) <= k))
        ix = ix[r, c].reshape(len(ix), k)
        v = v[r, c].reshape(len(v), k)
    else:
        ix = ix[:, :k]
        v = np.where(mask[ix], 0, v[:, :k])
    if cosine:
        norm = np.sqrt((v.astype(np.float64) ** 2).sum(axis=1, keepdims=True))
        v = v / np.maximum(norm, 1e-12).astype(np.float32)
    return ix, v


def scan(docs, queries, k, mask, replace, cosine):
    # Score each row directly with a query lookup table, without building postings.
    qi, qv = masked(queries, k, mask, replace, cosine)
    lookup = np.zeros((len(qi), len(mask)), np.float32)
    lookup[np.arange(len(qi))[:, None], qi] = qv
    scores = np.empty((len(qi), len(docs[0])), np.float32)
    for start in range(0, len(docs[0]), 4096):
        sl = slice(start, start + 4096)
        di, dv = masked((docs[0][sl], docs[1][sl]), k, mask, replace, cosine)
        for j, q in enumerate(lookup):
            scores[j, sl] = (q[di] * dv).sum(axis=1, dtype=np.float64)
    return scores


def check_scores(scores, ids, values):
    # Different floating-point reductions can reorder ties. Require exact scores
    # within tolerance and no omitted document strictly above the cutoff.
    observed = np.take_along_axis(scores, ids, axis=1)
    expected = np.partition(scores, -10, axis=1)[:, -10:]
    expected = np.sort(expected, axis=1)[:, ::-1]
    check((np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), "repeated result")
    np.testing.assert_allclose(observed, values, atol=2e-6, rtol=5e-6)
    np.testing.assert_allclose(expected, values, atol=2e-6, rtol=5e-6)
    return float(np.max(np.abs(observed - values)))


def metrics(ids, rels):
    check(len(ids) == len(rels), "query count")
    discount = 1 / np.log2(2 + np.arange(10))
    ideal = np.cumsum(discount)
    mrr = []
    ndcg = []
    for found, valid in zip(ids.tolist(), rels):
        hits = [rank for rank, row in enumerate(found) if row in valid]
        mrr.append(1 / (1 + hits[0]) if hits else 0.0)
        ndcg.append(discount[hits].sum() / ideal[min(10, len(valid)) - 1])
    return np.array([mrr, ndcg]).T * 100


def measure(lib, docs, queries, rels, k, mask, replace, cosine, cfg, order):
    index = InvertedIndex(lib, docs, k, mask, replace, cosine)
    ids, v, visits, _ = index.search(queries, np.arange(len(rels)))
    score = metrics(ids, rels)
    index.search(queries, order[: cfg["warmup"]])
    selected = order[: cfg["latency_queries"]]
    timings = []
    for rnd in range(cfg["repeats"]):
        perm = np.random.default_rng(cfg["seed"] + rnd).permutation(len(selected))
        rows = selected[perm]
        ii, sv, _, us = index.search(queries, rows)
        check(np.array_equal(ii, ids[rows]) and np.array_equal(sv, v[rows]), "unstable ranking")
        timings.append(us[np.argsort(perm)])
    us = np.stack(timings)
    latency = np.median(us, axis=0)
    # Verify a full million-document scan for two deterministic probes in each condition.
    probes = selected[:2]
    ref = scan(docs, tuple(x[probes] for x in queries), k, mask, replace, cosine)
    error = check_scores(ref, ids[probes], v[probes])
    row = dict(
        index_bytes=index.size,
        posting_count=len(index.postings),
        build_seconds=index.build_s,
        zero_docs=index.zeros,
        zero_top_score=int((v[:, 0] == 0).sum()),
        fewer_than_10_positive=int((v[:, 9] == 0).sum()),
        mean_postings=float(visits.mean()),
        mean_us=float(latency.mean()),
        median_us=float(np.median(latency)),
        p95_us=float(np.percentile(latency, 95)),
        repeat_medians_us=np.median(us, axis=1).tolist(),
        mrr10=float(score[:, 0].mean()),
        ndcg10=float(score[:, 1].mean()),
        max_scan_error=error,
    )
    raw = dict(ids=ids, values=v, visits=visits, scores=score, latency_us=us, selected=selected)
    return row, raw
