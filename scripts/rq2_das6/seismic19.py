"""E11 Seismic expansion on the two MS MARCO adapters."""
import gc
import hashlib
from importlib.metadata import version
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import tomllib

HEADS = {
    "csrv2_linear": (23, "681b2de390d49c0716c4b75d2573e90bc4449fb751dcb4d0479f85a1e67b90a8"),
    "linear_splade": (354, "0b49b1cfb51b20e57cd9fd7b16a6fc41e3d4bbd1866a0b24d8741eaf4db2b2e0"),
}
KS = (2, 4, 8, 16, 32, 64)
POSTS = (50, 100, 200, 375, 750, 1000)
HEAPS = (.7, .9, .95, 1.)
FIXED = dict(min_cluster_size=2, max_fraction=1.5, doc_cut=15)
FIELDS = ("dim_or_k", "n_postings", "centroid_fraction", "summary_energy", "query_cut", "heap_factor")
BASE = Path("results/E11")


def config(row):
    return tuple(row[f] for f in FIELDS)


def cuts(k):
    return sorted({(k * n + 3) // 4 for n in range(2, 5)})


def first():
    return [(k, p, .1, .4, c, h) for k in KS for p in POSTS
            for c in cuts(k) for h in HEAPS]


def fastest(rows, floor):
    # Rank by latency above the fidelity target. If unreachable, maximize fidelity.
    return min(rows, key=lambda r: (-min(floor, r["score_recall"]), r["lat_p50_ms"],
                                    -r["score_recall"], config(r)))


def refine(rows):
    grid = []
    for k in (16, 32, 64):
        pool = [r for r in rows if r["dim_or_k"] == k]
        p = fastest(pool, 95)["n_postings"]
        # Change one construction parameter at a time around the default (0.1, 0.4).
        variants = ((.05, .4), (.2, .4), (.1, .2), (.1, .6))
        grid.extend((k, p, a, b, c, h) for a, b in variants
                    for c in (3 * k // 4, k) for h in (.9, 1.))
    return grid


def confirm(rows):
    # Retain low budgets. At 95% also remeasure every point on the observed
    # per-model MRR/latency frontier. No qrels enter index tuning in refine().
    selected = set()
    for floor in (95, 97, 98, 99, 99.5):
        pool = [r for r in rows if r["score_recall"] >= floor]
        for k in KS:
            group = [r for r in pool if r["dim_or_k"] == k]
            if group:
                selected.add(config(fastest(group, floor)))
        eligible = [r for r in pool if r["mrr@10"] >= 52]
        if eligible:
            selected.add(config(fastest(eligible, floor)))
        if floor == 95:
            best = -1
            for r in sorted(pool, key=lambda r: (r["lat_p50_ms"], -r["mrr@10"], config(r))):
                if r["mrr@10"] > best:
                    selected.add(config(r))
                    best = r["mrr@10"]
    return sorted(selected)


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def folder(rep, stage):
    return BASE / f"rq2_seismic19c_{rep}_{stage}"


def plan(rep, stage):
    if stage == "initial":
        return first()
    rows = []
    for tag in ("initial", "refine"):
        if tag == stage:
            break
        prev = read(folder(rep, tag) / "summary.json")
        assert prev["status"] == "complete" and prev["script_sha256"] == digest(__file__)
        expected = refine(rows) if tag == "refine" else first()
        assert sorted(map(config, prev["points"])) == sorted(expected)
        rows.extend(prev["points"])
    return refine(rows) if stage == "refine" else confirm(rows)


def pin():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        cores.setdefault(path.read_text().strip(), cpu)
    if len(cores) != 24 or "EPYC 7402P" not in Path("/proc/cpuinfo").read_text():
        raise RuntimeError(f"Expected 24 physical EPYC 7402P cores, got {cores}")
    os.sched_setaffinity(0, cores.values())


if __name__ == "__main__":
    pin()

import numpy as np  # noqa: E402
import seismic  # noqa: E402
from csrv2_repro import e11_cpu_ann as e  # noqa: E402
from csrv2_repro.performance.codes import load_codes  # noqa: E402


class Recorder(e.Bench):
    def flush(self):
        # e.Bench.record persists both raw arrays before calling flush.
        with (self.out_dir / "points.jsonl").open("a") as stream:
            print(json.dumps(self.rows[-1], allow_nan=False), file=stream)


def sweep(rep, bench, q, d, kth, grid):
    start = time.perf_counter()
    ds = seismic.SeismicDataset(dim=d.shape[1])
    ds.add_documents_by_id([str(i) for i in range(d.shape[0])], d.indices.astype(np.int64),
                           d.data.astype(np.float32), d.indptr.astype(np.int64))
    dataset_time = time.perf_counter() - start
    dtype = seismic.get_seismic_string()
    qid = np.arange(q.shape[0]).astype(str).astype(dtype)
    qc = [q.indices[i:j].astype(str).astype(dtype) for i, j in zip(q.indptr, q.indptr[1:])]
    qv = [q.data[i:j].astype(np.float32) for i, j in zip(q.indptr, q.indptr[1:])]
    live = [i for i in range(len(qc)) if len(qc[i])]
    assert len(live) == 6980
    for (k, p, a, b), settings in itertools.groupby(sorted(grid), key=lambda x: x[:4]):
        print("Building", rep, k, p, a, b, "finished", len(bench.rows), flush=True)
        start = time.perf_counter()
        index = seismic.SeismicIndex.build_from_dataset(
            ds, n_postings=p, centroid_fraction=a, summary_energy=b, **FIXED,
            num_threads=bench.threads)
        build = time.perf_counter() - start + dataset_time
        with tempfile.TemporaryDirectory() as td:
            index.save(str(Path(td) / "idx"))
            size = sum(f.stat().st_size for f in Path(td).iterdir())
        for point in settings:
            cut, hf = point[-2:]
            res, qps, rates = e.repeat_batch(
                lambda index=index: index.batch_search(qid[live], [qc[i] for i in live], [qv[i] for i in live],
                                           10, query_cut=cut, heap_factor=hf, num_threads=bench.threads),
                len(live))
            ids = np.full((len(live), 10), -1, dtype=np.int64)
            for hits in res:
                if hits:
                    i = int(hits[0][0])
                    ids[i, :len(hits)] = [int(doc) for _, _, doc in hits]
            assert ids.max() < d.shape[0] and ids.min() >= -1
            lat = e.time_single(lambda i, index=index: index.search(qid[i], qc[i], qv[i], 10,
                                                       query_cut=cut, heap_factor=hf),
                                bench.lat_q, bench.warmup)
            name = f"{rep}_k{k}_seismic_np{p}_cf{a}_se{b}_qc{cut}_hf{hf}"
            row = dict(zip(FIELDS, point), name=name, rep=rep, method="seismic", exact=False,
                       threads_batch=bench.threads, build_s=build, index_bytes=size,
                       qps_batch=qps, qps_repeats=rates, **lat)
            bench.record(row, ids, bench.sparse_scores(q, d, ids), kth)
        del index
        gc.collect()


def run(rep, stage, commit, upstream):
    assert rep in HEADS and stage in ("initial", "refine", "confirm") and __debug__
    assert version("pyseismic-lsr") == "0.5.4"
    source = tomllib.loads(Path(f"configs/{rep}_quality.toml").read_text())
    head = source["linear"]
    assert (head["epoch"], head["sha256"]) == HEADS[rep]
    assert source["representation"] == rep and tuple(source["ks"]) == KS
    quality = read(Path("results/E7") / source["run_name"] / "summary.json")
    prev = BASE / f"rq2_das6_cpu_{rep}"
    old = read(prev / "summary.json")
    cfg = old["provenance"]["config"].copy()
    assert old["status"] == quality["status"] == "complete"
    assert head == cfg["linear"] == quality["protocol"]["linear"]
    assert (cfg["threads"], cfg["top_n"], cfg["warmup_queries"]) == (24, 10, 50)
    grid = sorted(plan(rep, stage))
    assert len(grid) == len(set(grid))
    if stage != "confirm":
        assert len(grid) == (48 if stage == "refine" else 408)
    out = folder(rep, stage)
    cfg.update(run_name=out.name, stage=stage, cpu_ids=sorted(os.sched_getaffinity(0)),
               sparse_methods=["seismic"], dense_methods=[], tmp_dir=os.environ["TMPDIR"],
               ks=sorted({x[0] for x in grid}), source_commit=commit,
               seismic=dict(**FIXED, fields=FIELDS, grid=grid, version=version("pyseismic-lsr")))
    inp = e.load_inputs(cfg)
    assert np.array_equal(inp["q_rows"], np.arange(6980)) and len(inp["pids"]) == 1000000
    for key in ("manifest", "qrels"):
        assert digest(source[key]) == source[key + "_sha256"]
    with open(source["manifest"]) as stream:
        for line, pid in zip(stream, inp["qids"] + inp["pids"], strict=True):
            assert json.loads(line)["id"] == pid
    judgments = read(Path(source["qrels"]))
    for qid, relevant in zip(inp["qids"], inp["rels"], strict=True):
        assert {inp["pids"][j] for j in relevant} == {p for p, g in judgments[qid].items() if g > 0}
    out.mkdir(parents=True, exist_ok=False)
    bench = Recorder(cfg, inp, out)
    bench.lat_q = np.random.default_rng(42).permutation(6980)[:1000]
    assert bench.lat_q.tolist() == old["query_rows"]
    provenance = e.provenance(cfg)
    provenance.update(git_commit=commit, upstream_commit=upstream, git_dirty=None,
                      runtime=Path("receipts/runtime.sha256").read_text().splitlines())
    state = dict(status="running", provenance=provenance, cpu="AMD EPYC 7402P",
                 script_sha256=digest(__file__), inputs={}, exact_hashes={},
                 query_rows=old["query_rows"], points=bench.rows)
    summary = out / "summary.json"

    def save():
        temp = out / "summary.tmp"
        temp.write_text(json.dumps(state, allow_nan=False))
        temp.replace(summary)

    save()
    try:
        for k in cfg["ks"]:
            q, d, receipt = load_codes(source, k)
            assert receipt["head"] == quality["quality"][f"{rep}_k{k}"]["head"]
            assert receipt["files"] == old["inputs"][str(k)]
            state["inputs"][str(k)] = receipt["files"]
            control, = [r for r in old["points"] if r["dim_or_k"] == k and r["exact"]]
            assert control["id_mismatch_queries"] == 0
            path = prev / "rankings" / (control["name"] + ".npy")
            state["exact_hashes"][str(k)] = digest(path)
            ids = np.load(path)
            assert ids.shape == (6980, 10) and 0 <= ids.min() <= ids.max() < d.shape[0]
            assert abs(e.qrel_metrics(ids, inp["rels"])["mrr@10"] - control["mrr@10"]) < 1e-8
            scores = bench.sparse_scores(q, d, ids)
            assert np.isfinite(scores).all() and np.diff(scores, axis=1).max() < 1e-4
            sweep(rep, bench, q, d, scores[:, -1], [x for x in grid if x[0] == k])
            del q, d
            save()
        assert sorted(map(config, bench.rows)) == grid
        state["status"] = "complete"
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
        save()
    print("Complete", rep, stage, len(bench.rows), flush=True)


if __name__ == "__main__":
    rep, commit, upstream = sys.argv[1:]
    for stage in ("initial", "refine", "confirm"):
        run(rep, stage, commit, upstream)
        gc.collect()
