"""E11 on DAS-6. Read only the representation from the matching E7 evaluation."""

import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import tomllib

# Restrict every native thread pool before it is initialized.
cores = {}
for cpu in sorted(os.sched_getaffinity(0)):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    cores.setdefault(path.read_text().strip(), cpu)
if len(cores) != 24 or "EPYC 7402P" not in Path("/proc/cpuinfo").read_text():
    raise RuntimeError(f"Expected 24 physical EPYC 7402P cores, got {cores}")
os.sched_setaffinity(0, cores.values())

import faiss  # noqa: E402
import numpy as np  # noqa: E402
from csrv2_repro import e11_cpu_ann as e  # noqa: E402
from csrv2_repro.performance.codes import load_codes  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
rep = sys.argv[1]
dense = rep == "linear_mrl"
assert rep in {"linear_mrl", "csrv2_linear", "linear_splade"}
source = tomllib.loads(Path(f"configs/{rep}_quality.toml").read_text())
quality = json.loads((Path("results/E7") / source["run_name"] / "summary.json").read_text())
assert quality["status"] == "complete" and quality["protocol"]["linear"] == source["linear"]
ks = source["ks"] + ([128] if dense else [])
name = f"rq2_das6_cpu_{rep}"
cfg = dict(
    run_name=name,
    representation=rep,
    linear=source["linear"],
    ks=ks,
    data=dict(artifact_dir=source["artifact_dir"], inputs_dir=str(Path(source["manifest"]).parent)),
    threads=24,
    seed=42,
    top_n=10,
    latency_queries=1000,
    latency_queries_flat=1000,
    warmup_queries=50,
    dense_methods=["faiss_flat", "faiss_hnsw", "faiss_ivf"],
    sparse_methods=["numba_taat", "seismic", "kannolo_hnsw"],
    hnsw=dict(M=32, ef_construction=200, ef_search=[16, 32, 64, 128, 256, 512]),
    kannolo=dict(graph="permuted"),
    ivf=dict(nlist=4096, train_per_list=64, nprobe=[1, 2, 4, 8, 16, 32, 64, 128, 256], min_dim=2),
    seismic=dict(
        n_postings=[1000, 3500, 10000],
        centroid_fraction=0.1,
        min_cluster_size=2,
        summary_energy=0.4,
        max_fraction=1.5,
        doc_cut=15,
        heap_factor=[0.5, 0.7, 0.8, 0.9, 1.0],
    ),
    tmp_dir=os.environ["TMPDIR"],
    cpu_ids=list(cores.values()),
    source_commit=source["source_commit"],
    throughput="Native query parallelism, 24 cores, one warm pass, median of three passes of 6980",
)
# Force FAISS Flat to use the query-parallel direct inner-product path instead of batched BLAS.
faiss.cvar.distance_compute_blas_threshold = 2_000_000_000
inp = e.load_inputs(cfg)
assert np.array_equal(inp["q_rows"], np.arange(6980)) and len(inp["pids"]) == 1000000
for key in ("manifest", "qrels"):
    with open(source[key], "rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == source[key + "_sha256"]
with open(source["manifest"]) as stream:
    for line, pid in zip(stream, inp["qids"] + inp["pids"], strict=True):
        assert json.loads(line)["id"] == pid
judgments = json.loads(Path(source["qrels"]).read_text())
for qid, relevant in zip(inp["qids"], inp["rels"], strict=True):
    assert {inp["pids"][j] for j in relevant} == {p for p, g in judgments[qid].items() if g > 0}
out = Path("results/E11") / name
out.mkdir(parents=True, exist_ok=False)
bench = e.Bench(cfg, inp, out)
# Same randomized order across heads, methods and budgets.
bench.lat_q = np.random.default_rng(42).permutation(6980)[:1000]
state = dict(
    status="running",
    provenance=e.provenance(cfg),
    query_rows=bench.lat_q.tolist(),
    points=bench.rows,
    inputs={},
    cpu="AMD EPYC 7402P",
)
try:
    for k in ks:
        print("Starting", rep, k, flush=True)
        q, d, receipt = load_codes(source, k)
        assert quality["quality"][f"{rep}_k{k}"]["head"] == receipt["head"]
        state["inputs"][str(k)] = receipt["files"]
        e.write_json(out / "summary.json", state)
        before = len(bench.rows)
        if dense:
            bench.run_dense(rep, k, q, d, cfg["hnsw"])
        else:
            bench.run_sparse(k, q, d, cfg["seismic"], rep=rep)
        del q, d
        assert len(bench.rows) - before == (16 if dense else 22)
        e.write_json(out / "summary.json", state)
    state["status"] = "complete"
except Exception as exc:
    state.update(status="failed", error=repr(exc))
    raise
finally:
    e.write_json(out / "summary.json", state)
