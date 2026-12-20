"""E11 on DAS-6. Read only the representation from the matching E7 evaluation."""

import hashlib
import json
import logging
import os
import tomllib
from pathlib import Path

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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
rep = "qwen_flat"
source = tomllib.loads(Path("configs/linear_mrl_quality.toml").read_text())
ks = [2560]
name = f"rq2_das6_cpu_{rep}"
cfg = dict(
    run_name=name,
    representation=rep,
    dense=source["dense"],
    ks=ks,
    data=dict(artifact_dir=source["artifact_dir"], inputs_dir=str(Path(source["manifest"]).parent)),
    threads=24,
    seed=42,
    top_n=10,
    latency_queries=1000,
    latency_queries_flat=1000,
    warmup_queries=50,
    dense_methods=["faiss_flat"],
    tmp_dir=os.environ["TMPDIR"],
    cpu_ids=list(cores.values()),
    source_commit=source["source_commit"],
    throughput="latency only, full-ranking metrics from E11 dense2560_flat",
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
state.update(
    queries=6980,
    documents=1000000,
    manifest_sha256=source["manifest_sha256"],
    qrels_sha256=source["qrels_sha256"],
    slurm_job_id=os.environ["SLURM_JOB_ID"],
)
state["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
e.write_json(out / "summary.json", state)
try:
    for role in ["query", "document"]:
        file = inp["art"] / f"dense_{role}.npy"
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == inp["meta"]["arrays"][f"dense/{role}"]["sha256"]
        state["inputs"][role] = digest
    Q = e.load_rows(inp["art"] / "dense_query.npy", inp["q_rows"], False)
    D = e.load_rows(inp["art"] / "dense_document.npy", inp["d_rows"], inp["full_docs"])
    assert D.shape == (1000000, 2560) and Q.shape == (6980, 2560)
    assert Q.dtype == D.dtype == np.float32
    flat = faiss.IndexFlatIP(2560)
    flat.add(D)
    faiss.omp_set_num_threads(1)
    print("Beginning Flat search", flush=True)
    stats = e.time_single(lambda i: flat.search(Q[i : i + 1], 10), bench.lat_q, 50)
    assert len(stats["lat_samples_ms"]) == 1000
    bench.rows.append(
        dict(name="dense2560_flat", method="faiss_flat", dim_or_k=2560, exact=True, **stats)
    )
    state["status"] = "complete"
except Exception as exc:
    state.update(status="failed", error=repr(exc))
    raise
finally:
    e.write_json(out / "summary.json", state)
