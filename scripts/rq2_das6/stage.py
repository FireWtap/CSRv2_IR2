"""Create the isolated DAS-6 run directory from the pinned search profiles."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tomllib
from copy import deepcopy
from pathlib import Path

from csrv2_repro.paths import das6_root

base = das6_root()
root = base / "rq2_id18"
src = Path.cwd()
out = Path(os.environ.get("DAS6_STAGE", "outputs/rq2_das6"))
if out.exists() and any(out.iterdir()):
    raise FileExistsError(f"Existing submission in {out}. Choose a fresh checkout.")
out.mkdir(exist_ok=True, parents=True)
shutil.copytree(
    src / "src", out / "src", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
)
pkg = out / "src/csrv2_repro/performance"
conf = out / "configs"
conf.mkdir(exist_ok=True)


def patch(f, *pairs):
    p = pkg / f
    s = p.read_text()
    for key, repl in pairs:
        assert s.count(key) == 1, (f, key, s.count(key))
        s = s.replace(key, repl)
    p.write_text(s)


patch(
    "rq2.py",
    (
        '"A100" not in gpu.name or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30',
        '"RTX A6000" not in gpu.name or not 45 * 2**30 <= gpu.total_memory < 50 * 2**30',
    ),
    ("Expected A100 40GB", "Expected RTX A6000 48GB"),
    (
        "        for k in KS:",
        '        for k in KS + ([128] if cfg["representation"] == "linear_mrl" else []):',
    ),
    (
        "            del queries, blocks",
        """            export_codes(cfg, k, queries, blocks[0], meta)
            del queries, blocks""",
    ),
    (
        "@torch.inference_mode()\ndef prepare",
        """def export_codes(cfg,k,q,d,meta):
    # Reuse the exact same FP32 values and support on both processors.
    from scipy import sparse
    directory=Path(cfg["codes_dir"])/str(k)
    directory.mkdir(parents=True,exist_ok=False)
    files={}
    for role,x in (("query",q),("document",d)):
        if cfg["representation"] in ("linear_mrl","native_mrl"):
            f=directory/(role+".npy")
            np.save(f,x.cpu().numpy(),allow_pickle=False)
        else:
            a=x.to_sparse_csr().cpu() if x.layout==torch.strided else x.cpu()
            arr=sparse.csr_matrix((a.values().numpy(),a.col_indices().numpy(),a.crow_indices().numpy()),shape=tuple(x.shape))
            assert arr.has_canonical_format
            f=directory/(role+".npz")
            sparse.save_npz(f,arr,compressed=False)
        files[f.name]=data.digest(f)
    save(directory/"identity.json",dict(files=files,head=meta,manifest=cfg["manifest_sha256"],k=k))


@torch.inference_mode()
def prepare""",
    ),
)
patch(
    "benchmark.py",
    ('cfg.get("require_a100_40gb")', 'cfg.get("require_a6000")'),
    (
        '"A100" not in gpu.name or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30',
        '"RTX A6000" not in gpu.name or not 45 * 2**30 <= gpu.total_memory < 50 * 2**30',
    ),
    ("Expected one visible A100 40 GB", "Expected one visible RTX A6000"),
    ("Expected one A100 40 GB", "Expected one RTX A6000"),
)
patch(
    "flash_retrieve/__main__.py",
    ('"A100" not in properties.name', '"RTX A6000" not in properties.name'),
    (
        "38 * 2**30 <= properties.total_memory < 42 * 2**30",
        "45 * 2**30 <= properties.total_memory < 50 * 2**30",
    ),
    ("Expected one A100 40GB", "Expected one RTX A6000"),
    ('cfg["query_batch_size"] != 512', 'cfg["query_batch_size"] not in (1,512)'),
    (
        'index, documents.shape[1], cfg["query_batch_size"], cfg["top_n"]',
        'index, documents.shape[1], 512, cfg["top_n"]',
    ),
    (
        'if cfg["search_rounds"] * cfg["query_batch_size"] < len(qids):',
        'if cfg["query_batch_size"] != 1 and cfg["search_rounds"] * cfg["query_batch_size"] < len(qids):',
    ),
    (
        '        result["profile_samples"] = []',
        """        # Collect missing batch-one rankings outside the 2,000 timed calls.
        if cfg["query_batch_size"] == 1:
            for j in range(len(rankings),len(packed)):
                rankings[j] = measure(search, packed[j:j+1], native_stream, False)[1][0]
        result["profile_samples"] = []""",
    ),
)


def make(cfg, task):
    cfg = deepcopy(cfg)
    cfg["run_name"] = "rq2_das6_" + task
    cfg["hardware"] = "RTX A6000"
    cfg["source_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if "rankings_dir" in cfg:
        cfg["rankings_dir"] = str(root / "results/E7" / cfg["run_name"] / "rankings")
    if "index_root" in cfg:
        cfg["index_root"] = str(root / "indexes" / task)
    lines = [f"{k} = {json.dumps(v)}" for k, v in cfg.items() if not isinstance(v, dict)]
    for key, val in cfg.items():
        if isinstance(val, dict):
            lines.append(f"[{key}]")
            lines.extend(f"{k} = {json.dumps(v)}" for k, v in val.items())
    text = "\n".join(lines) + "\n"
    assert tomllib.loads(text) == cfg
    (conf / (task + ".toml")).write_text(text)


for p in [
    *src.glob("configs/performance/das6/*.toml"),
    Path("configs/performance/extensions/spladev3_flashretrieve_sweep.toml"),
]:
    c = tomllib.loads(p.read_text())
    for key in ("manifest", "artifact_dir", "qrels"):
        if key in c:
            c[key] = str(base / "csrv2_e11" / c[key].split("/artifacts/")[1])
    if p.stem == "qwen_gemm_b512":
        make(c, p.stem)
        continue
    if "reference_protocol" in c:
        c["reference_protocol"] = str(
            base / "csrv2_e11" / Path(c["reference_protocol"]).parent.name / "summary.json"
        )
    if "linear" in c:
        head = c["linear"]
        hd = base / "msmarco_train_linear/runs" / Path(head["head_dir"]).name
        head.update(head_dir=str(hd), metadata=str(hd / "metadata.json"))
    c["codes_dir"] = str(root / "codes" / c["representation"])
    if c.pop("require_a100_40gb", False):
        c["require_a6000"] = True
    if c["scope"] == "quality":
        make(c, p.stem)
        continue
    if c["representation"] == "spladev3":
        c["ks"] = [64]
        make(c, "spladev3_flash_b512")
        make(dict(c, ks=[2]), "spladev3_flash_k2_b512")
        continue
    for b in (1, 512):
        c["query_batch_size"] = b
        make(c, p.stem + f"_b{b}")
        if p.stem.endswith("_spgemm"):
            make(
                dict(c, methods=["native_spmm"], selection_methods=["contiguous_topk"]),
                p.stem.replace("spgemm", "spmm") + f"_b{b}",
            )
assert len(list(conf.glob("*.toml"))) == 25
shutil.copyfile(Path(__file__).with_name("codes.py"), pkg / "codes.py")
patch(
    "rq2.py",
    (
        '    vectors, paths = cached if cached else data.load_vectors(cfg, rows, ("dense",))',
        """    if cached is None:
        from .codes import prepared
        return prepared(cfg, k, device, meta)
    vectors, paths = cached""",
    ),
)
# Keep the original E11 search implementations. Measure three warmed, query-parallel
# passes, with a separate timing path for single queries. Only touch the staged copy.

cpu = pkg.parent / "e11_cpu_ann.py"
s = cpu.read_text()
pattern = r"(?m)^( +)t0 = time.perf_counter\(\)\n\1([^\n]+) = ((?:flat.search|index.search|sk.taat_batch|index.batch_search)\([^)]*\))\n\1qps = ([^\n]+) / \(time.perf_counter\(\) - t0\)"


def throughput(match):
    indent, lhs, call, count = match.groups()
    return f"{indent}({lhs}), qps, rates = repeat_batch(lambda: {call}, {count})"


s, count = re.subn(pattern, throughput, s)
assert count == 6, count
s = s.replace(
    "def latency_stats(",
    """def repeat_batch(call, count):
    if count != 6980:
        raise ValueError(f"Expected 6980 queries, got {count}")
    result = call()
    rates = []
    for _ in range(3):
        del result
        start = time.perf_counter()
        result = call()
        rates.append(count / (time.perf_counter() - start))
    return result, float(np.median(rates)), rates


def latency_stats(""",
)
s = s.replace('"qps_batch": qps, **lat', '"qps_batch": qps, "qps_repeats": rates, **lat')
s = s.replace(
    '"qps_repeats": rates, **lat, "threads_batch": 1', '**lat, "threads_batch": 1'
).replace(
    '"index_bytes": inv_bytes,\n                         "qps_batch": qps, "qps_repeats": rates, **lat}, bids',
    '"index_bytes": inv_bytes,\n                         "qps_batch": qps, **lat}, bids',
)
s = s.replace(
    "        Dc = Ds.tocsc()", "        build_start = time.perf_counter()\n        Dc = Ds.tocsc()"
)
s = s.replace(
    "        inv_bytes = int(ind.nbytes + ptr.nbytes + dat.nbytes)",
    "        self.csc_build = time.perf_counter() - build_start\n        inv_bytes = int(ind.nbytes + ptr.nbytes + dat.nbytes)",
)
s = s.replace(
    "        ind64, ptr64 = ind.astype(np.int64), ptr.astype(np.int64)",
    "        index_start = time.perf_counter()\n        ind64, ptr64 = ind.astype(np.int64), ptr.astype(np.int64)",
)
s = s.replace(
    "        dat32 = dat.astype(np.float32)",
    "        dat32 = dat.astype(np.float32)\n        build_s = self.csc_build + time.perf_counter() - index_start\n        inv_bytes = int(ind64.nbytes + ptr64.nbytes + dat32.nbytes)",
)
s = s.replace(
    '"build_s": 0.0, "index_bytes": inv_bytes, "qps_batch"',
    '"build_s": build_s, "index_bytes": inv_bytes, "qps_batch"',
)
s = s.replace("int(D.nbytes)", "int(faiss.serialize_index(flat).nbytes)")
s = s.replace(
    "    return latency_stats(ms)",
    "    return dict(**latency_stats(ms),lat_p95_ms=float(np.percentile(ms,95)),lat_samples_ms=ms)",
)
s = s.replace(
    "        row.update(qrel_metrics",
    '        np.save(self.out_dir / (row["name"] + "_ms.npy"), row.pop("lat_samples_ms"))\n        row.update(qrel_metrics',
)
cpu.write_text(s)

# A scratch snapshot has no .git directory. Record the base commit and actual
# executable hash without claiming the checkout is clean.
patch(
    "flash_retrieve/__main__.py",
    (
        "    checkout = subprocess.check_output(",
        """    if not (root / ".git").exists():
        result.update(git_dirty=None, source_commit=cfg["source_commit"],
                      flash_runner_sha256=data.digest(Path(__file__)),
                      base_manifest_sha256=data.digest(root / "receipts/runtime.sha256"))
        return result
    checkout = subprocess.check_output(""",
    ),
)

# Make the staged runtime self-contained apart from data, environment and pinned dependencies.
tools = out / "tools"
tools.mkdir(exist_ok=True)
for path in [
    *Path("jobs/das6").glob("*"),
    Path("scripts/rq2_das6/cpu.py"),
    Path("scripts/rq2_das6/qwen_flat.py"),
    Path("scripts/rq2_das6/seismic19.py"),
]:
    shutil.copyfile(path, tools / path.name)
for path in ("uv.lock", "pyproject.toml", "README.md"):
    shutil.copyfile(path, out / path)
for path in ("logs", "indexes", "codes", "results", "cache", "receipts"):
    (out / path).mkdir(exist_ok=True)
with (out / "receipts/runtime.sha256").open("w") as stream:
    for folder in ("tools", "src", "configs"):
        for path in sorted((out / folder).rglob("*")):
            if path.is_file():
                print(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    path.relative_to(out),
                    sep="  ",
                    file=stream,
                )
print(f"Staged {len(list(conf.glob('*.toml')))} profiles in {out} for {root}")
