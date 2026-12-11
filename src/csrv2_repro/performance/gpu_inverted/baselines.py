"""Complete only the missing native SpMM/MRL pilot, reusing the frozen document subset."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from .. import checks, data, measurement, scoring
from ..benchmark import query_batch
from . import load_index


def native_documents(index, device: torch.device) -> torch.Tensor:
    """Recover original document rows from saved postings, without reprojecting or rebuilding."""
    columns = sparse.csc_matrix(
        (index.weights.numpy(), index.ids.numpy(), index.offsets.numpy()), shape=index.shape
    ).tocsr()
    return torch.sparse_csr_tensor(
        torch.from_numpy(columns.indptr.astype(np.int32)),
        torch.from_numpy(columns.indices.astype(np.int32)),
        torch.from_numpy(columns.data),
        size=columns.shape,
        device=device,
    )


@torch.inference_mode()
def run(cfg: dict) -> dict:
    """Time twelve missing scoring cases only; never call the inverted kernel or rebuild its index."""
    device = torch.device("cuda")
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Baselines require an allocated A100")
    torch.set_float32_matmul_precision("highest")
    original_root = data.RESULTS / "E10" / cfg["run_name"]
    original = json.loads((original_root / "summary.json").read_text())
    if original["status"] != "passed" or original["provenance"]["config"] != cfg:
        raise ValueError("Missing or different successful inverted pilot")
    root = data.RESULTS / "E10" / f"{cfg['run_name']}_baselines"
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    artifact = data.path_value(cfg["index_dir"])
    if data.digest(artifact / "corpus_rows.npy") != original["corpus_rows_sha256"]:
        raise ValueError("Pilot document selection changed")
    indices = np.load(artifact / "corpus_rows.npy", allow_pickle=False)
    result = dict(
        status="initializing",
        provenance=data.provenance(cfg),
        cases=[],
        original_pilot_sha256=data.digest(original_root / "summary.json"),
        corpus_rows_sha256=original["corpus_rows_sha256"],
        documents=len(indices),
        source_sha256=data.digest(Path(__file__)),
        timing_scope="Scoring only, GPU operands prepared, one outer CUDA event pair, no phase markers",
        comparison_limit="Previous inverted times have phase markers and a different allocation; exploratory comparison only",
    )
    start = time.perf_counter()
    try:
        rows = data.load_rows(cfg)
        vectors, result["input_files"] = data.load_vectors(cfg, rows, ("dense", "csrv2"))
        sae = (
            SparseAutoEncoder.load(
                cfg["csrv2"]["model"],
                subfolder="3_SparseAutoEncoder",
                revision=cfg["csrv2"]["revision"],
            )
            .to(device)
            .eval()
        )
        for k in cfg["ks"]:
            identity = dict(
                manifest=cfg["manifest_sha256"],
                model=cfg["csrv2"],
                k=k,
                corpus_rows_sha256=original["corpus_rows_sha256"],
                normalization="L2",
            )
            stored = load_index(artifact / f"k{k}", identity)
            for method in ("native_spmm", "mrl"):
                print(f"Baseline only: {method}, k={k}", flush=True)
                if method == "native_spmm":
                    block = native_documents(stored, device)
                    queries = data.prepare_vectors(vectors["csrv2", "query"], device, k, sae)
                else:
                    block = data.prepare_vectors(vectors["dense", "document"][indices, :k], device)
                    queries = data.prepare_vectors(vectors["dense", "query"], device, k)
                first = query_batch(queries, 0, cfg["query_batch_size"])
                output = scoring.score(block, scoring.prepare_query(first, method), method)
                check = checks.check_scores(
                    output if method == "native_spmm" else output.T, block, first
                )
                del output, first
                events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                samples = []
                for i in range(cfg["search_warmup"] + cfg["search_rounds"]):
                    batch = query_batch(
                        queries, i * cfg["query_batch_size"], cfg["query_batch_size"]
                    )
                    operand = scoring.prepare_query(batch, method)
                    measurement.sync(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    begin = time.perf_counter()
                    events[0].record()
                    output = scoring.score(block, operand, method)
                    events[1].record()
                    measurement.sync(device)
                    wall_ms = 1000 * (time.perf_counter() - begin)
                    if i >= cfg["search_warmup"]:
                        samples.append(
                            dict(
                                round=i - cfg["search_warmup"],
                                query_start=i * cfg["query_batch_size"] % len(queries),
                                backend_ms=events[0].elapsed_time(events[1]),
                                wall_ms=wall_ms,
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                            )
                        )
                    del output, operand, batch
                case = dict(
                    method=method,
                    k=k,
                    status="passed",
                    documents=len(indices),
                    query_batch_size=cfg["query_batch_size"],
                    score_check=check,
                    samples=samples,
                    statistics_ms=measurement.summarize(samples),
                )
                result["cases"].append(case)
                measurement.save(root / f"{method}_k{k}.json", case)
                measurement.save(root / "summary.json", result)
                del block, queries
                torch.cuda.empty_cache()
        result.update(status="passed", invocation_wall_seconds=time.perf_counter() - start)
        return result
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        measurement.save(root / "summary.json", result)
