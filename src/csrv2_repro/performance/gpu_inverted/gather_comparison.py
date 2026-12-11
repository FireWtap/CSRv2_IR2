"""Bounded paired test of atomics versus document-owned accumulation and native SpMM."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from .. import checks, data, measurement, selection
from ..benchmark import query_batch, verify_search
from . import balanced, gather, load_index, prepare_queries
from .baselines import native_documents


def fixtures(device: torch.device, scorer=gather.score, batch_size: int = 37) -> list[dict]:
    """Check changed/signed/zero queries, partial tiles, empty and variable document rows."""
    results = []
    generator = torch.Generator().manual_seed(31)
    for k in (2, 4, 8, 16, 32, 64, 137):
        docs = torch.zeros((259, 141))
        queries = torch.zeros((batch_size, 141))
        for matrix in (docs, queries):
            ids = torch.rand(matrix.shape, generator=generator).argsort(1)[:, :k]
            matrix.scatter_(1, ids, torch.rand(ids.shape, generator=generator))
        docs[0] = 0
        docs[1] = docs[2]
        docs[3] = -docs[3]
        queries[0] = 0
        packed = gather.prepare_documents(docs.to_sparse_csr(), device)
        docs = docs.to(device)
        for name, q in (
            ("initial", queries),
            ("changed", queries.roll(1, 1)),
            ("signed", -queries),
            ("zeros", queries * 0),
        ):
            q = q.to(device)
            expected = q @ docs.T
            actual = scorer(packed, q.T.contiguous()).T
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            best, ids = actual.topk(10, dim=1)
            torch.testing.assert_close(best, expected.topk(10, dim=1).values, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(expected.gather(1, ids), best, atol=2e-5, rtol=2e-5)
            results.append(dict(k=k, variant=name, passed=True))
    empty = gather.prepare_documents(torch.zeros((17, 11)).to_sparse_csr(), device)
    actual = scorer(empty, torch.ones((11, batch_size), device=device))
    torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0, rtol=0)
    return results + [dict(variant="empty_documents", passed=True)]


def measure(queries: torch.Tensor, methods: dict, cfg: dict) -> list[dict]:
    """Measure paired, rotated methods with and without charging query formatting."""
    device = queries.device
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in events:
        event.record()
    measurement.sync(device)
    samples = []
    for scope in ("prepared_scoring", "including_query_formatting"):
        for i in range(cfg["search_warmup"] + cfg["search_rounds"]):
            position = i * cfg["query_batch_size"]
            batch = query_batch(queries, position, cfg["query_batch_size"])
            names = list(methods)
            shift = i % len(names)
            names = names[shift:] + names[:shift]
            if i % 2:
                names.reverse()
            for order, name in enumerate(names):
                prepare, scorer = methods[name]
                operand = prepare(batch) if scope == "prepared_scoring" else None
                measurement.sync(device)
                baseline_bytes = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                before = time.perf_counter()
                events[0].record()
                if scope == "including_query_formatting":
                    operand = prepare(batch)
                output = scorer(operand)
                events[1].record()
                measurement.sync(device)
                wall_ms = 1000 * (time.perf_counter() - before)
                if i >= cfg["search_warmup"]:
                    samples.append(
                        dict(
                            scope=scope,
                            method=name,
                            round=i - cfg["search_warmup"],
                            query_start=position % len(queries),
                            order=order,
                            gpu_ms=events[0].elapsed_time(events[1]),
                            wall_ms=wall_ms,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                            incremental_peak_bytes=torch.cuda.max_memory_allocated(device)
                            - baseline_bytes,
                        )
                    )
                del output, operand
    return samples


@torch.inference_mode()
def run(cfg: dict) -> dict:
    """Reuse frozen indexes, gate all timings on correctness, and preserve partial results."""
    device = torch.device("cuda")
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Gather diagnostic requires an allocated A100")
    torch.set_float32_matmul_precision("highest")
    original_root = data.RESULTS / "E10" / cfg["run_name"]
    original = json.loads((original_root / "summary.json").read_text())
    if original["status"] != "passed" or original["provenance"]["config"] != cfg:
        raise ValueError("Missing or different successful original pilot")
    root = data.RESULTS / "E10" / f"{cfg['run_name']}_gather"
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    artifact = data.path_value(cfg["index_dir"])
    if data.digest(artifact / "corpus_rows.npy") != original["corpus_rows_sha256"]:
        raise ValueError("Frozen document subset changed")
    result = dict(
        status="initializing",
        provenance=data.provenance(cfg),
        cases=[],
        documents=original["documents"],
        query_batch_size=cfg["query_batch_size"],
        original_pilot_sha256=data.digest(original_root / "summary.json"),
        corpus_rows_sha256=original["corpus_rows_sha256"],
        source_sha256={p.name: data.digest(p) for p in Path(__file__).parent.glob("*.py")},
        scope="Two separate scopes: prepared scoring and scoring including all query formatting; no top10 or phase markers",
        tile=dict(documents=4, queries=128, warps=4),
    )
    before = time.perf_counter()
    try:
        result["fixtures"] = fixtures(device)
        rows = data.load_rows(cfg)
        vectors, result["input_files"] = data.load_vectors(cfg, rows, ("csrv2",))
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
            print(f"Gather comparison k={k}: correctness", flush=True)
            identity = dict(
                manifest=cfg["manifest_sha256"],
                model=cfg["csrv2"],
                k=k,
                corpus_rows_sha256=original["corpus_rows_sha256"],
                normalization="L2",
            )
            cpu_index = load_index(artifact / f"k{k}", identity)
            index = load_index(artifact / f"k{k}", identity, device)
            cpu_documents = native_documents(cpu_index, torch.device("cpu"))
            reference = cpu_documents.to(device)
            pack_start = time.perf_counter()
            documents = gather.prepare_documents(cpu_documents, device)
            measurement.sync(device)
            pack_seconds = time.perf_counter() - pack_start
            queries = data.prepare_vectors(vectors["csrv2", "query"], device, k, sae)
            methods = {
                "partitioned_postings": (
                    prepare_queries,
                    lambda q, index=index: balanced.score(index, q),
                ),
                "document_gather": (
                    lambda q: q.T.contiguous(),
                    lambda q, documents=documents: gather.score(documents, q),
                ),
                "native_spmm": (
                    lambda q: q.T.contiguous(),
                    lambda q, reference=reference: torch.sparse.mm(reference, q),
                ),
            }
            first = query_batch(queries, 0, cfg["query_batch_size"])
            expected = torch.sparse.mm(reference, first.T.contiguous())
            case = dict(
                k=k,
                status="checking",
                document_pack_seconds=pack_seconds,
                padded_slots=documents.ids.shape[1],
                checks={},
                samples=[],
            )
            for name, (prepare, scorer) in methods.items():
                output = scorer(prepare(first))
                # Posting scores are [B,N]; gather/native scores are [N,B].
                canonical = output.T if name == "partitioned_postings" else output
                torch.testing.assert_close(canonical, expected, atol=2e-5, rtol=2e-5)
                case["checks"][name] = dict(
                    sampled=checks.check_scores(canonical, reference, first),
                    full_batch_max_error=float((canonical - expected).abs().max().item()),
                    top10=verify_search(
                        [reference], first, selection.select(canonical.T, 10, "dense_topk"), 10
                    ),
                )
                del output, canonical
            del expected, first, prepare, scorer
            case["samples"] = measure(queries, methods, cfg)
            case["statistics_ms"] = {
                scope: {
                    name: measurement.summarize(
                        [s for s in case["samples"] if s["scope"] == scope and s["method"] == name]
                    )
                    for name in methods
                }
                for scope in ("prepared_scoring", "including_query_formatting")
            }
            case["status"] = "passed"
            result["cases"].append(case)
            measurement.save(root / f"k{k}.json", case)
            measurement.save(root / "summary.json", result)
            print(f"Gather comparison k={k}: passed {case['statistics_ms']}", flush=True)
            del methods, index, documents, reference, queries
            torch.cuda.empty_cache()
        result.update(status="passed", invocation_wall_seconds=time.perf_counter() - before)
        return result
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        measurement.save(root / "summary.json", result)
