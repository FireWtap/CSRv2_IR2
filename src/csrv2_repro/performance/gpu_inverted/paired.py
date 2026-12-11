"""One bounded, paired comparison; all online work remains in the scoring timer."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from .. import checks, data, measurement, selection
from ..benchmark import query_batch, verify_search
from . import balanced, load_index, prepare_queries, score
from .baselines import native_documents
from .pilot import fixtures


@torch.inference_mode()
def run(cfg: dict) -> dict:
    """Alternate kernels on identical batches, retaining raw timings and correctness checks."""
    device = torch.device("cuda")
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Paired pilot requires an allocated A100")
    torch.set_float32_matmul_precision("highest")
    original_root = data.RESULTS / "E10" / cfg["run_name"]
    original = json.loads((original_root / "summary.json").read_text())
    if original["status"] != "passed" or original["provenance"]["config"] != cfg:
        raise ValueError("Missing or different successful original pilot")
    root = data.RESULTS / "E10" / f"{cfg['run_name']}_partitioned"
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    artifact = data.path_value(cfg["index_dir"])
    if data.digest(artifact / "corpus_rows.npy") != original["corpus_rows_sha256"]:
        raise ValueError("Frozen document subset changed")
    source = Path(__file__).parent
    result = dict(
        status="initializing",
        provenance=data.provenance(cfg),
        cases=[],
        documents=original["documents"],
        query_batch_size=cfg["query_batch_size"],
        original_pilot_sha256=data.digest(original_root / "summary.json"),
        corpus_rows_sha256=original["corpus_rows_sha256"],
        partitions=balanced.PARTITIONS,
        posting_tile=balanced.BLOCK,
        source_sha256={p.name: data.digest(p) for p in source.glob("*.py")},
        scope="Scoring only: output allocation/zeroing and all online scheduling/accumulation; no phase markers",
    )
    start = time.perf_counter()
    scorers = {"current": score, "partitioned": balanced.score}
    try:
        result["fixtures"] = fixtures(device, balanced.score)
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
            print(f"Paired comparison k={k}: correctness", flush=True)
            identity = dict(
                manifest=cfg["manifest_sha256"],
                model=cfg["csrv2"],
                k=k,
                corpus_rows_sha256=original["corpus_rows_sha256"],
                normalization="L2",
            )
            index = load_index(artifact / f"k{k}", identity, device)
            reference = native_documents(load_index(artifact / f"k{k}", identity), device)
            queries = data.prepare_vectors(vectors["csrv2", "query"], device, k, sae)
            first = query_batch(queries, 0, cfg["query_batch_size"])
            packed = prepare_queries(first)
            previous, candidate = score(index, packed), balanced.score(index, packed)
            torch.testing.assert_close(candidate, previous, atol=2e-5, rtol=2e-5)
            case = dict(
                k=k,
                score_check=checks.check_scores(candidate.T, reference, first),
                full_batch_max_difference=float((candidate - previous).abs().max().item()),
                samples=[],
                ranking_checks={},
            )
            for name, output in (("current", previous), ("partitioned", candidate)):
                case["ranking_checks"][name] = verify_search(
                    [reference], first, selection.select(output, 10, "dense_topk"), 10
                )
            del output, previous, candidate, packed, first, reference
            for i in range(cfg["search_warmup"]):
                packed = prepare_queries(
                    query_batch(queries, i * cfg["query_batch_size"], cfg["query_batch_size"])
                )
                for scorer in scorers.values():
                    output = scorer(index, packed)
                    del output
            measurement.sync(device)
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for event in events:
                event.record()
            measurement.sync(device)
            for i in range(cfg["search_rounds"]):
                position = (i + cfg["search_warmup"]) * cfg["query_batch_size"]
                packed = prepare_queries(query_batch(queries, position, cfg["query_batch_size"]))
                order = ("current", "partitioned") if i % 2 == 0 else ("partitioned", "current")
                for name in order:
                    measurement.sync(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    begin = time.perf_counter()
                    events[0].record()
                    output = scorers[name](index, packed)
                    events[1].record()
                    measurement.sync(device)
                    case["samples"].append(
                        dict(
                            round=i,
                            query_start=position % len(queries),
                            method=name,
                            first_in_pair=name == order[0],
                            gpu_ms=events[0].elapsed_time(events[1]),
                            wall_ms=1000 * (time.perf_counter() - begin),
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                        )
                    )
                    del output
            case["statistics_ms"] = {
                name: measurement.summarize([s for s in case["samples"] if s["method"] == name])
                for name in scorers
            }
            case["mean_speedup"] = (
                case["statistics_ms"]["current"]["gpu_ms"]["mean"]
                / case["statistics_ms"]["partitioned"]["gpu_ms"]["mean"]
            )
            case["status"] = "passed"
            result["cases"].append(case)
            measurement.save(root / f"k{k}.json", case)
            measurement.save(root / "summary.json", result)
            print(
                f"Paired comparison k={k}: passed, speedup {case['mean_speedup']:.3f}x", flush=True
            )
            del index, queries, packed
            torch.cuda.empty_cache()
        result.update(status="passed", invocation_wall_seconds=time.perf_counter() - start)
        return result
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        measurement.save(root / "summary.json", result)
