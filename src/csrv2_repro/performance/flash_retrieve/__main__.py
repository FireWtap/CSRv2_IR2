"""Complete-search pilot/sweep on one full corpus; no scoring-only dispatch."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from .. import data
from ..measurement import save
from . import (
    Search,
    batches,
    build_index,
    checked_csr,
    query_rows,
    seal_index,
    source_info,
    stored_vectors,
    verify,
    verify_returned,
)


def provenance(cfg: dict) -> dict:
    """Record the real checkout state and exact frozen-source identity, even under outputs/."""
    result = data.provenance(cfg)
    root = data.RESULTS.parent
    checkout = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=root, text=True
    ).strip()
    result["git_dirty"] = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--", "."], cwd=checkout, text=True
        ).strip()
    )
    guard = root / "SHA256SUMS"
    result["execution_source_manifest_sha256"] = data.digest(guard) if guard.exists() else None
    return result


def cpu_csr(tensor: torch.Tensor) -> sparse.csr_matrix:
    """Copy compressed [rows,H] vectors to CPU without densifying the corpus."""
    tensor = tensor.to_sparse_csr().cpu()
    return checked_csr(
        sparse.csr_matrix(
            (
                tensor.values().numpy(),
                tensor.col_indices().numpy(),
                tensor.crow_indices().numpy(),
            ),
            shape=tuple(tensor.shape),
        )
    )


@torch.inference_mode()
def prepare(cfg: dict, rows: list[dict], k: int) -> tuple:
    """Reuse audited embeddings/SAE/normalization, then release all preparation GPU state."""
    if cfg.get("representation") == "spladev3":
        from .. import splade

        # SPLADE weights are raw dot-product features: no SAE, L2 norm or dense query copy.
        vectors, paths, _ = splade.load_vectors(cfg, rows, k)
        return checked_csr(vectors["query"]), checked_csr(vectors["document"]), paths
    if cfg.get("rq2_in_domain"):
        from .. import rq2

        queries, blocks, paths, _ = rq2.prepare(cfg, rows, k, torch.device("cuda"))
    elif cfg.get("representation") == "linear_splade":
        from .. import splade_linear

        queries, blocks, paths, _ = splade_linear.representation(cfg, rows, k, torch.device("cuda"))
    else:
        is_linear = cfg.get("representation") == "csrv2_linear"
        name = "dense" if is_linear else "csrv2"
        vectors, paths = data.load_vectors(cfg, rows, (name,))
        if is_linear:
            from .. import linear

            sae, _ = linear.load_head(cfg, torch.device("cuda"))
            linear.verify_canaries(cfg, sae, torch.device("cuda"))
            linear.check_inputs(vectors)
        else:
            sae = (
                SparseAutoEncoder.load(
                    cfg["csrv2"]["model"],
                    subfolder="3_SparseAutoEncoder",
                    revision=cfg["csrv2"]["revision"],
                )
                .to("cuda")
                .eval()
            )
        queries, blocks = data.representation(
            vectors,
            name,
            k,
            sae,
            cfg["documents"],
            torch.device("cuda"),
            sae_prepare_block_size=cfg["prepare_batch_size"],
        )
        del sae, vectors
    if len(blocks) != 1 or blocks[0].shape[0] != cfg["documents"]:
        raise ValueError("Expected exactly one complete corpus block")
    queries, documents = cpu_csr(queries), cpu_csr(blocks[0])
    del blocks
    gc.collect()
    torch.cuda.empty_cache()
    return queries, documents, paths


def fixtures(path: Path) -> dict:
    """Exercise GPU retrieval, zero fillers, ties, unseen terms and reordered/partial tiles."""
    n, h = 65555, 137
    rng = np.random.default_rng(42)
    columns = np.stack((rng.integers(0, 60, n), rng.integers(60, 120, n)), axis=1)
    documents = sparse.csr_matrix(
        (
            rng.uniform(0.1, 2, n * 2).astype(np.float32),
            columns.ravel(),
            np.arange(n + 1) * 2,
        ),
        shape=(n, h),
    )
    # One unique match, repeated exact ties, an empty document, then a short final tile.
    documents = documents.tolil()
    documents[0, :] = 0
    documents[1, 120] = 1.0
    documents[2:22, 121] = 1.0
    documents = documents.tocsr()
    q = np.zeros((6, h), dtype=np.float32)
    q[1, 120], q[2, 121], q[3, 136] = 1, 1, 1  # unique, tied, absent term
    q[4] = rng.uniform(0.1, 1, h)
    q[5, [3, 61]] = [0.37, 0.88]
    sweep_queries = np.zeros((6, h), dtype=np.float32)
    for row, k in enumerate((2, 4, 8, 16, 32, 64)):
        features = rng.choice(h, k, replace=False)
        sweep_queries[row, features] = rng.uniform(0.1, 1, k)
    q = np.concatenate((q, sweep_queries))
    queries = sparse.csr_matrix(q)
    index = build_index(documents, path)
    search = Search(index, h, 512, 10, "bm")
    rows = query_rows(queries)
    public = search(rows)
    result = verify(stored_vectors(documents), queries, public, 10)
    from flash_retr import gpu

    stream = torch.cuda.ExternalStream(gpu.stream_handle(search.engine.stream), device=0)
    for marked in (False, True):
        sample, staged = measure(search, rows, stream, marked)
        verify(stored_vectors(documents), queries, staged, 10)
        compare_paths(public, staged)
        # Exercise the actual JSON serializer before the expensive representation preparation.
        json.dumps(sample)
    # A changed query on the same document-only index must yield fresh scores.
    changed = queries[::-1].tocsr()
    verify(stored_vectors(documents), changed, search(query_rows(changed)), 10)
    verify(
        stored_vectors(documents),
        changed,
        measure(search, query_rows(changed), stream, True)[1],
        10,
    )
    seal_index(path)
    return {
        **result,
        "changed_queries": True,
        "maximum_query_terms": 137,
        "zero_query": True,
        "partial_final_tile": True,
        "original_ids_checked": True,
        "public_staged_parity": True,
        "sweep_widths": [2, 4, 8, 16, 32, 64],
    }


def measure(search: Search, batch: list, stream, marked: bool) -> tuple[dict, list]:
    """Measure query formatting, GPU-result search and CPU collection in a single execution."""
    begin = torch.cuda.Event(enable_timing=True) if marked else None
    end = torch.cuda.Event(enable_timing=True) if marked else None
    start = time.perf_counter()
    count, nonzeros = search.pack(batch)
    prepared = time.perf_counter()
    # Both native graph nodes and our small GPU zero-fill execute on this stream.
    # No CPU query mapping/packing or result construction between CUDA events.
    with torch.cuda.stream(stream):
        if marked:
            begin.record(stream)
        search.launch(count, nonzeros)
        result = search.device_results(count)
        if marked:
            end.record(stream)
    search.wait()
    completed = time.perf_counter()
    collected = search.collect(result)
    finished = time.perf_counter()
    sample = dict(
        wall_ms=1000 * (finished - start),
        query_prepare_wall_ms=1000 * (prepared - start),
        device_search_wall_ms=1000 * (completed - prepared),
        collection_wall_ms=1000 * (finished - completed),
    )
    if marked:
        sample["cuda_search_ms"] = begin.elapsed_time(end)
    return sample, collected


def compare_paths(public: list, staged: list) -> None:
    """Require equal top10 scores to the public API; allow alternative IDs only at ties."""
    for (_, expected), (_, actual) in zip(public, staged, strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


def quantization_check(
    documents: sparse.csr_matrix, queries: sparse.csr_matrix, actual: list
) -> dict:
    """Describe FP16-storage changes separately from exactness on the stored representation."""
    fp32 = (queries @ documents.T).toarray()
    changed, overlap, max_error = 0, [], 0.0
    for row, (ids, scores) in zip(fp32, actual, strict=True):
        expected = np.argpartition(row, -len(ids))[-len(ids) :]
        common = len(set(ids) & set(expected)) / len(ids)
        changed += common < 1
        overlap.append(common)
        max_error = max(max_error, float(np.max(np.abs(scores - row[ids]), initial=0)))
    return dict(
        queries=len(actual),
        changed_top10_sets=changed,
        mean_top10_overlap=float(np.mean(overlap)),
        max_returned_score_change=max_error,
        note="Set overlap is tie-sensitive; this is not a relevance-quality evaluation",
    )


def marker_calibration(pairs: list[dict], limit: float) -> dict:
    """Return JSON-safe measured overhead and the decision to instrument headline calls."""
    overhead = float(
        np.mean([p["marked"]["device_search_wall_ms"] for p in pairs])
        / np.mean([p["unmarked"]["device_search_wall_ms"] for p in pairs])
        - 1
    )
    return dict(
        pairs=pairs,
        wall_overhead_fraction=overhead,
        accepted=bool(abs(overhead) <= limit),
        stream="upstream CUDA stream, before launch through GPU zero-fill",
        meaning="Native search + GPU completion; CPU format/collection excluded, native transfers included",
    )


def run_case(cfg: dict, rows: list[dict], k: int, root: Path) -> dict:
    """Build once, check exhaustive rankings, then save calibrated full-search samples."""
    from flash_retr import gpu

    path = root / f"case_k{k}.json"
    if path.exists():
        raise FileExistsError(path)
    result = dict(
        status="initializing", k=k, scope="search", samples=[], provenance=provenance(cfg)
    )
    save(path, result)
    try:
        start = time.perf_counter()
        logging.info("k=%d: preparing existing vectors (no encoding)", k)
        queries, documents, sources = prepare(cfg, rows, k)
        if documents.shape[0] != 1000000 or queries.shape[0] != 6980:
            raise ValueError("Pilot requires frozen real MS MARCO 1M / 6980 queries")
        index_path = data.path_value(cfg["index_root"]) / f"k{k}"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        result.update(status="building_index", document_nnz=int(documents.nnz))
        save(path, result)
        logging.info("k=%d: building/loading document-only index at %s", k, index_path)
        index = build_index(documents, index_path)
        free_before, total = gpu.mem_info()
        search = Search(
            index, documents.shape[1], cfg["query_batch_size"], cfg["top_n"], cfg["algorithm"]
        )
        if (
            search.engine.max_batch != 512
            or search.engine.num_docs != 1000000
            or search.engine.host_post is not None
        ):
            raise RuntimeError("Unexpected corpus/query batching or host-posting fallback")
        packed = query_rows(queries)
        native_stream = torch.cuda.ExternalStream(gpu.stream_handle(search.engine.stream), device=0)
        # Four spread-out queries are checked over all 1M original document IDs.
        probes = np.array([0, len(packed) // 3, 2 * len(packed) // 3, len(packed) - 1])
        probe_rows = [packed[i] for i in probes]
        public = search(probe_rows)
        probe_sample, actual = measure(search, probe_rows, native_stream, True)
        compare_paths(public, actual)
        json.dumps(probe_sample)
        rounded = stored_vectors(documents)
        result["correctness"] = verify(rounded, queries[probes], actual, cfg["top_n"])
        result["fp16_effect"] = quantization_check(documents, queries[probes], actual)
        batch_public = search(packed[:512])
        _, batch_staged = measure(search, packed[:512], native_stream, True)
        compare_paths(batch_public, batch_staged)
        result["batch_correctness"] = verify_returned(rounded, queries[:512], batch_staged)
        result["public_staged_parity"] = True
        seal_index(index_path)
        result.update(
            status="warming",
            documents=documents.shape[0],
            queries=queries.shape[0],
            query_batch_size=cfg["query_batch_size"],
            corpus_blocks=1,
            index_internal_tile_documents=search.engine.index_tile,
            pruning_block_documents=search.engine.block_size,
            representation=cfg.get("representation", "csrv2"),
            similarity=(
                "raw SPLADE dot product; no normalization"
                if cfg.get("representation") in ("spladev3", "linear_splade")
                else "dot on normalized CSRv2 vectors; no post-FP16 renormalization"
            ),
            document_dtype="float16",
            query_dtype="float32",
            accumulator_dtype="float32",
            headline_metric="device_search_wall_ms",
            timing_protocol="staged_gpu_results_v2",
            gpu_output_alias_verified=True,
            source_paths=sources,
            index_path=str(index_path),
            index_bytes=sum(p.stat().st_size for p in index_path.rglob("*") if p.is_file()),
            prepare_seconds=time.perf_counter() - start,
            timing_includes=[
                "native graph transfers",
                "native exact top10",
                "GPU zero-score fillers and original-ID output",
                "GPU completion wait",
            ],
            timing_excludes=[
                "encoding",
                "SAE/normalization",
                "index build/load",
                "query CSR conversion",
                "JIT/CUDA graph warmup",
                "correctness",
                "disk writes",
                "CPU query feature mapping/packing (recorded separately)",
                "CPU result collection (recorded separately)",
            ],
        )
        save(path, result)
        logging.info("k=%d: correctness passed, warming %d batches", k, cfg["search_warmup"])
        del documents, rounded, actual, public, batch_public, batch_staged
        gc.collect()
        for batch in batches(packed, cfg["query_batch_size"], cfg["search_warmup"]):
            measure(search, batch, native_stream, False)
        free_after, _ = gpu.mem_info()
        result["memory"] = dict(
            device_total_bytes=total,
            driver_free_before_load=free_before,
            driver_free_after_warmup=free_after,
            engine_resident_delta_bytes=free_before - free_after,
            peak_vram_bytes=None,
            note="Driver allocations bypass PyTorch; resident delta is not a peak",
        )
        pairs = []
        for i, batch in enumerate(batches(packed, cfg["query_batch_size"], cfg["marker_pairs"])):
            pair = {}
            for marked in [False, True] if i % 2 == 0 else [True, False]:
                pair["marked" if marked else "unmarked"] = measure(
                    search, batch, native_stream, marked
                )[0]
            pairs.append(pair)
        result["markers"] = marker_calibration(pairs, cfg["marker_overhead_limit"])
        marked = result["markers"]["accepted"]
        if "PERFORMANCE_DEADLINE" in os.environ:
            # Use whole calls for budgeting: CPU packing/collection still consume allocation time.
            probe_ms = max(p["unmarked"]["wall_ms"] for p in pairs)
            predicted = 1.5 * (cfg["search_rounds"] + cfg["profile_rounds"]) * probe_ms / 1000
            if predicted + 60 > float(os.environ["PERFORMANCE_DEADLINE"]) - time.time():
                raise RuntimeError("Complete-call estimate exceeds remaining allocation time")
        save(path, result)
        logging.info("k=%d: timing %d complete-search batches", k, cfg["search_rounds"])
        rankings = {}
        query_ids = [row["id"] for row in rows if row["role"] == "query"]
        for i, batch in enumerate(batches(packed, cfg["query_batch_size"], cfg["search_rounds"])):
            sample, predictions = measure(search, batch, native_stream, marked)
            result["samples"].append(
                {**sample, "query_start": (i * cfg["query_batch_size"]) % len(packed)}
            )
            # Retain each query once from outputs already computed and collected.
            # No extra GPU inference/search or relevance work occurs inside the timer.
            if len(rankings) < len(packed):
                for j, prediction in enumerate(predictions):
                    query = (i * cfg["query_batch_size"] + j) % len(packed)
                    if query not in rankings:
                        rankings[query] = prediction
        result["profile_samples"] = []
        if not marked:
            for batch in batches(packed, cfg["query_batch_size"], cfg["profile_rounds"]):
                result["profile_samples"].append(measure(search, batch, native_stream, True)[0])
        times = np.array([sample["device_search_wall_ms"] for sample in result["samples"]])
        result["end_to_end_mean_ms_batch"] = float(
            np.mean([s["wall_ms"] for s in result["samples"]])
        )
        result["phase_means_ms"] = {
            key: float(np.mean([s[key] for s in result["samples"]]))
            for key in ("query_prepare_wall_ms", "device_search_wall_ms", "collection_wall_ms")
        }
        result.update(
            status="complete",
            mean_ms_batch=float(times.mean()),
            median_ms_batch=float(np.median(times)),
            p95_ms_batch=float(np.percentile(times, 95)),
            mean_ms_query=float(times.mean() / cfg["query_batch_size"]),
            queries_per_second=float(1000 * cfg["query_batch_size"] / times.mean()),
            phase_breakdown=None,
            phase_note="Scoring and selection are coupled; no artificial subtraction",
        )
        ranking_path = root / f"rankings_k{k}.jsonl"
        with ranking_path.open("w") as stream:
            for query, (ids, scores) in sorted(rankings.items()):
                stream.write(
                    json.dumps(
                        dict(
                            qid=query_ids[query],
                            corpus_row_ids=ids.tolist(),
                            scores=scores.tolist(),
                        )
                    )
                    + "\n"
                )
        result["rankings"] = dict(
            file=ranking_path.name,
            queries=len(rankings),
            sha256=data.digest(ranking_path),
            document_ids="manifest row indices",
            precision="FP16 documents, FP32 queries/accumulation",
        )
        del search, index
        gc.collect()
        logging.info("k=%d complete: %.3f ms/batch", k, result["mean_ms_batch"])
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save(path, result)
    return result


def validate_config(cfg: dict) -> None:
    """Keep the initial integration narrow; reject scoring-only or externally blocked comparisons."""
    representation = cfg.get("representation", "csrv2")
    if representation not in ("csrv2", "spladev3", "csrv2_linear", "linear_splade"):
        raise ValueError("Unsupported FlashRetrieve representation")
    if representation in ("csrv2_linear", "linear_splade") and (
        cfg["embedding_dim"] != 2560 or cfg.get("linear", {}).get("hidden_dim") != 10240
    ):
        raise ValueError("Linear heads require original Qwen2560 inputs and 10240 latent features")
    if representation == "spladev3" and (
        cfg["embedding_dim"] != 30522
        or not cfg.get("splade", {}).get("revision")
        or cfg.get("prompt_mode") != "none"
    ):
        raise ValueError("SPLADEv3 requires its pinned vocabulary and unprompted artifacts")
    if cfg["scope"] != "search" or cfg["documents"] != 1000000 or cfg["query_batch_size"] != 512:
        raise ValueError(
            "FlashRetrieve requires complete search on one 1M corpus with 512-query batches"
        )
    if cfg["algorithm"] != "bm" or cfg["top_n"] != 10 or cfg["dtype"] != "float32":
        raise ValueError("Use native bm, exact top10 and original FP32 inputs")
    if not cfg["ks"] or any(type(k) is not int or not 1 <= k <= 256 for k in cfg["ks"]):
        raise ValueError("ks must be distinct positive sparsities up to the native 256-term limit")
    if len(set(cfg["ks"])) != len(cfg["ks"]):
        raise ValueError("Duplicate sparsities")
    for key in (
        "search_warmup",
        "search_rounds",
        "profile_rounds",
        "marker_pairs",
        "prepare_batch_size",
    ):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 <= cfg["marker_overhead_limit"] < 1:
        raise ValueError("Invalid marker overhead limit")


def main() -> None:
    """Run only the explicitly configured cases and retain independent per-k failure receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = data.load_config(args.config)
    validate_config(cfg)
    root = data.RESULTS / "E10" / cfg["run_name"]
    root.mkdir(parents=True, exist_ok=True)
    if (root / "summary.json").exists():
        raise FileExistsError(root)
    summary = dict(status="initializing", provenance=provenance(cfg), cases=[])
    save(root / "summary.json", summary)
    try:
        summary["upstream"] = source_info()
        summary["installed_packages"] = {
            d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
        }
        properties = torch.cuda.get_device_properties(0)
        if (
            torch.cuda.device_count() != 1
            or "A100" not in properties.name
            or not 38 * 2**30 <= properties.total_memory < 42 * 2**30
        ):
            raise RuntimeError("Expected one A100 40GB; no CPU/other GPU fallback")
        torch.set_float32_matmul_precision("highest")
        rows = data.load_rows(cfg)
        if "qrels" in cfg:
            from ..quality import load_labels

            qids, _, _ = load_labels(cfg, rows)
            if cfg["search_rounds"] * cfg["query_batch_size"] < len(qids):
                raise ValueError("Too few timed batches to capture every query for quality")
        data.path_value(cfg["index_root"]).parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="flash-fixtures-", dir=data.path_value(cfg["index_root"]).parent
        ) as tmp:
            summary["gpu_fixtures"] = fixtures(Path(tmp) / "index")
        for k in cfg["ks"]:
            result = run_case(cfg, rows, k, root)
            summary["cases"].append(dict(k=k, status=result["status"], file=f"case_k{k}.json"))
            save(root / "summary.json", summary)
        summary["status"] = "complete"
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        summary["adapter_sources"] = {
            str(p.name): data.digest(p)
            for p in Path(__file__).parent.iterdir()
            if p.suffix in (".py", ".json")
        }
        save(root / "summary.json", summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
