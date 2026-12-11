"""E10: export cached CSRv2 vectors and benchmark indexed CPU retrieval.

N = documents, Q = queries, H = SAE feature space. Sparse matrices are [N, H]
and [Q, H]. active_features controls sparsity; top_n controls returned results.
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from scipy import sparse

from csrv2_repro.common import OUTPUTS, RESULTS, load_config, provenance, write_json


def digest(path: Path) -> str:
    """Hash an artifact without loading the whole file into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def vector_settings(cfg: dict) -> dict:
    """Identify the cached model and input settings independently of search tuning."""
    keys = (
        "task",
        "manifest",
        "split",
        "csrv2",
        "dtype",
        "max_seq_length",
        "padding_side",
        "prompt_mode",
        "embedding_dim",
        "active_features",
    )
    return {key: cfg[key] for key in keys if key in cfg}


def validate_config(cfg: dict) -> None:
    """Reject unsupported inputs and ambiguous or invalid experiment settings."""
    if cfg.get("repeat_corpus_to") or cfg.get("duplicate_control"):
        raise ValueError("E10 starts from the original corpus, without artificial repetition")
    for key in ("prepare_batch_size", "top_n", "threads", "search_rounds"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(cfg["warmup_queries"]) is not int or cfg["warmup_queries"] < 0:
        raise ValueError("warmup_queries must be a nonnegative integer")
    widths = cfg["active_features"]
    if (
        not widths
        or len(set(widths)) != len(widths)
        or any(type(k) is not int or k < 1 for k in widths)
    ):
        raise ValueError("active_features must contain distinct positive integers")
    if not cfg["heap_factors"] or any(
        not np.isfinite(factor) or factor <= 0 for factor in cfg["heap_factors"]
    ):
        raise ValueError("heap_factors must contain positive finite values")
    if cfg["dtype"] != "float32":
        raise ValueError("The initial E10 export requires FP32 caches")
    for key in ("n_postings", "min_cluster_size"):
        if type(cfg["index"][key]) is not int or cfg["index"][key] < 1:
            raise ValueError(f"index.{key} must be a positive integer")
    for key in ("centroid_fraction", "summary_energy"):
        if not 0 < cfg["index"][key] <= 1:
            raise ValueError(f"index.{key} must be within (0, 1]")
    if not np.isfinite(cfg["index"]["max_fraction"]) or cfg["index"]["max_fraction"] <= 0:
        raise ValueError("index.max_fraction must be positive and finite")


def validate_vectors(matrix: sparse.csr_matrix, active_features: int) -> None:
    """Require finite, nonnegative, normalized sparse vectors, allowing zero rows."""
    if min(matrix.shape) < 1:
        raise ValueError("Expected a nonempty sparse matrix")
    if matrix.dtype != np.float32 or not np.isfinite(matrix.data).all():
        raise ValueError("Expected finite FP32 vectors")
    if (matrix.data < 0).any() or np.diff(matrix.indptr).max(initial=0) > active_features:
        raise ValueError("Invalid CSRv2 nonzero values or active-feature count")
    norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
    if not np.all(np.isclose(norms, 0) | np.isclose(norms, 1, atol=1e-5)):
        raise ValueError("Expected unit-normalized or all-zero vectors")


def write_documents(matrix: sparse.csr_matrix, path: Path) -> None:
    """Export nonzero features with stable row IDs matching the saved manifest."""
    with path.open("w", encoding="utf-8") as stream:
        for index in range(matrix.shape[0]):
            start, end = matrix.indptr[index : index + 2]
            vector = {
                str(int(i)): float(v)
                for i, v in zip(
                    matrix.indices[start:end],
                    matrix.data[start:end],
                )
            }
            stream.write(json.dumps(dict(id=index, vector=vector)) + "\n")


def export_vectors(cfg: dict, root: Path, device_name: str) -> None:
    """Apply the released SAE to cached backbone outputs, with no text encoding."""
    import torch
    from sentence_transformers.sparse_encoder.models import SparseAutoEncoder
    from csrv2_repro.performance import data as inputs

    root.mkdir(parents=True, exist_ok=True)
    if (root / "export.json").exists():
        raise FileExistsError(f"Export already exists in {root}; choose another run_name")
    device = torch.device(
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else "cpu"
        if device_name == "auto"
        else device_name
    )
    torch.set_float32_matmul_precision("highest")
    rows = inputs.load_rows(cfg)
    vectors, files = inputs.load_cached(
        cfg, rows, inputs.upstream_prompts(), Path(cfg["cache_root"]), models=("csrv2",)
    )
    manifest = root / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    spec = cfg["csrv2"]
    sae = (
        SparseAutoEncoder.load(
            spec["model"],
            subfolder="3_SparseAutoEncoder",
            revision=spec["revision"],
        )
        .to(device=device, dtype=torch.float32)
        .eval()
    )
    metadata = dict(
        complete=False,
        settings=vector_settings(cfg),
        provenance=provenance(cfg),
        manifest_sha256=digest(manifest),
        cache_files=files,
        widths=[],
    )
    with torch.inference_mode():
        for width in cfg["active_features"]:
            directory = root / f"k{width}"
            directory.mkdir(exist_ok=True)
            artifacts = {}
            for role in ("document", "query"):
                array = vectors["csrv2", role]  # Pre-head [rows, 2560] cache.
                chunks = []
                for start in range(0, len(array), cfg["prepare_batch_size"]):
                    batch = inputs.prepare_vectors(
                        array[start : start + cfg["prepare_batch_size"]],
                        device,
                        width,
                        sae,
                    )  # Normalized [batch, H]; compress before keeping it on CPU.
                    chunks.append(sparse.csr_matrix(batch.cpu().numpy()))
                matrix = sparse.vstack(chunks, format="csr")
                matrix.eliminate_zeros()
                validate_vectors(matrix, width)
                path = directory / f"{role}.npz"
                sparse.save_npz(path, matrix)
                artifacts[role] = dict(
                    shape=list(matrix.shape), nnz=matrix.nnz, sha256=digest(path)
                )
                if role == "document":
                    path = directory / "documents.jsonl"
                    write_documents(matrix, path)
                    artifacts["jsonl_sha256"] = digest(path)
            metadata["widths"].append(dict(active_features=width, **artifacts))
    metadata["complete"] = True
    write_json(root / "export.json", metadata)


def exact_reference(documents: sparse.csr_matrix, queries: sparse.csr_matrix, top_n: int) -> list:
    """Find FP32 top scores per query without materializing a Q-by-N score matrix."""
    references = []
    count = min(top_n, documents.shape[0])
    transposed = documents.T.tocsr()
    for query in queries:
        scores = (query @ transposed).toarray().ravel()  # Only [N] is dense.
        ids = np.argpartition(-scores, count - 1)[:count]
        ids = ids[np.lexsort((ids, -scores[ids]))]
        cutoff = float(scores[ids[-1]])
        tolerance = 1e-6 + 1e-5 * abs(cutoff)
        strict = np.flatnonzero(scores > cutoff + tolerance)
        references.append(
            dict(
                ids=ids.tolist(),
                cutoff=cutoff,
                strict=strict.tolist(),
                positive_matches=int(np.count_nonzero(scores > 0)),
            )
        )
    return references


def retrieval_metrics(
    documents: sparse.csr_matrix,
    query: sparse.csr_matrix,
    reference: dict,
    returned: list,
    top_n: int,
) -> dict:
    """Evaluate returned IDs using FP32 scores, allowing any valid IDs at a tied cutoff."""
    ids = np.asarray([int(row[2]) for row in returned], dtype=np.int64)
    if (
        len(ids) > top_n
        or len(set(ids)) != len(ids)
        or (len(ids) and (ids.min() < 0 or ids.max() >= documents.shape[0]))
    ):
        raise ValueError("Seismic returned duplicate, invalid or too many document IDs")
    if any(not np.isfinite(row[1]) for row in returned):
        raise ValueError("Seismic returned a non-finite score")
    scores = (documents[ids] @ query.T).toarray().ravel()
    strict = set(reference["strict"])
    count = len(reference["ids"])
    tolerance = 1e-6 + 1e-5 * abs(reference["cutoff"])
    tied = np.count_nonzero(np.abs(scores - reference["cutoff"]) <= tolerance)
    hits = len(strict.intersection(ids)) + min(int(tied), count - len(strict))
    return dict(
        id_recall_at_10=len(set(reference["ids"]).intersection(ids)) / count,
        tie_aware_recall_at_10=hits / count,
        returned=len(ids),
        max_score_error=float(np.max(np.abs(scores - [r[1] for r in returned]), initial=0)),
    )


def peak_rss_bytes() -> int:
    """Return the process-lifetime RSS high-water mark, using platform-specific units."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def cpu_model() -> str:
    """Read the CPU model on Linux, with a portable fallback for local checks."""
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def benchmark_width(cfg: dict, root: Path, width: int, artifact: dict) -> dict:
    """Build one Seismic index and time complete single-query searches on CPU."""
    import psutil
    from seismic import SeismicIndex, get_seismic_string

    directory = root / f"k{width}"
    for role in ("document", "query"):
        if digest(directory / f"{role}.npz") != artifact[role]["sha256"]:
            raise ValueError(f"Changed {role} export at width {width}")
    jsonl = directory / "documents.jsonl"
    if digest(jsonl) != artifact["jsonl_sha256"]:
        raise ValueError("Changed Seismic document export")
    documents = sparse.load_npz(directory / "document.npz")
    queries = sparse.load_npz(directory / "query.npz")
    validate_vectors(documents, width)
    validate_vectors(queries, width)
    if not 1 <= cfg["top_n"] <= documents.shape[0] or cfg["top_n"] != 10:
        raise ValueError("The initial E10 benchmark requires top_n=10 and at least 10 documents")
    start = time.perf_counter()
    references = exact_reference(documents, queries, cfg["top_n"])
    reference_seconds = time.perf_counter() - start
    process = psutil.Process()
    build_options = dict(
        cfg["index"], doc_cut=width, nknn=0, load_content=False, num_threads=cfg["threads"]
    )
    rss_before = process.memory_info().rss
    start = time.perf_counter()
    index = SeismicIndex.build(str(jsonl), **build_options)
    build_seconds = time.perf_counter() - start
    if index.len != documents.shape[0]:
        raise ValueError("Seismic index and source document counts differ")
    rss_after = process.memory_info().rss
    index.save(str(directory / "index"))
    index_path = directory / "index.index.seismic"
    # String conversion and array construction are outside all search timers.
    prepared = [
        (str(i), np.asarray(query.indices, dtype=get_seismic_string()), query.data.copy())
        for i, query in enumerate(queries)
    ]
    order = np.random.default_rng(cfg["seed"]).permutation(queries.shape[0])
    measurements = []
    for factor in cfg["heap_factors"]:

        def search(position: int) -> list:
            """Return native top results, preserving all active query features."""
            query_id, components, values = prepared[position]
            return index.search(
                query_id=query_id,
                query_components=components,
                query_values=values,
                k=cfg["top_n"],
                query_cut=len(components),
                heap_factor=factor,
                n_knn=0,
                sorted=True,
            )

        for step in range(cfg["warmup_queries"]):
            search(int(order[step % len(order)]))
        durations, predictions = [], {}
        for repeat in range(cfg["search_rounds"]):
            for position in order:
                start = time.perf_counter_ns()
                returned = search(int(position))
                durations.append((time.perf_counter_ns() - start) / 1e6)
                if repeat == 0:
                    predictions[int(position)] = returned
        # Evaluate after timing; no qrels or exact scores influence candidate search.
        metrics = [
            retrieval_metrics(documents, queries[i], references[i], predictions[i], cfg["top_n"])
            for i in range(queries.shape[0])
        ]
        measurements.append(
            dict(
                heap_factor=factor,
                latency_ms_mean=statistics.mean(durations),
                latency_ms_p95=float(np.percentile(durations, 95)),
                samples_ms=durations,
                queries_per_second=1000 / statistics.mean(durations),
                id_recall_at_10=statistics.mean(row["id_recall_at_10"] for row in metrics),
                tie_aware_recall_at_10=statistics.mean(
                    row["tie_aware_recall_at_10"] for row in metrics
                ),
                queries_with_short_results=sum(row["returned"] < cfg["top_n"] for row in metrics),
                max_score_error=max(row["max_score_error"] for row in metrics),
                per_query=metrics,
            )
        )
    return dict(
        active_features=width,
        documents=documents.shape[0],
        queries=queries.shape[0],
        zero_queries=int(np.count_nonzero(np.diff(queries.indptr) == 0)),
        queries_without_positive_matches=sum(row["positive_matches"] == 0 for row in references),
        reference_seconds=reference_seconds,
        build_seconds=build_seconds,
        build_options=build_options,
        index_file_bytes=index_path.stat().st_size,
        index_sha256=digest(index_path),
        rss_before_build_bytes=rss_before,
        rss_after_build_bytes=rss_after,
        process_lifetime_peak_rss_bytes=peak_rss_bytes(),
        measurements=measurements,
    )


def run_search(cfg: dict, root: Path) -> None:
    """Verify an export and checkpoint each completed width to a small result JSON."""
    os.environ["RAYON_NUM_THREADS"] = str(cfg["threads"])
    try:
        installed = version("pyseismic-lsr")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "Seismic search requires the Linux binding: uv run --extra seismic ..."
        ) from exc
    if installed != "0.5.4":
        raise RuntimeError("Use the pinned seismic extra: uv run --extra seismic ...")
    exported = json.loads((root / "export.json").read_text())
    if not exported["complete"] or exported["settings"] != vector_settings(cfg):
        raise ValueError("Export settings do not match this config")
    if digest(root / "manifest.jsonl") != exported["manifest_sha256"]:
        raise ValueError("Export manifest changed")
    result = dict(
        complete=False,
        provenance=provenance(cfg),
        seismic_version=version("pyseismic-lsr"),
        script_sha256=digest(Path(__file__)),
        export_sha256=digest(root / "export.json"),
        exported_fp32=True,
        index_document_dtype="float16",
        query_dtype="float32",
        hardware=dict(cpu=cpu_model(), logical_cpus=os.cpu_count(), rayon_threads=cfg["threads"]),
        timing="Native single-query search including Python binding and result selection; no preparation",
        memory_note="RSS includes Python, source vectors and reference data; peak is process-lifetime",
        recall_note="FP32 ground truth; tied cutoff accepts alternative IDs; missing results count as misses",
        widths=[],
    )
    destination = RESULTS / "E10" / cfg["run_name"] / "summary.json"
    try:
        for artifact in exported["widths"]:
            result["widths"].append(
                benchmark_width(cfg, root, artifact["active_features"], artifact)
            )
            write_json(destination, result)
        result["complete"] = True
    except Exception as exc:
        result["failure"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(destination, result)


def main() -> None:
    """Run either vector export or CPU indexed retrieval from one TOML config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "search"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    if args.command == "search" and args.device != "auto":
        parser.error("--device selects the export device; Seismic search runs on CPU")
    cfg = load_config(args.config)
    validate_config(cfg)
    default_root = Path(os.environ.get("SCRATCH_ROOT", OUTPUTS)) / "e10"
    root = Path(os.environ.get("E10_ROOT", default_root)) / cfg["run_name"]
    if args.command == "export":
        export_vectors(cfg, root, args.device)
    else:
        run_search(cfg, root)


if __name__ == "__main__":
    main()
