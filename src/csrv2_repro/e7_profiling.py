"""E7: profile raw-text encoding and exact search over prepared embeddings.

Both cache sources return NumPy matrices keyed by (model, role). Rows are texts,
columns are features. Shape notation below:

- Q: number of queries; N: number of corpus documents.
- B: queries in one timed batch; C: documents in one corpus block.
- D: backbone width (2,560 for Qwen3); H: sparse-head width (10,240 for CSRv2).
- F: width used by the search case (D for dense, k for MRL, H for CSRv2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, SparseEncoder
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder
from torch.nn import functional as F

from csrv2_repro.common import (
    OUTPUTS,
    RESULTS,
    load_config,
    provenance,
    upstream_prompts,
    write_json,
)
from csrv2_repro.encoders import embedding_cache_path

logger = logging.getLogger(__name__)
ROLES = ("query", "document")
MODELS = ("dense", "csrv2")
DEFAULT_SEARCH_METHODS = ("qwen_dense", "mrl", "csrv2")
SPARSE_QUERY_METHOD = "csrv2_sparse_query"
ScoreSelector = Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]]
TextRow = dict[str, str]
EmbeddingsByModelAndRole = dict[tuple[str, str], np.ndarray]
EncodingOptions = tuple[str | None, int, int]


def main() -> None:
    """Parse E7 options and run one independent profiling stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("encode", "search"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        if name == "search":
            command.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    positive_keys = (
        ("encoding_batch_size", "encoding_k")
        if args.command == "encode"
        else ("query_batch_size", "search_rounds", "corpus_block_size", "top_n")
    )
    for key in positive_keys:
        if cfg[key] <= 0:
            parser.error(f"{key} must be positive")
    if cfg["prompt_mode"] not in ("both", "query"):
        parser.error("prompt_mode must be both or query")
    stride = cfg.get("encoding_profile_stride", 1)
    if type(stride) is not int or stride < 0:
        parser.error("encoding_profile_stride must be a nonnegative integer")
    root = Path(os.environ.get("SCRATCH_ROOT", OUTPUTS))
    run_dir = root / "e7" / cfg["run_name"]
    out = RESULTS / "E7" / cfg["run_name"]
    if args.command == "search":
        if "manifest" not in cfg:
            parser.error("search requires manifest in the config")
        source = cfg.get("embedding_source")
        if source not in ("cache", "encoded"):
            parser.error("search requires embedding_source to be cache or encoded")
        if source == "cache" and "cache_root" not in cfg:
            parser.error("search with embedding_source=cache requires cache_root")
        if source == "cache" and cfg["cache_corpus_chunk_size"] <= 0:
            parser.error("cache_corpus_chunk_size must be positive")
        ks = cfg["ks"]
        if (
            not ks or any(type(k) is not int or k <= 0 for k in ks)
            or len(set(ks)) != len(ks)
        ):
            parser.error("ks must contain distinct positive integers")
        for key in ("search_warmup", "search_phase_rounds", "search_preflight_batches"):
            if type(cfg.get(key, 0)) is not int or cfg.get(key, 0) < 0:
                parser.error(f"{key} must be a nonnegative integer")
        methods = cfg.get("search_methods", DEFAULT_SEARCH_METHODS)
        if (
            not isinstance(methods, (list, tuple))
            or not methods
            or any(method not in (*DEFAULT_SEARCH_METHODS, SPARSE_QUERY_METHOD) for method in methods)
            or len(set(methods)) != len(methods)
        ):
            parser.error("search_methods must contain distinct supported methods")
        prepare_size = cfg.get("sae_prepare_block_size", cfg["corpus_block_size"])
        if type(prepare_size) is not int or prepare_size <= 0:
            parser.error("sae_prepare_block_size must be a positive integer")
        if cfg.get("compare_selectors") and (
            methods != [SPARSE_QUERY_METHOD]
            or cfg["ks"] != [2]
            or cfg.get("repeat_corpus_to", 0) <= cfg["corpus_block_size"]
        ):
            parser.error("compare_selectors requires sparse-query width 2 and a multi-block repeated corpus")
        if cfg.get("sparse_query_selector", "two_sort") not in SELECTORS:
            parser.error("sparse_query_selector must name a supported selector")
        if args.preflight_only and not cfg.get("search_preflight_batches"):
            parser.error("--preflight-only requires search_preflight_batches > 0")
        if cfg.get("require_a100_40gb"):
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                parser.error("This sweep requires one visible A100 40 GB")
            gpu = torch.cuda.get_device_properties(0)
            if "A100" not in gpu.name or not 38 * 2**30 <= gpu.total_memory < 42 * 2**30:
                parser.error(f"Expected an A100 40 GB, got {gpu.name} ({gpu.total_memory} bytes)")
            torch.set_float32_matmul_precision("highest")
    rows = load_rows(cfg)
    all_prompts = upstream_prompts()
    prompts = {task: all_prompts[task] for task in sorted({row["task"] for row in rows})}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.command == "encode":
        measurements = encode_rows(cfg, rows, prompts, run_dir, device)
        write_json(
            out / "encoding.json",
            dict(
                measurements=measurements,
                embeddings=str(run_dir),
                provenance=provenance(cfg),
            ),
        )
    else:
        vectors, paths = (
            load_cached(cfg, rows, prompts, Path(cfg["cache_root"]))
            if source == "cache"
            else load_encoded(cfg, rows, prompts, run_dir)
        )
        for variant, indices, distinct_documents in search_corpora(cfg, rows):
            label = f"{source}_{variant}" if variant else source
            logger.info("Benchmarking corpus %s", label)
            trace_path = root / "e7" / "traces" / cfg["run_name"] / f"{label}.json"
            suffix = "_preflight" if args.preflight_only else ""
            result_path = out / f"retrieval_{label}{suffix}.json"
            metadata = dict(
                source=source,
                corpus_variant=variant,
                distinct_document_texts=distinct_documents,
                manifest=cfg["manifest"],
                input_files=paths,
                provenance=provenance(cfg),
            )
            if cfg.get("search_preflight_batches"):
                with Path(cfg["manifest"]).open("rb") as stream:
                    metadata["manifest_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
                with Path(__file__).open("rb") as stream:
                    metadata["runner_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
                if indices is not None:
                    ordered_indices = indices.astype("<i8", copy=False)
                    metadata["corpus_indices_sha256"] = hashlib.sha256(ordered_indices).hexdigest()
                metadata["runtime"] = dict(
                    cuda=torch.version.cuda,
                    gpu_total_memory_bytes=torch.cuda.get_device_properties(device).total_memory
                    if device.type == "cuda" else None,
                    numpy=np.__version__,
                    matmul_precision=torch.get_float32_matmul_precision(),
                    tf32=torch.backends.cuda.matmul.allow_tf32,
                )
                metadata["planned_cases"] = [
                    dict(method=method, k=k) for method, k in search_cases(cfg)
                ]

            def save_results(results: list[dict], trace: dict | None, complete: bool) -> None:
                """Replace the results atomically so a partial sweep stays readable."""
                measurements = [row for row in results if "ms_per_batch_mean" in row]
                failures = [row for row in results if "failure" in row]
                preflight = [
                    dict(method=row["method"], k=row["k"], **row["preflight"])
                    for row in results if "preflight" in row
                ]
                staging = result_path.with_suffix(".json.tmp")
                write_json(staging, dict(
                    measurements=measurements, failures=failures, preflight=preflight,
                    trace=trace, complete=complete, **metadata,
                ))
                staging.replace(result_path)

            results, trace = run_search(
                cfg, vectors, device, trace_path, indices, out / f"selectors_{label}.json",
                on_case_finished=(lambda results, trace: save_results(results, trace, False))
                if cfg.get("checkpoint_search") else None,
                preflight_only=args.preflight_only,
            )
            save_results(results, trace, True)


def search_corpora(
    cfg: dict, rows: list[TextRow]
) -> Iterator[tuple[str, np.ndarray | None, int | None]]:
    """Choose document row indices while leaving all queries in manifest order."""
    repeat_to = cfg.get("repeat_corpus_to")
    duplicate_control = cfg.get("duplicate_control", False)
    if repeat_to is None and not duplicate_control:
        yield "", None, None
        return
    if repeat_to is not None and duplicate_control:
        raise ValueError("Choose either repeat_corpus_to or duplicate_control")

    texts = [row["text"].strip() for row in rows if row["role"] == "document"]
    rng = np.random.default_rng(cfg["corpus_seed"])
    if repeat_to is not None:
        if type(repeat_to) is not int or repeat_to < len(texts):
            raise ValueError("repeat_corpus_to must be an integer at least as large as the corpus")
        # Repeat every original row evenly, then spread copies across search blocks.
        indices = np.resize(rng.permutation(len(texts)), repeat_to)
        rng.shuffle(indices)
        yield "repeated", indices, len(set(texts))
        return

    first_by_text = {}
    for index, text in enumerate(texts):
        first_by_text.setdefault(text, index)
    unique = rng.permutation(list(first_by_text.values()))
    pool = unique[: (len(unique) + 3) // 4]
    repeated = np.resize(pool, len(unique))
    rng.shuffle(repeated)
    yield "unique", unique, len(unique)
    yield "repeated", repeated, len(pool)


# Inputs and saved embeddings


def task_rows(name: str, split: str = "test") -> list[TextRow]:
    """Read queries and corpus in the original MTEB cache order."""
    import mteb

    task = mteb.get_task(name)
    task.load_data(eval_splits=[split])
    queries = task.queries[split]
    corpus = task.corpus[split]
    # MTEB 1.38.39 sorts document IDs in reverse order before creating cache chunks.
    rows = [
        {"id": key, "text": text, "role": "query", "task": task.metadata.name}
        for key, text in queries.items()
    ]
    rows += [
        {"id": key, "text": corpus[key], "role": "document", "task": task.metadata.name}
        for key in sorted(corpus, reverse=True)
    ]
    return rows


def load_rows(cfg: dict) -> list[TextRow]:
    """Read and validate an E7 manifest or load a single task for encoding."""
    if "manifest" in cfg:
        with Path(cfg["manifest"]).open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    else:
        rows = task_rows(cfg["task"], cfg["split"])
    required_fields = {"id", "text", "role", "task"}
    if any(
        not isinstance(row, dict)
        or row.keys() != required_fields
        or any(not isinstance(value, str) for value in row.values())
        for row in rows
    ):
        raise ValueError("Each input row requires exactly id, text, role and task.")
    keys = [(row["role"], row["task"], row["id"]) for row in rows]
    if len(keys) != len(set(keys)) or {row["role"] for row in rows} != set(ROLES):
        raise ValueError("Inputs require both roles and unique (role, task, id) keys.")
    return rows


def model_tag(model: dict, cfg: dict) -> str:
    """Match the E1/E6b cache identity, including precision and tokenizer settings."""
    return "|".join(
        str(value)
        for value in (
            model["model"],
            model["revision"],
            cfg["dtype"],
            cfg["max_seq_length"],
            cfg["padding_side"],
        )
    )


def read_vectors(path: Path, count: int, dim: int) -> np.ndarray:
    """Read a cache matrix and check its row count, width and storage dtype."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing embedding file: {path}")
    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    if vectors.shape != (count, dim) or vectors.dtype != np.float32:
        raise ValueError(
            f"{path}: expected float32 [{count}, {dim}], got {vectors.dtype} {vectors.shape}"
        )
    logger.info("Read %s (%d rows)", path, count)
    return vectors


def cached_chunks(
    cfg: dict, rows: list[TextRow], prompts: dict[str, str], root: Path
) -> Iterator[tuple[tuple[str, str], Path, np.ndarray, np.ndarray, np.ndarray]]:
    """Resolve cache headers and yield matching source and manifest row indices."""
    groups = defaultdict(list)
    counts = dict.fromkeys(ROLES, 0)
    for row in rows:
        role = row["role"]
        groups[row["task"], role].append((counts[role], row))
        counts[role] += 1

    for task in dict.fromkeys(row["task"] for row in rows):
        original = task_rows(task, cfg.get("split", "test"))
        for role in ROLES:
            selection = groups.get((task, role), [])
            if not selection:
                continue
            full = [row for row in original if row["role"] == role]
            positions = {row["id"]: index for index, row in enumerate(full)}
            for _, row in selection:
                if row["id"] not in positions or full[positions[row["id"]]] != row:
                    raise ValueError(f"Manifest row does not match {task}/{role}/{row['id']}")
            source_indices = np.array([positions[row["id"]] for _, row in selection])
            target_indices = np.array([index for index, _ in selection])
            texts = [row["text"] for row in full]
            prompt = prompts[task] if cfg["prompt_mode"] == "both" or role == "query" else None
            chunk_size = len(texts) if role == "query" else cfg["cache_corpus_chunk_size"]
            for start in range(0, len(texts), chunk_size):
                end = start + chunk_size
                selected = (source_indices >= start) & (source_indices < end)
                if not selected.any():
                    continue
                for name in MODELS:
                    model = cfg[name]
                    path = embedding_cache_path(
                        root / "emb_cache" / model["cache_run"],
                        model_tag(model, cfg),
                        texts[start:end],
                        prompt,
                        task,
                        role,
                    )
                    chunk = read_vectors(path, min(end, len(texts)) - start, cfg["embedding_dim"])
                    yield (
                        (name, role), path, chunk, source_indices[selected] - start,
                        target_indices[selected],
                    )


def load_cached(
    cfg: dict, rows: list[TextRow], prompts: dict[str, str], root: Path
) -> tuple[EmbeddingsByModelAndRole, list[str]]:
    """Gather the requested cache rows into four matrices in manifest order."""
    vectors = {}
    for role in ROLES:
        count = sum(row["role"] == role for row in rows)
        for name in MODELS:
            vectors[name, role] = np.empty((count, cfg["embedding_dim"]), dtype=np.float32)
    paths = []
    for key, path, chunk, source_indices, target_indices in cached_chunks(cfg, rows, prompts, root):
        vectors[key][target_indices] = chunk[source_indices]
        paths.append(str(path))
    return vectors, paths


def model_inputs(cfg: dict) -> dict:
    """Record the settings that must match between encoding and retrieval."""
    return {
        key: cfg[key]
        for key in (
            "dense",
            "csrv2",
            "dtype",
            "max_seq_length",
            "padding_side",
            "prompt_mode",
            "embedding_dim",
        )
    }


def load_encoded(
    cfg: dict,
    rows: list[TextRow],
    prompts: dict[str, str],
    run_dir: Path,
) -> tuple[EmbeddingsByModelAndRole, list[str]]:
    """Return the same [Q, D] and [N, D] matrices from an E7 encoding run."""
    metadata = json.loads((run_dir / "metadata.json").read_text())
    if metadata != {"models": model_inputs(cfg), "prompts": prompts}:
        raise ValueError(f"Embedding settings do not match {run_dir / 'metadata.json'}")
    with (run_dir / "manifest.jsonl").open() as stream:
        for row in rows:
            if row != json.loads(next(stream, "null")):
                raise ValueError(f"Input mismatch at {row['role']}/{row['task']}/{row['id']}")
        if next(stream, None) is not None:
            raise ValueError("The encoded manifest has extra rows.")
    vectors, paths = {}, []
    for name in MODELS:
        for role in ROLES:
            path = run_dir / "embeddings" / f"{name}_{role}.npy"
            count = sum(row["role"] == role for row in rows)
            vectors[name, role] = read_vectors(path, count, cfg["embedding_dim"])
            paths.append(str(path))
    return vectors, paths


# Encoding benchmark


def load_backbone(
    cfg: dict,
    name: str,
    device: torch.device,
) -> tuple[SentenceTransformer, SparseAutoEncoder | None]:
    """Load the dense encoder or split the released model into backbone and sparse head."""
    spec = cfg[name]
    kwargs = dict(
        revision=spec["revision"],
        device=str(device),
        model_kwargs={"torch_dtype": getattr(torch, cfg["dtype"])},
        tokenizer_kwargs={"padding_side": cfg["padding_side"]},
    )
    if name == "dense":
        backbone, sae = SentenceTransformer(spec["model"], **kwargs), None
    else:
        model = SparseEncoder(spec["model"], **kwargs)
        index, sae = next((i, m) for i, m in enumerate(model) if isinstance(m, SparseAutoEncoder))
        backbone = SentenceTransformer(modules=list(model)[:index], device=str(device))
    backbone.max_seq_length = cfg["max_seq_length"]
    return backbone.eval(), sae


def sync(device: torch.device) -> None:
    """Wait for queued CUDA work before reading the wall clock."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def encode_batch(
    backbone: SentenceTransformer,
    sae: SparseAutoEncoder | None,
    texts: list[str],
    prompt: str | None,
    batch_size: int,
    k: int,
    markers: tuple[torch.cuda.Event, ...] = (),
) -> torch.Tensor:
    """Include sparse projection in the forward and return its reusable dense input."""
    if markers:
        markers[0].record()
    # One row per input text: [texts in this batch, D].
    dense = backbone.encode(
        texts,
        prompt=prompt,
        batch_size=batch_size,
        convert_to_tensor=True,
        show_progress_bar=False,
    )
    if markers:
        markers[1].record()
    if sae is not None:
        # [texts in this batch, H], with up to k nonzeros per row. Include this
        # work in the timer but return the pre-head matrix for later k sweeps.
        sae({"sentence_embedding": dense}, max_active_dims=k)
        if markers:
            markers[2].record()
    return dense


def time_encode_batch(
    backbone: SentenceTransformer,
    sae: SparseAutoEncoder | None,
    texts: list[str],
    options: EncodingOptions,
    device: torch.device,
    markers: tuple[torch.cuda.Event, ...] = (),
) -> tuple[torch.Tensor, float]:
    """Time one encoding forward using the existing batch-boundary synchronization."""
    sync(device)
    start = time.perf_counter()
    dense = encode_batch(backbone, sae, texts, *options, markers=markers)
    sync(device)
    return dense, time.perf_counter() - start


@torch.inference_mode()
def encode_rows(
    cfg: dict,
    rows: list[TextRow],
    prompts: dict[str, str],
    run_dir: Path,
    device: torch.device,
) -> dict:
    """Time raw-text encoding and publish all four pre-head arrays as one completed run."""
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists. Choose a new run_name to encode again.")
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    timings = {}
    batch_size = cfg["encoding_batch_size"]
    profile_stride = cfg.get("encoding_profile_stride", 1)
    with TemporaryDirectory(prefix=f".{run_dir.name}-", dir=run_dir.parent) as tmp:
        staging = Path(tmp) / "run"
        (staging / "embeddings").mkdir(parents=True)
        for name in MODELS:
            backbone, sae = load_backbone(cfg, name, device)
            markers = ()
            if device.type == "cuda" and profile_stride:
                marker_count = 3 if sae is not None else 2
                markers = tuple(torch.cuda.Event(enable_timing=True) for _ in range(marker_count))
                # CUDA events are initialized lazily. Do that before the timed forwards.
                for marker in markers:
                    marker.record()
            timings[name] = {}
            for role in ROLES:
                rows_by_task = defaultdict(list)
                role_rows = [row for row in rows if row["role"] == role]
                for row_index, row in enumerate(role_rows):
                    rows_by_task[row["task"]].append((row_index, row["text"]))
                # Rows follow the manifest, even though the encoder batches by task.
                output = np.lib.format.open_memmap(
                    staging / "embeddings" / f"{name}_{role}.npy",
                    mode="w+",
                    dtype=np.float32,
                    shape=(len(role_rows), cfg["embedding_dim"]),
                )
                elapsed = 0.0
                profiled_batches = profiled_texts = 0
                backbone_stream_ms = sae_stream_ms = 0.0
                for task, items in rows_by_task.items():
                    prompt = (
                        prompts[task] if cfg["prompt_mode"] == "both" or role == "query" else None
                    )

                    options = (prompt, batch_size, cfg["encoding_k"])
                    warmup_texts = [text for _, text in items[:batch_size]]
                    for _ in range(cfg["encoding_warmup"]):
                        encode_batch(backbone, sae, warmup_texts, *options)
                    for offset in range(0, len(items), batch_size):
                        indices, texts = zip(*items[offset : offset + batch_size])
                        batch_markers = ()
                        if markers and profile_stride and offset // batch_size % profile_stride == 0:
                            batch_markers = markers
                        dense, seconds = time_encode_batch(
                            backbone, sae, list(texts), options, device, batch_markers
                        )
                        elapsed += seconds
                        if batch_markers:
                            profiled_batches += 1
                            profiled_texts += len(texts)
                            backbone_stream_ms += markers[0].elapsed_time(markers[1])
                            if sae is not None:
                                sae_stream_ms += markers[1].elapsed_time(markers[2])
                        # Store the intermediates from the timed forward, outside the timer.
                        output[list(indices)] = dense.float().cpu().numpy()
                output.flush()
                del output
                timings[name][role] = dict(
                    texts=len(role_rows),
                    seconds=elapsed,
                    texts_per_second=len(role_rows) / elapsed,
                    profiled_batches=profiled_batches,
                    profiled_texts=profiled_texts,
                    backbone_stream_ms_per_batch_mean=(
                        backbone_stream_ms / profiled_batches if profiled_batches else None
                    ),
                    sae_stream_ms_per_batch_mean=(
                        sae_stream_ms / profiled_batches if profiled_batches and sae is not None else None
                    ),
                )
                logger.info("%s %s: %.3f seconds for %d texts", name, role, elapsed, len(role_rows))
            del backbone, sae
        with (staging / "manifest.jsonl").open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(staging / "metadata.json", {"models": model_inputs(cfg), "prompts": prompts})
        staging.rename(run_dir)
    return timings


# Retrieval benchmark


def prepare_vectors(
    array: np.ndarray,
    device: torch.device,
    k: int | None = None,
    sae: SparseAutoEncoder | None = None,
) -> torch.Tensor:
    """Convert a pre-head matrix [rows, D] to normalized search vectors [rows, F]."""
    if sae is None and k is not None:
        # MRL keeps the first k coordinates: [rows, D] -> [rows, k].
        array = array[:, :k]
    vectors = torch.from_numpy(np.array(array, copy=True, order="C")).to(device)
    if sae is not None:
        # CSRv2 projects to [rows, H]. TopK zeros entries without shrinking H.
        vectors = sae(
            {"sentence_embedding": vectors.to(next(sae.parameters()))},
            max_active_dims=k,
        )["sentence_embedding"].float()
    return F.normalize(vectors, dim=1)


def representation(
    vectors: EmbeddingsByModelAndRole,
    name: str,
    k: int | None,
    sae: SparseAutoEncoder | None,
    block_size: int,
    device: torch.device,
    corpus_indices: np.ndarray | None = None,
    sae_prepare_block_size: int | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Return dense queries [Q, F] and device-resident corpus blocks [C, F]."""
    queries = prepare_vectors(vectors[name, "query"], device, k, sae)
    corpus = vectors[name, "document"]
    if sae is None and k is not None:
        corpus = corpus[:, :k]
    blocks = []
    count = len(corpus) if corpus_indices is None else len(corpus_indices)
    prepare_size = block_size
    if sae is not None and sae_prepare_block_size is not None:
        prepare_size = min(sae_prepare_block_size, block_size)
    for start in range(0, count, block_size):
        stop = min(start + block_size, count)
        chunks = []
        for offset in range(start, stop, prepare_size):
            selection = slice(offset, min(offset + prepare_size, stop))
            rows = selection if corpus_indices is None else corpus_indices[selection]
            chunk = prepare_vectors(corpus[rows], device, k, sae)
            # Keep only compressed chunks resident while assembling a larger search block.
            chunks.append(chunk.to_sparse_csr() if sae is not None else chunk)
        del chunk
        blocks.append(chunks[0] if len(chunks) == 1 else join_csr_rows(chunks))
    return queries, blocks


def join_csr_rows(chunks: list[torch.Tensor]) -> torch.Tensor:
    """Stack CSR row chunks without creating a dense intermediate."""
    pointers = [chunks[0].crow_indices()]
    nnz = chunks[0].values().numel()
    for chunk in chunks[1:]:
        pointers.append(chunk.crow_indices()[1:] + nnz)
        nnz += chunk.values().numel()
    return torch.sparse_csr_tensor(
        torch.cat(pointers),
        torch.cat([chunk.col_indices() for chunk in chunks]),
        torch.cat([chunk.values() for chunk in chunks]),
        size=(sum(len(chunk) for chunk in chunks), chunks[0].shape[1]),
    )


def score_block(
    block: torch.Tensor, queries: torch.Tensor, dense_query_major: bool = False
) -> torch.Tensor:
    """Return cosine scores, with queries first for CSR × CSR or query-major dense."""
    if queries.layout == torch.sparse_csr:
        # Sparse operands use [B, H] @ [H, C], with one CSR result row per query.
        return torch.sparse.mm(queries, block)
    if block.layout == torch.sparse_csr:
        return torch.sparse.mm(block, queries.T)
    if dense_query_major:
        return queries @ block.T
    return block @ queries.T


def sparse_topk(scores: torch.Tensor, top_n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select exact top scores from nonnegative CSR [queries, documents]."""
    query_count, documents = scores.shape
    width = min(top_n, documents)
    values = scores.values()
    columns = scores.col_indices()
    pointers = scores.crow_indices()
    ranks = torch.arange(width, device=scores.device)
    if values.numel() == 0:
        return values.new_zeros((width, query_count)), ranks[:, None].expand(-1, query_count)

    counts = pointers.diff()
    rows = torch.arange(query_count, device=scores.device).repeat_interleave(
        counts, output_size=values.numel()
    )
    # Sort stored entries by descending score within each query row.
    order = values.argsort(descending=True)
    order = order[rows[order].argsort(stable=True)]
    slots = pointers[:-1, None] + ranks
    selected = order[slots.clamp_max(values.numel() - 1)]
    positive = (ranks < counts[:, None]) & (values[selected] > 0)
    return fill_zero_scores(values[selected], columns[selected], positive)


def fill_zero_scores(
    scores: torch.Tensor, ids: torch.Tensor, positive: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Complete each row's top-k with distinct zero-score document IDs."""
    query_count, width = scores.shape
    ranks = torch.arange(width, device=scores.device)
    selected_scores = scores.masked_fill(~positive, -torch.inf)

    # If fewer than width positives exist, they are all selected. The first
    # width document IDs therefore contain enough zero-score fillers.
    overlaps = (ranks == ids[:, :, None]) & positive[:, :, None]
    zeros = scores.new_zeros((query_count, width)).masked_fill(overlaps.any(dim=1), -torch.inf)
    candidates = torch.cat((selected_scores, zeros), dim=1)
    best, indices = candidates.topk(width, dim=1)
    candidate_ids = torch.cat((ids, ranks.expand(query_count, -1)), dim=1)
    return best.T, candidate_ids.gather(1, indices).T


def dense_score_topk(scores: torch.Tensor, top_n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank CSR scores after materializing the complete [queries, documents] matrix."""
    best, ids = scores.to_dense().topk(min(top_n, scores.shape[1]), dim=1)
    return best.T, ids.T


def padded_row_topk(scores: torch.Tensor, top_n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather stored scores by row, pad to the longest row, and rank in one call."""
    query_count, documents = scores.shape
    width = min(top_n, documents)
    values = scores.values()
    pointers = scores.crow_indices()
    counts = pointers.diff()
    if values.numel() == 0:
        return values.new_zeros((width, query_count)), torch.arange(
            width, device=scores.device
        )[:, None].expand(-1, query_count)

    # This scalar read and all padding work are part of the measured selector.
    offsets = torch.arange(max(width, int(counts.max().item())), device=scores.device)
    positions = pointers[:-1, None] + offsets
    valid = offsets < counts[:, None]
    positions = positions.clamp_max(values.numel() - 1)
    padded = values[positions].masked_fill(~valid, -torch.inf)
    best, slots = padded.topk(width, dim=1)
    ids = scores.col_indices()[positions.gather(1, slots)]
    return fill_zero_scores(best, ids, best > 0)


SELECTORS = {
    "two_sort": sparse_topk,
    "dense_topk": dense_score_topk,
    "padded_row": padded_row_topk,
}


def compare_selectors(
    blocks: list[torch.Tensor], queries: torch.Tensor, cfg: dict
) -> dict:
    """Time selection on four paired, precomputed CSR batches for one block layout."""
    top_n = cfg["top_n"]
    batches = query_batches(queries, cfg["query_batch_size"], sparse_queries=True)
    samples = {name: [] for name in SELECTORS}
    lengths = []
    for batch_index in range(4):
        batch = next(batches)
        score_blocks = [score_block(block, batch) for block in blocks]
        lengths.extend(scores.crow_indices().diff().cpu().numpy() for scores in score_blocks)
        if batch_index == 0:
            for scores in score_blocks:
                dense = scores.to_dense().T
                expected = dense.topk(min(top_n, len(dense)), dim=0).values
                for selector in SELECTORS.values():
                    best, ids = selector(scores, top_n)
                    torch.testing.assert_close(best, expected)
                    torch.testing.assert_close(dense.gather(0, ids), expected)
                    if (ids.sort(dim=0).values.diff(dim=0) == 0).any():
                        raise AssertionError("Selector returned duplicate document IDs")
                del dense
        methods = list(SELECTORS.items())
        for round_index in range(7):
            # Rotate the order to distribute cache and clock effects.
            offset = (batch_index + round_index) % len(methods)
            for name, selector in methods[offset:] + methods[:offset]:
                sync(queries.device)
                start = time.perf_counter()
                for scores in score_blocks:
                    selector(scores, top_n)
                sync(queries.device)
                if round_index >= 2:
                    samples[name].append(1000 * (time.perf_counter() - start))
        del score_blocks, scores
    row_lengths = np.concatenate(lengths)
    return dict(
        corpus_blocks=len(blocks),
        query_batches=4,
        warmups_per_batch=2,
        timed_repeats_per_batch=5,
        stored_scores_per_row=dict(
            median=float(np.median(row_lengths)),
            p95=float(np.percentile(row_lengths, 95)),
            max=int(row_lengths.max()),
            fraction_at_most_top_n=float(np.mean(row_lengths <= top_n)),
        ),
        selectors={
            name: dict(mean_ms=float(np.mean(times)), p95_ms=float(np.percentile(times, 95)))
            for name, times in samples.items()
        },
    )


def search_topk(
    blocks: list[torch.Tensor],
    queries: torch.Tensor,
    top_n: int,
    score_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] | None = None,
    selector: ScoreSelector = sparse_topk,
    *,
    dense_query_major: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (scores, corpus row indices), each of shape [up to top_n, B]."""
    block_top_scores = []
    block_top_indices = []
    corpus_offset = 0
    for index, block in enumerate(blocks):
        if score_events is not None:
            start, end = score_events[index]
            start.record()
        scores = score_block(block, queries, dense_query_major)
        if score_events is not None:
            end.record()
        documents = scores.shape[1] if queries.layout == torch.sparse_csr else len(block)
        if queries.layout == torch.sparse_csr:
            top_scores, local_indices = selector(scores, top_n)
        elif dense_query_major:
            best, ids = scores.topk(min(top_n, documents), dim=1)
            top_scores, local_indices = best.T, ids.T
        else:
            # Both selectors return [min(top_n, C), B].
            top_scores, local_indices = scores.topk(min(top_n, documents), dim=0)
        del scores
        block_top_scores.append(top_scores)
        block_top_indices.append(local_indices + corpus_offset)
        corpus_offset += documents
    if len(block_top_scores) == 1:
        return block_top_scores[0], block_top_indices[0]

    # Each block contributes up to top_n rows, giving [total candidates, B].
    candidate_scores = torch.cat(block_top_scores)
    best_scores, candidate_indices = candidate_scores.topk(min(top_n, corpus_offset), dim=0)
    document_indices = torch.cat(block_top_indices).gather(0, candidate_indices)
    return best_scores, document_indices


def verify_sparse(
    blocks: list[torch.Tensor],
    queries: torch.Tensor,
    top_n: int,
    sparse_queries: bool = False,
    selector: ScoreSelector = sparse_topk,
) -> None:
    """Check sparse scores and selected IDs on a small multi-block sample, allowing ties."""
    small_blocks = []
    for block in blocks[:2]:
        # Read only the first CSR rows, even for a 1M-row search block.
        rows = min(64, len(block))
        pointers = block.crow_indices()[: rows + 1]
        nnz = int(pointers[-1].item())
        small_blocks.append(
            torch.sparse_csr_tensor(
                pointers, block.col_indices()[:nnz], block.values()[:nnz],
                size=(rows, block.shape[1]),
            )
        )
    # Add an all-zero query to exercise ties. Both score matrices are [sample docs, sample queries].
    sample_queries = torch.cat((queries[:4], torch.zeros_like(queries[:1])))
    dense_scores = torch.cat([block.to_dense() @ sample_queries.T for block in small_blocks])
    if sparse_queries:
        small_blocks = [block.transpose(0, 1).to_sparse_csr() for block in small_blocks]
        sample_queries = sample_queries.to_sparse_csr()
        try:
            sparse_scores = torch.cat([
                score_block(block, sample_queries).to_dense().T for block in small_blocks
            ])
        except RuntimeError as exc:
            raise RuntimeError(
                f"CSR x CSR preflight failed on {queries.device} with PyTorch {torch.__version__}"
            ) from exc
    else:
        sparse_scores = torch.cat([score_block(block, sample_queries) for block in small_blocks])
    torch.testing.assert_close(sparse_scores, dense_scores, atol=1e-6, rtol=1e-5)
    actual, document_indices = search_topk(small_blocks, sample_queries, top_n, selector=selector)
    expected = dense_scores.topk(min(top_n, len(dense_scores)), dim=0).values
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    # Compare scores at the returned indices, allowing different IDs at a tied cutoff.
    torch.testing.assert_close(
        dense_scores.gather(0, document_indices), expected, atol=1e-6, rtol=1e-5
    )
    if (document_indices.sort(dim=0).values.diff(dim=0) == 0).any():
        raise AssertionError("Sparse search returned duplicate document row IDs")


def query_batches(
    queries: torch.Tensor, size: int, sparse_queries: bool = False
) -> Iterator[torch.Tensor]:
    """Cycle through ordered full-size batches, wrapping deterministically at the end."""
    size = min(size, len(queries))
    offsets = torch.arange(size, device=queries.device)
    start = 0
    while True:
        batch = queries[(offsets + start) % len(queries)]
        yield batch.to_sparse_csr() if sparse_queries else batch
        start = (start + size) % len(queries)


def storage_bytes(tensor: torch.Tensor) -> int:
    """Count payload bytes, including CSR column indices and row pointers."""
    parts = (
        (tensor.values(), tensor.col_indices(), tensor.crow_indices())
        if tensor.layout == torch.sparse_csr
        else (tensor,)
    )
    return sum(part.numel() * part.element_size() for part in parts)


def search_cuda_memory(
    blocks: list[torch.Tensor], batch: torch.Tensor, top_n: int, selector: ScoreSelector,
    dense_query_major: bool = False,
) -> dict[str, int] | None:
    """Measure the PyTorch allocator peak for one search with vectors already on device."""
    device = batch.device
    if device.type != "cuda":
        return None
    sync(device)
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    search_topk(blocks, batch, top_n, selector=selector, dense_query_major=dense_query_major)
    sync(device)
    peak = torch.cuda.max_memory_allocated(device)
    return dict(
        allocated_before_bytes=before,
        peak_allocated_bytes=peak,
        extra_peak_bytes=peak - before,
    )


def benchmark(
    blocks: list[torch.Tensor],
    queries: torch.Tensor,
    cfg: dict,
    sparse_queries: bool = False,
    selector: ScoreSelector = sparse_topk,
) -> dict:
    """Measure synchronized search only, excluding input selection and preparation."""
    dense_query_major = cfg.get("dense_query_major", False) and blocks[0].layout == torch.strided
    batches = query_batches(queries, cfg["query_batch_size"], sparse_queries)
    for _ in range(cfg["search_warmup"]):
        search_topk(blocks, next(batches), cfg["top_n"], selector=selector,
                    dense_query_major=dense_query_major)
    probe = next(query_batches(queries, cfg["query_batch_size"], sparse_queries))
    cuda_memory = search_cuda_memory(blocks, probe, cfg["top_n"], selector, dense_query_major)
    logger.info("Warmed search VRAM preflight: %s", cuda_memory)
    del probe
    documents = sum(block.shape[1] if sparse_queries else len(block) for block in blocks)
    durations = []
    for _ in range(cfg["search_rounds"]):
        batch = next(batches)  # [B, F], already on the device.
        sync(queries.device)
        start = time.perf_counter()
        search_topk(blocks, batch, cfg["top_n"], selector=selector,
                    dense_query_major=dense_query_major)
        sync(queries.device)
        durations.append(time.perf_counter() - start)
    mean_ms = 1000 * float(np.mean(durations))
    operation = "dense_x_dense"
    if blocks[0].layout == torch.sparse_csr:
        operation = "sparse_x_sparse" if sparse_queries else "sparse_x_dense"
    return dict(
        ms_per_batch_mean=mean_ms,
        ms_per_batch_p95=1000 * float(np.percentile(durations, 95)),
        amortized_ms_per_query=mean_ms / len(batch),
        queries_per_second=len(batch) * len(durations) / sum(durations),
        query_batch_size=len(batch),
        queries=len(queries),
        documents=documents,
        corpus_blocks=len(blocks),
        corpus_bytes=sum(map(storage_bytes, blocks)),
        query_bytes=storage_bytes(queries),
        query_batch_bytes=storage_bytes(batch),
        cuda_memory=cuda_memory,
        top_n=min(cfg["top_n"], documents),
        kernel="torch.sparse.mm" if blocks[0].layout == torch.sparse_csr else "torch.matmul",
        scoring_operation=operation,
        score_layout="query_major" if sparse_queries or dense_query_major else "document_major",
        dtype=str(queries.dtype),
        device=str(queries.device),
    )


def profile_search_phases(
    blocks: list[torch.Tensor],
    queries: torch.Tensor,
    cfg: dict,
    sparse_queries: bool = False,
    selector: ScoreSelector = sparse_topk,
) -> dict:
    """Time scoring and the remaining search work in separate CUDA-instrumented rounds."""
    dense_query_major = cfg.get("dense_query_major", False) and blocks[0].layout == torch.strided
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in blocks
    ]
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for begin_score, end_score in events:
        begin_score.record()
        end_score.record()
    start.record()
    end.record()
    batches = query_batches(queries, cfg["query_batch_size"], sparse_queries)
    samples = []
    for _ in range(cfg["search_phase_rounds"]):
        batch = next(batches)
        sync(queries.device)
        start.record()
        search_topk(blocks, batch, cfg["top_n"], events, selector,
                    dense_query_major=dense_query_major)
        end.record()
        sync(queries.device)
        scoring = sum(first.elapsed_time(last) for first, last in events)
        samples.append((scoring, start.elapsed_time(end) - scoring))
    scoring, remaining = np.mean(samples, axis=0)
    result = dict(
        rounds=len(samples),
        scoring_ms_per_batch_mean=float(scoring),
        selection_and_other_ms_per_batch_mean=float(remaining),
    )
    if sparse_queries:
        # Count stored entries on the first batch, outside the phase timers.
        batch = next(query_batches(queries, cfg["query_batch_size"], sparse_queries))
        entries = sum(score_block(block, batch).values().numel() for block in blocks)
        result["stored_score_fraction_first_batch"] = entries / (
            len(batch) * sum(block.shape[1] for block in blocks)
        )
    return result


def profile_sparse(
    blocks: list[torch.Tensor],
    queries: torch.Tensor,
    cfg: dict,
    path: Path,
    sparse_queries: bool = False,
    selector: ScoreSelector = sparse_topk,
) -> list[str]:
    """Trace one sparse search outside the timing loop and record CUDA event names."""
    path.parent.mkdir(parents=True, exist_ok=True)
    batch = next(query_batches(queries, cfg["query_batch_size"], sparse_queries))
    sync(queries.device)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as trace:
        search_topk(blocks, batch, cfg["top_n"], selector=selector)
        sync(queries.device)
    trace.export_chrome_trace(str(path))
    return sorted({event.name for event in trace.events() if event.device_type.name == "CUDA"})


def verify_full_corpus(
    blocks: list[torch.Tensor],
    search_blocks: list[torch.Tensor],
    queries: torch.Tensor,
    top_n: int,
    sparse_queries: bool,
    selector: ScoreSelector,
    dense_query_major: bool,
) -> None:
    """Check returned scores and row IDs across the whole corpus on sampled queries."""
    offsets = torch.linspace(0, len(queries) - 1, min(4, len(queries)), device=queries.device)
    sample = queries[offsets.long()]
    batch = sample.to_sparse_csr() if sparse_queries else sample
    actual, ids = search_topk(search_blocks, batch, top_n, selector=selector,
                              dense_query_major=dense_query_major)
    # Reference scores are [documents, sampled queries], even for a 1M-row block.
    reference = torch.cat([score_block(block, sample) for block in blocks])
    expected = reference.topk(min(top_n, len(reference)), dim=0).values
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(reference.gather(0, ids), expected, atol=1e-6, rtol=1e-5)
    if (ids.sort(dim=0).values.diff(dim=0) == 0).any():
        raise AssertionError("Full-corpus search returned duplicate document row IDs")


def preflight_search(
    blocks: list[torch.Tensor],
    queries: torch.Tensor,
    cfg: dict,
    sparse_queries: bool,
    selector: ScoreSelector,
    measure_markers: bool,
) -> dict:
    """Probe real batch shapes, allocator peaks and optionally paired marker overhead."""
    device = queries.device
    dense_query_major = cfg.get("dense_query_major", False) and blocks[0].layout == torch.strided
    count = cfg["search_preflight_batches"]
    size = cfg["query_batch_size"]
    batch_offsets = torch.arange(size, device=device)
    probe_times, peaks = [], []
    marker_pairs = []
    for index in range(count):
        # Spread probes across the ordered query set and wrap the final batch.
        offset = index * len(queries) // count
        batch = queries[(batch_offsets + offset) % len(queries)]
        if sparse_queries:
            batch = batch.to_sparse_csr()
        sync(device)
        if queries.is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        search_topk(blocks, batch, cfg["top_n"], selector=selector,
                    dense_query_major=dense_query_major)
        sync(device)
        probe_times.append(1000 * (time.perf_counter() - start))
        if queries.is_cuda:
            peaks.append(torch.cuda.max_memory_allocated(device))
        if measure_markers and queries.is_cuda:
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in blocks]
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for first, last in [*events, (begin, end)]:
                first.record()
                last.record()
            sync(device)
            pair = {}
            for marked in (False, True) if index % 2 == 0 else (True, False):
                start = time.perf_counter()
                if marked:
                    begin.record()
                search_topk(blocks, batch, cfg["top_n"], events if marked else None,
                            selector, dense_query_major=dense_query_major)
                if marked:
                    end.record()
                sync(device)
                pair["with_markers_ms" if marked else "without_markers_ms"] = (
                    1000 * (time.perf_counter() - start)
                )
            marker_pairs.append(pair)
    return dict(
        query_batch_size=size,
        samples_ms_per_batch=probe_times,
        median_ms_per_batch=float(np.median(probe_times)),
        peak_allocated_bytes=max(peaks, default=None),
        marker_pairs=marker_pairs,
    )


def search_cases(cfg: dict) -> list[tuple[str, int | None]]:
    """Return the planned method/width pairs in execution order."""
    methods = cfg.get("search_methods", DEFAULT_SEARCH_METHODS)
    cases = [("qwen_dense", None)] if "qwen_dense" in methods else []
    return cases + [(method, k) for k in cfg["ks"] for method in methods if method != "qwen_dense"]


def search_resource_error(exc: RuntimeError) -> str | None:
    """Identify allocator and cuSPARSE resource failures, including wrapped errors."""
    cause: BaseException | None = exc
    while cause is not None:
        message = str(cause)
        if (
            isinstance(cause, torch.OutOfMemoryError)
            or "cuda out of memory" in message.lower()
            or "CUSPARSE_STATUS_INSUFFICIENT_RESOURCES" in message
            or "CUSPARSE_STATUS_ALLOC_FAILED" in message
            or ("insufficient resources" in message.lower() and "cusparseSpGEMM" in message)
        ):
            return message
        cause = cause.__cause__
    return None


def run_selector_experiment(
    blocks: list[torch.Tensor],
    queries: torch.Tensor,
    cfg: dict,
    out: Path,
) -> list[dict]:
    """Choose one selector across both layouts, then time both full searches."""
    if len(queries) < cfg["query_batch_size"]:
        raise ValueError("Selector comparison needs a full query batch")
    layouts = {
        "blocked": [block.transpose(0, 1).to_sparse_csr() for block in blocks],
        "single_block": [join_csr_rows(blocks).transpose(0, 1).to_sparse_csr()],
    }
    comparisons = {}
    for name, layout in layouts.items():
        comparisons[name] = compare_selectors(layout, queries, cfg)
        logger.info("Selector comparison %s: %s", name, comparisons[name])
    # Give both layouts equal weight, even if their absolute latencies differ.
    relative_times = {}
    for name in SELECTORS:
        ratios = []
        for comparison in comparisons.values():
            stats = comparison["selectors"]
            fastest = min(row["mean_ms"] for row in stats.values())
            ratios.append(stats[name]["mean_ms"] / fastest)
        relative_times[name] = float(np.mean(ratios))
    winner = min(relative_times, key=relative_times.__getitem__)
    write_json(out, dict(layouts=comparisons, selected=winner, relative_times=relative_times,
                         provenance=provenance(cfg)))
    logger.info("Selected %s for both full searches", winner)

    measurements = []
    for name, layout in layouts.items():
        result = benchmark(layout, queries, cfg, sparse_queries=True, selector=SELECTORS[winner])
        result.update(method=SPARSE_QUERY_METHOD, k=2, block_layout=name, selector=winner)
        if cfg.get("search_phase_rounds", 0) and queries.is_cuda:
            result["cuda_search_phases"] = profile_search_phases(
                layout, queries, cfg, sparse_queries=True, selector=SELECTORS[winner]
            )
        measurements.append(result)
        logger.info("%s with %s: %.3f ms/batch", name, winner, result["ms_per_batch_mean"])
    return measurements


@torch.inference_mode()
def run_search(
    cfg: dict,
    vectors: EmbeddingsByModelAndRole,
    device: torch.device,
    trace_path: Path,
    corpus_indices: np.ndarray | None = None,
    selector_results_path: Path | None = None,
    on_case_finished: Callable[[list[dict], dict | None], None] | None = None,
    preflight_only: bool = False,
) -> tuple[list[dict], dict | None]:
    """Prepare, verify, and time the configured search cases."""
    spec = cfg["csrv2"]
    sae = (
        SparseAutoEncoder.load(
            spec["model"],
            subfolder="3_SparseAutoEncoder",
            revision=spec["revision"],
        )
        .to(device=device, dtype=getattr(torch, cfg["dtype"]))
        .eval()
    )
    if any(k > min(cfg["embedding_dim"], sae.hidden_dim) for k in cfg["ks"]):
        raise ValueError("Every k must fit both the dense embedding and sparse feature space.")
    results, trace_info = [], None
    for method, k in search_cases(cfg):
        result = dict(method=method, k=k, stage="prepare_vectors")
        results.append(result)

        def checkpoint() -> None:
            """Persist the current case as soon as its headline timing is available."""
            if on_case_finished is not None:
                on_case_finished(results, trace_info)

        try:
            trace_info = run_search_case(
                cfg, vectors, device, trace_path, corpus_indices, selector_results_path,
                sae, result, trace_info, checkpoint, preflight_only,
            )
        except Exception as exc:
            if not cfg.get("search_preflight_batches"):
                raise
            resource_error = search_resource_error(exc) if isinstance(exc, RuntimeError) else None
            message = resource_error or str(exc)
            result["failure"] = dict(
                stage=result["stage"], error=message, recoverable=resource_error is not None,
            )
            logger.warning("%s k=%s failed during %s: %s", method, k, result["stage"], message)
            if resource_error is None:
                checkpoint()
                raise

        # Drop the exception traceback before releasing the failed case's cached memory.
        result.pop("stage")
        checkpoint()
        if "failure" in result and device.type == "cuda":
            torch.cuda.empty_cache()
        if cfg.get("compare_selectors"):
            return result["selector_measurements"], trace_info
    return results, trace_info


def run_search_case(
    cfg: dict,
    vectors: EmbeddingsByModelAndRole,
    device: torch.device,
    trace_path: Path,
    corpus_indices: np.ndarray | None,
    selector_results_path: Path | None,
    sae: SparseAutoEncoder,
    result: dict,
    trace_info: dict | None,
    checkpoint: Callable[[], None],
    preflight_only: bool,
) -> dict | None:
    """Run one case so its GPU tensors are released even when a stage fails."""
    setup_start = time.perf_counter()
    method, k = result["method"], result["k"]
    use_sae = method in ("csrv2", SPARSE_QUERY_METHOD)
    sparse_queries = method == SPARSE_QUERY_METHOD
    selector_name = cfg.get("sparse_query_selector", "two_sort")
    selector = SELECTORS[selector_name] if sparse_queries else sparse_topk
    name = "csrv2" if use_sae else "dense"
    queries, blocks = representation(
        vectors,
        name,
        k,
        sae if use_sae else None,
        cfg["corpus_block_size"],
        device,
        corpus_indices,
        sae_prepare_block_size=cfg.get("sae_prepare_block_size"),
    )
    documents = sum(len(block) for block in blocks)
    batch_size = min(len(queries), cfg["query_batch_size"])
    if cfg.get("repeat_corpus_to") is not None and documents != cfg["repeat_corpus_to"]:
        raise ValueError("Repeated search corpus has the wrong size")
    if len(blocks) != math.ceil(documents / cfg["corpus_block_size"]):
        raise ValueError("Prepared blocks do not match the configured search block size")
    if cfg.get("search_preflight_batches") and batch_size != cfg["query_batch_size"]:
        raise ValueError("The sweep requires a full query batch")
    logger.info(
        "%s k=%s: %s documents in %s blocks, %s queries per batch",
        method, k, documents, len(blocks), batch_size,
    )
    if use_sae:
        result["stage"] = "sample_correctness"
        verify_sparse(blocks, queries, cfg["top_n"], sparse_queries, selector)
    if cfg.get("compare_selectors"):
        if selector_results_path is None:
            raise ValueError("Selector comparison requires an output path")
        result["selector_measurements"] = run_selector_experiment(
            blocks, queries, cfg, selector_results_path
        )
        return None
    search_blocks = blocks
    if sparse_queries:
        result["stage"] = "transpose_corpus"
        search_blocks = [block.transpose(0, 1).to_sparse_csr() for block in blocks]
    if cfg.get("search_preflight_batches"):
        result["stage"] = "full_corpus_correctness"
        verify_full_corpus(
            blocks, search_blocks, queries, cfg["top_n"], sparse_queries, selector,
            cfg.get("dense_query_major", False) and not use_sae,
        )
        del blocks
        result["stage"] = "full_batch_preflight"
        measure_markers = (
            (sparse_queries or method == "mrl") and k == 2 and len(search_blocks) in (1, 62)
            and cfg.get("search_phase_rounds", 0) > 0
        )
        setup_seconds = time.perf_counter() - setup_start
        result["preflight"] = dict(
            corpus_blocks=len(search_blocks), documents=documents,
            setup_seconds=setup_seconds,
            **preflight_search(search_blocks, queries, cfg, sparse_queries, selector, measure_markers),
        )
        if preflight_only:
            return trace_info
    else:
        del blocks
    result["stage"] = "headline_timing"
    result.update(benchmark(search_blocks, queries, cfg, sparse_queries, selector))
    if sparse_queries:
        result["selector"] = selector_name
    if use_sae:
        result["corpus_nnz"] = sum(block.values().numel() for block in search_blocks)
    if cfg.get("checkpoint_search"):
        checkpoint()
    if cfg.get("search_phase_rounds", 0) and device.type == "cuda":
        result["stage"] = "phase_profiling"
        result["cuda_search_phases"] = profile_search_phases(
            search_blocks, queries, cfg, sparse_queries, selector
        )
    logger.info("%s k=%s: %.3f ms/batch", method, k, result["ms_per_batch_mean"])
    if use_sae and trace_info is None and cfg["profile_cuda"] and device.type == "cuda":
        result["stage"] = "cuda_trace"
        trace_info = dict(
            path=str(trace_path),
            cuda_events=profile_sparse(
                search_blocks,
                queries,
                cfg,
                trace_path,
                sparse_queries,
                selector,
            ),
        )
    return trace_info


if __name__ == "__main__":
    main()
