"""Ordered text/vector artifacts and compatible access to existing E1/E6b caches.

Q/N count queries/documents; D is backbone width; H is SAE width.
Artifacts preserve role/task/id identity independently of a benchmark run name.
"""

from __future__ import annotations
import hashlib
import json
import logging
import os
from pathlib import Path
from collections import defaultdict
from collections.abc import Iterator
import numpy as np
import torch
from torch.nn import functional as F
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder
from csrv2_repro.common import RESULTS as RESULTS, load_config as load_config
from csrv2_repro.common import provenance as provenance, upstream_prompts
from csrv2_repro.common import write_json as write_json
from csrv2_repro.encoders import embedding_cache_path

logger = logging.getLogger(__name__)
ROLES = ("query", "document")
MODELS = ("dense", "csrv2")
TextRow = dict[str, str]
EmbeddingsByModelAndRole = dict[tuple[str, str], np.ndarray]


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
        if (
            "manifest_sha256" in cfg
            and digest(path_value(cfg["manifest"])) != cfg["manifest_sha256"]
        ):
            raise ValueError("Manifest checksum differs from the configured frozen dataset")
        with path_value(cfg["manifest"]).open(encoding="utf-8") as stream:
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
    cfg: dict,
    rows: list[TextRow],
    prompts: dict[str, str],
    root: Path,
    models: tuple[str, ...] = MODELS,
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
            if f"{role}_prompt" in cfg:
                prompt = cfg[f"{role}_prompt"] or None
            else:
                prompt = prompts[task] if cfg["prompt_mode"] == "both" or role == "query" else None
            chunk_size = len(texts) if role == "query" else cfg["cache_corpus_chunk_size"]
            for start in range(0, len(texts), chunk_size):
                end = start + chunk_size
                selected = (source_indices >= start) & (source_indices < end)
                if not selected.any():
                    continue
                for name in models:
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
                        (name, role),
                        path,
                        chunk,
                        source_indices[selected] - start,
                        target_indices[selected],
                    )


def load_cached(
    cfg: dict,
    rows: list[TextRow],
    prompts: dict[str, str],
    root: Path,
    models: tuple[str, ...] = MODELS,
) -> tuple[EmbeddingsByModelAndRole, list[str]]:
    """Gather the requested cache rows into four matrices in manifest order."""
    vectors = {}
    for role in ROLES:
        count = sum(row["role"] == role for row in rows)
        for name in models:
            vectors[name, role] = np.empty((count, cfg["embedding_dim"]), dtype=np.float32)
    paths = []
    for key, path, chunk, source_indices, target_indices in cached_chunks(
        cfg, rows, prompts, root, models
    ):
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
    if not bool(torch.isfinite(vectors).all()):
        raise ValueError("Non-finite values in prepared embeddings")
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
    prepare_size = sae_prepare_block_size or block_size
    queries = torch.cat(
        [
            prepare_vectors(vectors[name, "query"][start : start + prepare_size], device, k, sae)
            for start in range(0, len(vectors[name, "query"]), prepare_size)
        ]
    )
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


def digest(path: Path) -> str:
    """Hash file content without reading the entire file into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def path_value(value: str) -> Path:
    """Expand user/environment paths, rejecting unresolved cluster variables."""
    expanded = os.path.expandvars(os.path.expanduser(value))
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in {value}")
    return Path(expanded)


def prompt_for(cfg: dict, task: str, role: str) -> str | None:
    """Use explicit role instructions for new datasets or the legacy MTEB protocol."""
    if f"{role}_prompt" in cfg:
        return cfg[f"{role}_prompt"] or None
    if cfg["prompt_mode"] == "none" or (cfg["prompt_mode"] == "query" and role == "document"):
        return None
    # Original corpus labels can differ from the installed MTEB task names.
    return upstream_prompts()[cfg.get("prompt_tasks", {}).get(task, task)]


def prompts_for(cfg: dict, rows: list[TextRow]) -> dict[str, str]:
    """Resolve the legacy query prompt table, including explicit new-dataset prompts."""
    return {task: prompt_for(cfg, task, "query") or "" for task in {r["task"] for r in rows}}


def corpus_indices(cfg: dict, rows: list[TextRow]) -> np.ndarray | None:
    """Preserve the original balanced-repeat/shuffle policy; never repeat queries."""
    count = sum(row["role"] == "document" for row in rows)
    target = cfg.get("repeat_corpus_to")
    if target is None:
        return None
    if type(target) is not int or target < count:
        raise ValueError("repeat_corpus_to must be an integer at least as large as the corpus")
    rng = np.random.default_rng(cfg["corpus_seed"])
    indices = np.resize(rng.permutation(count), target)
    rng.shuffle(indices)
    return indices


def artifact_settings(cfg: dict, rows: list[TextRow]) -> dict:
    """Identify encoded values by input content and model protocol, excluding run names."""
    models = cfg.get("encoding_models", list(MODELS))
    identity = hashlib.sha256()
    for row in rows:
        identity.update(json.dumps(row, ensure_ascii=False, sort_keys=True).encode())
        identity.update(b"\n")
    return dict(
        schema_version=1,
        inputs_sha256=identity.hexdigest(),
        models={name: cfg[name] for name in models},
        dtype=cfg["dtype"],
        max_seq_length=cfg["max_seq_length"],
        padding_side=cfg["padding_side"],
        embedding_dim=cfg["embedding_dim"],
        prompts={
            f"{task}/{role}": prompt_for(cfg, task, role)
            for task in sorted({r["task"] for r in rows})
            for role in ROLES
        },
        # A released PEFT adapter does not pin its own base; record our explicit base.
        adapter_base=cfg["dense"] if "csrv2" in models else None,
        # Optional settings leave historical artifacts readable, but new choices cannot alias them.
        **{key: cfg[key] for key in ("merge_lora", "encoding_order") if key in cfg},
    )


def load_vectors(
    cfg: dict,
    rows: list[TextRow],
    models: tuple[str, ...] = MODELS,
) -> tuple[EmbeddingsByModelAndRole, list[str]]:
    """Load only required models from legacy caches or an independent encoded artifact."""
    if cfg["embedding_source"] == "cache":
        return load_cached(cfg, rows, prompts_for(cfg, rows), path_value(cfg["cache_root"]), models)
    if cfg["embedding_source"] != "encoded":
        raise ValueError("embedding_source must be cache or encoded")
    root = path_value(cfg["artifact_dir"])
    metadata = json.loads((root / "metadata.json").read_text())
    if not metadata.get("complete"):
        raise ValueError(f"Encoding artifact is incomplete: {root}")
    # Compare requested value settings; benchmark names and block sizes are irrelevant.
    expected = artifact_settings(
        {**cfg, "encoding_models": list(metadata["settings"]["models"])}, rows
    )
    if metadata["settings"] != expected:
        raise ValueError(f"Encoding settings/input identity differ: {root}")
    if digest(root / "manifest.jsonl") != metadata["manifest_sha256"]:
        raise ValueError("Encoded manifest was changed")
    result, paths = {}, []
    for name in models:
        for role in ROLES:
            entry = metadata["arrays"][f"{name}/{role}"]
            path = root / entry["file"]
            if digest(path) != entry["sha256"]:
                raise ValueError(f"Encoded array was changed: {path}")
            result[name, role] = read_vectors(
                path, sum(r["role"] == role for r in rows), cfg["embedding_dim"]
            )
            paths.append(str(path))
    return result, paths
