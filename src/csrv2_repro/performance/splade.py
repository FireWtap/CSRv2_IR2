"""Read complete SPLADE CSR artifacts and derive faithful TopK dot-product representations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from . import data
from .splade_encoding import checked_csr


def prune(matrix: sparse.csr_matrix, k: int | None) -> sparse.csr_matrix:
    """Keep largest positive weights per row; ties favor lower feature IDs, without normalization."""
    if k is None:
        return matrix
    if type(k) is not int or k <= 0:
        raise ValueError("TopK must be a positive integer or None")
    counts = np.minimum(np.diff(matrix.indptr), k)
    pointers = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    ids = np.empty(int(pointers[-1]), dtype=np.int32)
    weights = np.empty(len(ids), dtype=np.float32)
    for row in range(matrix.shape[0]):
        begin, end = matrix.indptr[row : row + 2]
        columns, values = matrix.indices[begin:end], matrix.data[begin:end]
        if end - begin > k:
            selected = np.lexsort((columns, -values))[:k]
            selected.sort()  # Original CSR columns are sorted; retain canonical storage.
            columns, values = columns[selected], values[selected]
        target = slice(pointers[row], pointers[row + 1])
        ids[target], weights[target] = columns, values
    return sparse.csr_matrix((weights, ids, pointers), shape=matrix.shape)


def load_role(root: Path, role: str, ids: list[str], width: int, expected: dict) -> tuple:
    """Validate every committed shard's hash, IDs, count and sparse payload before assembly."""
    matrices, paths, offset, nonzeros = [], [], 0, 0
    metadata_paths = sorted((root / role).glob("*.json"))
    if len(metadata_paths) != expected["shards"]:
        raise ValueError(f"Missing or extra {role} shards")
    for meta in metadata_paths:
        record = json.loads(meta.read_text())
        path = meta.with_suffix(".npz")
        count = record["rows"]
        if (
            record["start"] != offset
            or record["file"] != path.name
            or record["ids"] != ids[offset : offset + count]
            or record["sha256"] != data.digest(path)
        ):
            raise ValueError(f"SPLADE shard identity differs: {meta}")
        matrix = sparse.load_npz(path)
        checked_csr(matrix, count, width)
        if matrix.nnz != record["nnz"]:
            raise ValueError(f"SPLADE shard nnz differs: {meta}")
        offset += count
        nonzeros += matrix.nnz
        matrices.append(matrix)
        paths.extend((str(meta), str(path)))
    if offset != len(ids) or offset != expected["rows"] or nonzeros != expected["nnz"]:
        raise ValueError(f"SPLADE {role} total differs")
    return sparse.vstack(matrices, format="csr"), paths


def load_vectors(cfg: dict, rows: list[dict], k: int | None) -> tuple:
    """Validate ordered artifacts and return CPU CSR roles with original, unnormalized weights."""
    root = data.path_value(cfg["artifact_dir"])
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    source = metadata["provenance"]["config"]
    if metadata["status"] != "complete":
        raise ValueError("SPLADE encoding is incomplete")
    if (
        source["model"] != cfg["splade"]["model"]
        or source["revision"] != cfg["splade"]["revision"]
        or source["dtype"] != cfg["dtype"]
        or source["embedding_dim"] != cfg["embedding_dim"]
        or source["max_seq_length"] != cfg["max_seq_length"]
        or source["manifest_sha256"] != cfg["manifest_sha256"]
        or data.digest(root / "manifest.jsonl") != cfg["manifest_sha256"]
    ):
        raise ValueError("SPLADE checkpoint, precision, token limit or manifest differs")
    vectors, paths, stats = {}, [str(metadata_path)], {}
    for role in data.ROLES:
        ids = [row["id"] for row in rows if row["role"] == role]
        matrix, sources = load_role(root, role, ids, cfg["embedding_dim"], metadata["roles"][role])
        paths.extend(sources)
        matrix = prune(matrix, k)
        checked_csr(matrix, len(ids), cfg["embedding_dim"])
        counts = np.diff(matrix.indptr)
        stats[role] = dict(
            rows=len(ids),
            nnz=int(matrix.nnz),
            mean_nnz=float(counts.mean()),
            max_nnz=int(counts.max()),
            zero_rows=int((counts == 0).sum()),
        )
        vectors[role] = matrix
    return vectors, paths, stats


def representation(
    cfg: dict,
    rows: list[dict],
    k: int | None,
    device: torch.device,
    block_size: int | None = None,
) -> tuple:
    """Return raw dot-product query [Q,H] and document CSR [N,H] vectors, never dense corpus."""
    matrices, paths, stats = load_vectors(cfg, rows, k)
    vectors = {}
    for role, matrix in matrices.items():
        if role == "query":
            vectors[role] = torch.from_numpy(matrix.toarray()).to(device)
        else:
            blocks = []
            size = block_size or matrix.shape[0]
            for start in range(0, matrix.shape[0], size):
                # Preserve manifest order and original vocabulary; only storage is split.
                block = matrix[start : start + size]
                blocks.append(
                    torch.sparse_csr_tensor(
                        torch.from_numpy(block.indptr.astype(np.int32)),
                        torch.from_numpy(block.indices.astype(np.int32)),
                        torch.from_numpy(block.data),
                        size=block.shape,
                        device=device,
                    )
                )
            vectors[role] = blocks
    return vectors["query"], vectors["document"], paths, stats
