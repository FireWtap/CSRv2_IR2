"""Pinned FlashRetrieve adapter for complete top-10 search, never scoring-only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy import sparse

REVISION = "09c57dbaf3277adbf543a9d6883993f1b75d551e"


def source_info() -> dict:
    """Verify installed upstream source bytes without importing its GPU runtime."""
    import flash_retr

    root = Path(flash_retr.__file__).parent
    receipt = json.loads(Path(__file__).with_name("SOURCE.json").read_text())
    for name, expected in receipt["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"FlashRetrieve source differs from pinned revision: {name}")
    return receipt


def checked_csr(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    """Validate nonnegative FP32 features and reject unsupported FP16 overflows."""
    if not sparse.isspmatrix_csr(matrix) or matrix.dtype != np.float32:
        raise ValueError("Expected a float32 SciPy CSR matrix")
    if not matrix.has_canonical_format:
        raise ValueError("CSR columns must be sorted and unique in each row")
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("FlashRetrieve requires finite nonnegative weights")
    if (matrix.data > np.finfo(np.float16).max).any():
        raise ValueError("Weights overflow FlashRetrieve's FP16 document storage")
    return matrix


def stored_vectors(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    """Round document weights to upstream FP16 storage without renormalizing."""
    result = checked_csr(matrix).copy()
    result.data = result.data.astype(np.float16).astype(np.float32)
    result.eliminate_zeros()
    return result


def matrix_digest(matrix: sparse.csr_matrix) -> str:
    """Fingerprint shape and ordered sparse payload for safe index reuse."""
    digest = hashlib.sha256(str(matrix.shape).encode())
    for array in (matrix.indptr.astype(np.int64), matrix.indices.astype(np.int32), matrix.data):
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def files_digest(path: Path) -> dict[str, str]:
    """Hash index files in bounded chunks, including derived lookup/bound files."""
    result = {}
    for file in sorted(path.rglob("*")):
        if file.is_file():
            with file.open("rb") as stream:
                result[str(file.relative_to(path))] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return result


def build_index(documents: sparse.csr_matrix, path: Path):
    """Build/reuse one document-only index; preserve original row IDs through reordering."""
    from flash_retr import FlashIndex
    from flash_retr.tiled import TiledWriter, read_meta

    checked_csr(documents)
    identity = dict(revision=REVISION, documents_sha256=matrix_digest(documents))
    receipt = path.with_suffix(".identity.json")
    if path.exists():
        saved = json.loads(receipt.read_text())
        if saved["identity"] != identity or saved["files"] != files_digest(path):
            raise ValueError(f"Existing FlashRetrieve index identity differs: {path}")
    else:
        # Official bulk writer avoids constructing one Python dictionary per document.
        with TiledWriter(path) as writer:
            feature_ids = writer.add_tokens(range(documents.shape[1]))
            for start in range(0, documents.shape[0], 65536):
                chunk = documents[start : start + 65536]
                writer.add_csr(
                    range(start, start + chunk.shape[0]),
                    chunk.indptr,
                    feature_ids[chunk.indices],
                    chunk.data,
                )
        receipt.write_text(json.dumps(dict(identity=identity, files=files_digest(path)), indent=2))
    if int(read_meta(path)["num_docs"]) != documents.shape[0]:
        raise ValueError("FlashRetrieve index row count differs")
    return FlashIndex(path)


def query_rows(queries: sparse.csr_matrix) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expose sparse query rows [feature IDs, FP32 weights], without additional truncation."""
    checked_csr(queries)
    if np.diff(queries.indptr).max(initial=0) > 256:
        raise ValueError("FlashRetrieve supports at most 256 query features; refusing truncation")
    return [
        (queries.indices[a:b], queries.data[a:b])
        for a, b in zip(queries.indptr[:-1], queries.indptr[1:])
    ]


def seal_index(path: Path) -> None:
    """Include upstream's derived lookup/bound files in the reusable index receipt."""
    receipt = path.with_suffix(".identity.json")
    saved = json.loads(receipt.read_text())
    saved["files"] = files_digest(path)
    receipt.write_text(json.dumps(saved, indent=2))


def fill_zeros(ids: np.ndarray, scores: np.ndarray, count: int, top_n: int) -> tuple:
    """Complete short positive-match rankings with distinct zero-score original IDs."""
    ids, scores = np.asarray(ids), np.asarray(scores, dtype=np.float32)
    width = min(count, top_n)
    # Native rows are already sorted. Avoid adding per-result validation/sorting
    # to every timed query when the engine returned a full positive top-k.
    if len(ids) == width and scores[-1] > 0:
        return ids, scores
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Invalid upstream scores")
    keep = scores > 0
    ids, scores = ids[keep], scores[keep]
    if len(ids) > width or len(np.unique(ids)) != len(ids):
        raise ValueError("Invalid upstream top-k IDs")
    if ((ids < 0) | (ids >= count)).any() or not np.isfinite(scores).all():
        raise ValueError("Invalid upstream top-k scores/IDs")
    # Fewer than K positives means every positive match was returned. Unreturned IDs score zero.
    if len(ids) < width:
        fillers = np.setdiff1d(np.arange(width), ids, assume_unique=True)[: width - len(ids)]
        ids = np.concatenate((ids, fillers))
        scores = np.concatenate((scores, np.zeros(len(fillers), dtype=np.float32)))
    return ids, scores


class Search:
    """One whole-corpus CUDA engine with native internal tiles and no external shard merge."""

    def __init__(self, index, features: int, batch_size: int, top_n: int, algorithm: str):
        """Load document-only state and force all postings onto a single GPU."""
        self.engine = index.retriever(
            num_results=top_n,
            algorithm=algorithm,
            implementation="cuda",
            device=0,
            max_batch=batch_size,
            enable_host_postings=False,
        )
        self.feature_ids = self.engine.tok2id.ids([str(i) for i in range(features)])
        self.top_n = top_n
        import torch

        # Native batch512/top10 writes device output, then copies it to the host.
        # Alias that original device buffer: no copied scores or patched kernel.
        if self.engine._cuda.zero_copy_out:
            raise RuntimeError("The staged benchmark requires native device output")
        self.device_out = torch.as_tensor(self.engine.out.view(np.int32), device="cuda")
        if self.device_out.data_ptr() != self.engine.out.ptr:
            raise RuntimeError("FlashRetrieve output alias unexpectedly copied memory")
        self.device_out = self.device_out.reshape(batch_size, 2 * top_n + 1)

    def map_queries(self, rows: list[tuple[np.ndarray, np.ndarray]]) -> list:
        """Convert feature IDs/weights only; never inspect document matches or scores."""
        mapped = []
        for ids, weights in rows:
            tokens = self.feature_ids[ids]
            live = tokens >= 0
            mapped.append((tokens[live].astype(np.uint32), weights[live]))
        return mapped

    def pack(self, rows: list[tuple[np.ndarray, np.ndarray]]) -> tuple[int, int]:
        """Fill the native pinned query buffer; native GPU transfers remain in launch."""
        return self.engine._pack(self.map_queries(rows))

    def launch(self, batch: int, nonzeros: int) -> None:
        """Queue the unchanged native pruning/scoring/top10 graph asynchronously."""
        self.engine._cuda.launch(batch, nonzeros)

    def device_results(self, batch: int):
        """Finish exact [B,10] scores/IDs on the current upstream CUDA stream."""
        return complete_topk(self.device_out[:batch], self.engine.num_docs, self.top_n)

    def wait(self) -> None:
        """Wait for the native graph and completion operations on the same stream."""
        self.engine._cuda.wait()

    def collect(self, result) -> list[tuple]:
        """Copy the already complete GPU rankings to CPU in two bulk transfers."""
        scores, ids = result
        scores, ids = scores.cpu().numpy(), ids.cpu().numpy()
        return list(zip(ids, scores))

    def __call__(self, rows: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple]:
        """Timeable call: map/pack queries, transfer, retrieve, collect and fill zero ties."""
        return [
            fill_zeros(ids, scores, self.engine.num_docs, self.top_n)
            for ids, scores in self.engine.search_ids_batch(self.map_queries(rows))
        ]


def complete_topk(raw, documents: int, top_n: int):
    """Turn native positive-only rows into exact GPU top-k, including distinct zero ties."""
    import torch

    width = min(documents, top_n)
    # Native [B,2*K+1] words: score bits, original document IDs, positive count.
    scores = raw[:, :width].view(torch.float32)
    ids = raw[:, top_n : top_n + width].to(torch.int64)
    positions = torch.arange(width, device=raw.device).expand_as(ids)
    live = (positions < raw[:, 2 * top_n : 2 * top_n + 1]) & (scores > 0)
    positives = live.sum(dim=1, keepdim=True)
    # If fewer than K matches exist, unreturned IDs score zero. Among the first
    # K corpus IDs there are always enough distinct IDs outside the positives.
    used = ((positions[:, :, None] == ids[:, None, :]) & live[:, None, :]).any(dim=2)
    fillers = positions.masked_fill(used, documents).sort(dim=1).values
    fill_positions = (positions - positives).clamp(min=0, max=width - 1)
    result_ids = torch.where(live, ids, fillers.gather(1, fill_positions))
    result_scores = torch.where(live, scores, 0.0)
    return result_scores, result_ids


def verify(
    documents: sparse.csr_matrix, queries: sparse.csr_matrix, actual: list, top_n: int
) -> dict:
    """Compare complete rankings and returned-ID scores to independent exhaustive FP32 dots."""
    reference = (queries @ documents.T).toarray()  # [small probe Q, N], not [N,H].
    expected = np.sort(reference, axis=1)[:, -min(top_n, documents.shape[0]) :][:, ::-1]
    error = 0.0
    for row, ((ids, scores), best) in enumerate(zip(actual, expected, strict=True)):
        if len(ids) != len(best) or len(np.unique(ids)) != len(ids):
            raise AssertionError("Missing or repeated top-k document IDs")
        if ((ids < 0) | (ids >= documents.shape[0])).any():
            raise AssertionError("Top-k document ID outside the original corpus")
        np.testing.assert_allclose(scores, best, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(scores, reference[row, ids], atol=2e-5, rtol=2e-5)
        error = max(error, float(np.max(np.abs(scores - reference[row, ids]), initial=0)))
    return dict(
        passed=True, queries=len(actual), documents=documents.shape[0], max_score_error=error
    )


def verify_returned(documents: sparse.csr_matrix, queries: sparse.csr_matrix, actual: list) -> dict:
    """Check every query's returned scores independently, without a dense [B,N] reference."""
    if queries.shape[0] != len(actual):
        raise AssertionError("Returned query count differs")
    for row, (ids, scores) in enumerate(actual):
        if len(set(ids)) != len(ids) or ((ids < 0) | (ids >= documents.shape[0])).any():
            raise AssertionError("Invalid original document IDs")
        dots = np.asarray(documents[ids].multiply(queries.getrow(row)).sum(axis=1)).ravel()
        np.testing.assert_allclose(scores, dots, atol=2e-5, rtol=2e-5)
    return dict(passed=True, queries=len(actual), scope="Returned-ID dots, not exhaustive ranking")


def batches(rows: list, size: int, rounds: int, offset: int = 0) -> Iterator[list]:
    """Use the existing deterministic wrapped query order at every sparsity level."""
    for step in range(rounds):
        start = (offset + step) * size
        yield [rows[i % len(rows)] for i in range(start, start + size)]
