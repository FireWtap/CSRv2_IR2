"""Small exact retrieval experiments on an arbitrary collection and encoder.

The corpus and query matrices have shape (texts, dimensions). Text IDs may be
any strings. The numerical API works without loading a model or the MTEB suite.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np


def prefix(vectors: np.ndarray, width: int) -> np.ndarray:
    """Return a contiguous MRL prefix. Cosine normalization follows truncation."""
    if vectors.ndim != 2 or not 1 <= width <= vectors.shape[1]:
        raise ValueError(f"Invalid prefix width {width} for shape {vectors.shape}")
    return np.ascontiguousarray(vectors[:, :width])


def _normalize(vectors):
    x = np.asarray(vectors, dtype=np.float32)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected finite, two-dimensional embeddings")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def rank(queries: np.ndarray, documents: np.ndarray, *, top_n=10, block_size=8192):
    """Return corpus row indices in descending cosine order, ties by input order.

    Process one document block at a time. Peak score storage is proportional
    to the query batch size times (block_size + top_n), independent of corpus size.
    """
    if top_n < 1 or block_size < 1 or not len(documents):
        raise ValueError("Use positive limits and a non-empty corpus")
    q = _normalize(queries)
    scores = np.empty((len(q), 0), dtype=np.float32)
    ids = np.empty((len(q), 0), dtype=np.int64)
    for start in range(0, len(documents), block_size):
        block = _normalize(documents[start : start + block_size])
        if q.shape[1] != block.shape[1]:
            raise ValueError("Query and document dimensions must match")
        current = q @ block.T
        scores = np.concatenate([scores, current], axis=1)
        indices = np.broadcast_to(np.arange(start, start + len(block)), current.shape)
        ids = np.concatenate([ids, indices], axis=1)
        order = np.argsort(-scores, axis=1, kind="stable")[:, :top_n]
        scores = np.take_along_axis(scores, order, axis=1)
        ids = np.take_along_axis(ids, order, axis=1)
    return ids


def retrieve(
    queries: Mapping[str, str],
    documents: Mapping[str, str],
    encode: Callable[[list[str]], np.ndarray],
    *,
    width=None,
    top_n=10,
    encode_queries: Callable[[list[str]], np.ndarray] | None = None,
):
    """Retrieve document IDs. Supply encode_queries for asymmetric instructions."""
    if not queries or not documents:
        raise ValueError("Supply both queries and documents")
    q = np.asarray((encode_queries or encode)(list(queries.values())))
    d = np.asarray(encode(list(documents.values())))
    if len(q) != len(queries) or len(d) != len(documents):
        raise ValueError("Encoder must return one row per text")
    if width is not None:
        q, d = prefix(q, width), prefix(d, width)
    ids = list(documents)
    return {
        qid: [ids[i] for i in row]
        for qid, row in zip(queries, rank(q, d, top_n=top_n), strict=True)
    }


def demo():
    """Run the same ranking API with a local TF-IDF encoder. No network or GPU."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    documents = {
        "d1": "copper wire conducts electricity",
        "d2": "yellow flowers attract bees",
        "d3": "bees collect pollen from flowers",
        "d4": "a copper pot conducts heat",
    }
    queries = {"q1": "flowers pollen", "q2": "copper wire"}
    model = TfidfVectorizer().fit(documents.values())

    def encode(texts):
        return model.transform(texts).toarray()

    return retrieve(queries, documents, encode, top_n=2)
