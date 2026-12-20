"""Recount SPLADE-v3 postings without loading the complete index into memory."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from ..performance.splade import prune
from .archive import digest


def frequencies(root: Path):
    """Return query and document counts by term at both reported caps."""
    directory = root / "E10/artifacts/msmarco_1m_spladev3_fp32"
    cfg = json.loads((directory / "metadata.json").read_bytes())["provenance"]["config"]
    counts = {k: {} for k in (2, 64)}
    for role, rows in (("query", 6980), ("document", 1000000)):
        totals = {k: np.zeros(cfg["embedding_dim"], dtype=np.int64) for k in counts}
        offset = 0
        for path in sorted((directory / role).glob("*.npz")):
            meta = json.loads(path.with_suffix(".json").read_bytes())
            if offset != meta["start"] or digest(path) != meta["sha256"]:
                raise ValueError(f"Bad shard or order: {path}")
            matrix = sparse.load_npz(path)
            for k, frequency in totals.items():
                ids = prune(matrix, k).indices
                frequency += np.bincount(ids, minlength=frequency.size)
            offset += matrix.shape[0]
        if offset != rows:
            raise ValueError(f"Expected {rows} {role} vectors, got {offset}")
        for k, frequency in totals.items():
            counts[k][role] = frequency.tolist()
    return counts
