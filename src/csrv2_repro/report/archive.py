"""Portable, deterministic measurement archive. No pickles, documents or weights."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

SCHEMA = "csrv2-measurements-v1"
BUDGETS = (2, 4, 8, 16, 32, 64)
MTEB = (2, 4, 16, 64, 2560)
FAMILIES = ("retrieval", "classification", "clustering", "sts", "pair_classification", "reranking")
SOURCES = {"MTEB": "transfer18", "MS MARCO": "rq2_das6"}
HEADS = {
    "linear_mrl": "Linear MRL",
    "csrv2_linear": "CSRv2-linear",
    "linear_splade": "SPLADE-linear",
}
SPARSE = ("csrv2_released", "csrv2_linear", "linear_splade")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, data: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"schema": SCHEMA, **data}, allow_nan=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    return digest(path)


def load(path: Path, expected: str | None = None) -> dict:
    """Verify before decoding. The published digest is independent of the file."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Supply --bundle or set CSRV2_BUNDLE (see README.md)."
        )
    if expected and digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    if data.get("schema") != SCHEMA:
        raise ValueError("Unsupported measurement archive")
    return data
