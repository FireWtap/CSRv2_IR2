"""Location overrides shared by local experiments and cluster entry points."""

from __future__ import annotations

import os
from pathlib import Path


def scratch_root() -> Path:
    """Match the encoder cache default unless a cluster filesystem is selected."""
    default = Path(__file__).resolve().parents[2] / "outputs"
    return Path(os.environ.get("SCRATCH_ROOT", default)).expanduser().resolve()


def das6_root() -> Path:
    """Return a path on the remote host. Do not resolve it on the staging host."""
    if not os.environ.get("DAS6_ROOT"):
        raise ValueError("Set DAS6_ROOT to your absolute DAS-6 scratch path")
    path = Path(os.environ["DAS6_ROOT"])
    if not path.is_absolute():
        raise ValueError("DAS6_ROOT must be absolute")
    return path


def resolve_paths(config: dict) -> dict:
    """Expand only the supported path prefix, including paths in arrays of tables."""
    token = "${SCRATCH_ROOT}"
    root = str(scratch_root())

    def resolve(value):
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, str) and (value == token or value.startswith(token + "/")):
            return root + value[len(token) :]
        return value

    return resolve(config)
