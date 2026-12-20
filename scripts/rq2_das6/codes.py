"""Read the verified, immutable FP32 output of the canonical evaluation."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse


def load_codes(cfg, k):
    rep = cfg["representation"]
    folder = Path(cfg["codes_dir"]) / str(k)
    receipt = json.loads((folder / "identity.json").read_text())
    head = receipt["head"]
    if (
        head["name"],
        head["epoch"],
        head["inference_sha256"],
        receipt["manifest"],
        receipt["k"],
    ) != (rep, cfg["linear"]["epoch"], cfg["linear"]["sha256"], cfg["manifest_sha256"], k):
        raise ValueError(f"Unexpected checkpoint, budget or corpus in {folder}")
    arrays = []
    for role, count in (("query", 6980), ("document", 1000000)):
        dense = rep == "linear_mrl"
        path = folder / (role + (".npy" if dense else ".npz"))
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["files"][path.name]:
                raise ValueError(f"Changed vectors {path}")
        a = np.load(path, allow_pickle=False) if dense else sparse.load_npz(path)
        if a.dtype != np.float32 or a.shape != (count, k if dense else cfg["linear"]["hidden_dim"]):
            raise ValueError(f"Unexpected dtype or shape in {path}")
        if not dense and (
            not a.has_canonical_format or np.diff(a.indptr).max() > k or (a.data < 0).any()
        ):
            raise ValueError(f"Invalid sparse codes in {path}")
        arrays.append(a)
    return *arrays, receipt


def prepared(cfg, k, device, meta):
    import torch

    q, d, receipt = load_codes(cfg, k)
    if meta != receipt["head"]:
        raise ValueError("Head metadata differs from quality evaluation")
    if sparse.issparse(d):
        q = q.toarray()
        docs = torch.sparse_csr_tensor(
            torch.from_numpy(d.indptr.astype(np.int64)),
            torch.from_numpy(d.indices.astype(np.int64)),
            torch.from_numpy(d.data),
            size=d.shape,
            device=device,
        )
    else:
        docs = torch.from_numpy(d).to(device)
    return torch.from_numpy(q).to(device), [docs], receipt["files"], meta
