"""Merge FP32 shards in manifest order and split the MS MARCO training queries.

Reserve 5,000 judged training queries for validation. Exclude all known
dev.small and train positives from the additional background pool.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_ids(inputs_dir: Path) -> tuple[list[str], list[str]]:
    q_ids, d_ids = [], []
    for name in ("manifest_0.jsonl", "manifest_1.jsonl"):
        with (inputs_dir / name).open() as f:
            for line in f:
                row = json.loads(line)
                if row["role"] == "query":
                    q_ids.append(row["id"])
                elif row["role"] == "document":
                    d_ids.append(row["id"])
    return q_ids, d_ids


def merge_shards(
    shards_dir: Path, num_shards: int, kind: str, expected_n: int, out_path: Path
) -> None:
    if out_path.exists():
        arr = np.load(out_path, mmap_mode="r")
        if arr.shape == (expected_n, 2560) and arr.dtype == np.float32:
            print(f"Already merged: {out_path} {arr.shape}", flush=True)
            return
    tmp = out_path.with_suffix(".tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(expected_n, 2560))
    offset = 0
    max_norm_err = 0.0
    for s in range(num_shards):
        role = "document" if kind == "doc" else kind
        p = shards_dir / str(s) / f"dense_{role}.npy"
        if not p.exists():
            raise FileNotFoundError(f"Missing shard: {p}")
        part = np.load(p, mmap_mode="r")
        if part.dtype != np.float32 or part.ndim != 2 or part.shape[1] != 2560:
            raise ValueError(f"Bad shard shape/dtype: {p} {part.shape} {part.dtype}")
        for start in range(0, len(part), 4096):
            block = part[start : start + 4096]
            if not np.isfinite(block).all():
                raise ValueError(f"Non-finite values in {p}")
            norms = np.linalg.norm(block, axis=1)
            max_norm_err = max(max_norm_err, float(np.max(np.abs(norms - 1.0))))
            mm[offset + start : offset + start + len(block)] = block
        offset += len(part)
    if offset != expected_n:
        raise ValueError(f"Expected {expected_n} rows for {kind}, got {offset}")
    mm.flush()
    del mm
    tmp.replace(out_path)
    print(
        f"Merged {out_path}: ({expected_n}, 2560) float32 | max|norm-1|={max_norm_err:.3e}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--bg-inputs", type=Path, required=True)
    ap.add_argument("--bg-docs", type=Path, required=True)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--val-queries", type=int, default=5000)
    ap.add_argument("--val-bg-docs", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base = Path(args.base_dir)
    inputs_dir = base / "inputs"
    emb_dir = base / "embeddings"
    shards_dir = emb_dir / "shards"
    split_dir = base / "split"
    split_dir.mkdir(parents=True, exist_ok=True)

    q_ids, d_ids = load_ids(inputs_dir)
    print(f"Canonical IDs: {len(q_ids)} queries, {len(d_ids)} positive docs", flush=True)

    merge_shards(
        shards_dir, args.num_shards, "query", len(q_ids), emb_dir / "train_judged_query.npy"
    )
    merge_shards(shards_dir, args.num_shards, "doc", len(d_ids), emb_dir / "train_judged_doc.npy")

    # Map IDs -> indices and load qrels
    d_to_idx = {did: i for i, did in enumerate(d_ids)}
    qrels_raw = json.loads((inputs_dir / "qrels.json").read_text())

    # Build positive doc index lists per query index (flat CSR-style arrays for fast loading)
    pos_offsets = np.zeros(len(q_ids) + 1, dtype=np.int64)
    pos_flat = []
    for qi, qid in enumerate(q_ids):
        docs = [
            d_to_idx[did] for did, grade in qrels_raw[qid].items() if grade > 0 and did in d_to_idx
        ]
        if not docs:
            raise ValueError(f"Query {qid} has no positive doc")
        pos_flat.extend(docs)
        pos_offsets[qi + 1] = len(pos_flat)
    pos_indices = np.asarray(pos_flat, dtype=np.int32)

    # Seeded train/val query split (strictly from train split only)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(q_ids))
    val_q = np.sort(perm[: args.val_queries]).astype(np.int32)
    train_q = np.sort(perm[args.val_queries :]).astype(np.int32)

    # Exclude dev.small positive passages AND train positive passages from 1M background pool
    bg_inputs = Path(args.bg_inputs)
    dev_qrels = json.loads((bg_inputs / "qrels.json").read_text())
    dev_pos_dids = {did for qd in dev_qrels.values() for did, g in qd.items() if g > 0}
    train_pos_dids = set(d_ids)

    bg_passage_ids = [line.strip() for line in (bg_inputs / "passage_ids.txt").open()]
    clean_bg_rows = [
        i
        for i, pid in enumerate(bg_passage_ids)
        if pid not in dev_pos_dids and pid not in train_pos_dids
    ]
    clean_bg_rows = np.asarray(clean_bg_rows, dtype=np.int32)
    bg_perm = rng.permutation(len(clean_bg_rows))
    val_bg_rows = np.sort(clean_bg_rows[bg_perm[: args.val_bg_docs]])
    train_bg_rows = np.sort(clean_bg_rows[bg_perm[args.val_bg_docs :]])

    # Collect unique positive docs of val queries
    val_pos_set = set()
    for qi in val_q:
        for di in pos_indices[pos_offsets[qi] : pos_offsets[qi + 1]]:
            val_pos_set.add(int(di))
    val_pos_docs = np.asarray(sorted(val_pos_set), dtype=np.int32)

    np.save(split_dir / "pos_offsets.npy", pos_offsets)
    np.save(split_dir / "pos_indices.npy", pos_indices)
    np.save(split_dir / "train_q.npy", train_q)
    np.save(split_dir / "val_q.npy", val_q)
    np.save(split_dir / "val_pos_docs.npy", val_pos_docs)
    np.save(split_dir / "val_bg_rows.npy", val_bg_rows)
    np.save(split_dir / "train_bg_rows.npy", train_bg_rows)

    meta = {
        "seed": args.seed,
        "total_judged_queries": len(q_ids),
        "total_judged_docs": len(d_ids),
        "total_positive_pairs": int(len(pos_indices)),
        "train_queries": int(len(train_q)),
        "val_queries": int(len(val_q)),
        "val_pos_docs": int(len(val_pos_docs)),
        "val_bg_docs": int(len(val_bg_rows)),
        "train_bg_docs": int(len(train_bg_rows)),
        "excluded_dev_small_pos_docs": len(dev_pos_dids),
        "bg_source": str(args.bg_docs.resolve()),
    }
    (split_dir / "split_meta.json").write_text(json.dumps(meta, indent=2))
    print("Split summary:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
