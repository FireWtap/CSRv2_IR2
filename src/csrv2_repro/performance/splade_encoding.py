"""Encode the frozen MS MARCO manifest once as resumable, complete SPLADE CSR shards."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sentence_transformers import SparseEncoder

from . import data, measurement
from .encoding import model_snapshot


def validate_model(model, width: int) -> dict:
    """Allow lazy pooling metadata while checking the MLM's actual vocabulary width."""
    reported = model.get_sentence_embedding_dimension()
    vocabulary = model[0].get_sentence_embedding_dimension()
    if (
        model.max_active_dims is not None
        or any(getattr(model, "prompts", {}).values())
        or vocabulary != width
        or reported not in (None, width)
        or type(model[-1]).__name__ != "SpladePooling"
    ):
        raise ValueError("Expected complete, unpruned SPLADE architecture")
    # SpladePooling sets its initially null width during its first forward.
    # encode_batch subsequently checks the concrete [batch, vocabulary] output.
    return dict(initial_pooling_width=reported, vocabulary_width=vocabulary)


def checked_csr(matrix: sparse.csr_matrix, rows: int, width: int) -> None:
    """Validate sparse dimensions, FP32 dtype, canonical coordinates and positive weights."""
    matrix.check_format(full_check=True)
    if (
        matrix.shape != (rows, width)
        or matrix.dtype != np.float32
        or not matrix.has_canonical_format
        or not np.isfinite(matrix.data).all()
        or (matrix.data <= 0).any()
    ):
        raise ValueError("Invalid complete SPLADE CSR output")


@torch.inference_mode()
def encode_batch(model, texts: list[str], role: str, batch_size: int) -> tuple:
    """Time raw text to GPU sparse vectors; CPU transfer and file writes follow the timer."""
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]

    def before(_module, _args):
        """Mark after tokenization/transfer and before the masked language model."""
        events[0].record()

    def backbone_done(_module, _args, _output):
        """Mark the end of MLM inference, before SPLADE pooling."""
        events[1].record()

    def pooling_done(_module, _args, _output):
        """Mark the final pooling module, before sparse output conversion."""
        events[2].record()

    handles = [
        model[0].register_forward_pre_hook(before),
        model[0].register_forward_hook(backbone_done),
        model[-1].register_forward_hook(pooling_done),
    ]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        encode = model.encode_query if role == "query" else model.encode_document
        tensor = encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_sparse_tensor=True,
            save_to_cpu=False,
            max_active_dims=None,
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        record = dict(
            texts=len(texts),
            wall_ms=seconds * 1000,
            mlm_stream_ms=events[0].elapsed_time(events[1]),
            pooling_stream_ms=events[1].elapsed_time(events[2]),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
    finally:
        for handle in handles:
            handle.remove()
    # Logical shape [batch rows, vocabulary]; no corpus-wide dense array is created.
    tensor = tensor.to_sparse_coo().coalesce().cpu()
    indices = tensor.indices().numpy()
    matrix = sparse.coo_matrix(
        (tensor.values().numpy(), (indices[0], indices[1])), shape=tuple(tensor.shape)
    ).tocsr()
    matrix.eliminate_zeros()
    checked_csr(matrix, len(texts), model.get_sentence_embedding_dimension())
    return matrix, record


def saved_shard(root: Path, start: int, rows: list[dict], width: int) -> dict | None:
    """Verify a committed shard before allowing resume to skip its rows."""
    meta = root / f"{start:07d}.json"
    if not meta.exists():
        return None
    record = json.loads(meta.read_text())
    path = root / record["file"]
    if record["ids"] != [r["id"] for r in rows] or data.digest(path) != record["sha256"]:
        raise ValueError(f"Resume shard identity differs: {meta}")
    checked_csr(sparse.load_npz(path), len(rows), width)
    return record


def export_role(model, rows: list[dict], role: str, root: Path, cfg: dict) -> dict:
    """Commit CSR shards atomically, preserving manifest row order and raw batch timers."""
    root.mkdir(parents=True, exist_ok=True)
    totals = dict(rows=0, nnz=0, encoding_seconds=0.0, shards=0)
    for start in range(0, len(rows), cfg["shard_rows"]):
        part = rows[start : start + cfg["shard_rows"]]
        record = saved_shard(root, start, part, cfg["embedding_dim"])
        if record is None:
            matrices, samples = [], []
            for offset in range(0, len(part), cfg["encoding_batch_size"]):
                texts = [r["text"] for r in part[offset : offset + cfg["encoding_batch_size"]]]
                matrix, sample = encode_batch(model, texts, role, cfg["encoding_batch_size"])
                matrices.append(matrix)
                samples.append(dict(row=start + offset, **sample))
            matrix = sparse.vstack(matrices, format="csr")
            checked_csr(matrix, len(part), cfg["embedding_dim"])
            path = root / f"{start:07d}.npz"
            temporary = root / f"{start:07d}.tmp.npz"
            sparse.save_npz(temporary, matrix, compressed=False)
            temporary.replace(path)
            record = dict(
                file=path.name,
                start=start,
                rows=len(part),
                nnz=int(matrix.nnz),
                ids=[r["id"] for r in part],
                sha256=data.digest(path),
                samples=samples,
                encoding_seconds=sum(s["wall_ms"] for s in samples) / 1000,
            )
            measurement.save(root / f"{start:07d}.json", record)
        for field in ("rows", "nnz", "encoding_seconds"):
            totals[field] += record[field]
        totals["shards"] += 1
        print(f"{role}: {totals['rows']}/{len(rows)} rows committed", flush=True)
    return totals


def preflight(model, documents: list[dict], root: Path, cfg: dict) -> dict:
    """Check direct inference, sparse disk roundtrip, resume, long/partial batches and throughput."""
    batch = cfg["encoding_batch_size"]
    texts = [r["text"] for r in documents[:batch]]
    matrix, _ = encode_batch(model, texts, "document", batch)
    direct = model.encode_document(
        texts,
        batch_size=batch,
        convert_to_sparse_tensor=False,
        show_progress_bar=False,
        save_to_cpu=True,
    ).numpy()
    np.testing.assert_allclose(matrix.toarray(), direct, atol=1e-5, rtol=1e-5)
    long_texts = ["passage " * 600] * batch
    if model.tokenize(long_texts)["attention_mask"].shape[1] != cfg["max_seq_length"]:
        raise ValueError("Long-input token-limit check failed")
    encode_batch(model, long_texts, "document", batch)
    query_matrix, _ = encode_batch(model, texts[:3], "query", batch)
    query_reference = model.encode_query(
        texts[:3],
        batch_size=batch,
        convert_to_sparse_tensor=False,
        show_progress_bar=False,
        save_to_cpu=True,
    ).numpy()
    np.testing.assert_allclose(query_matrix.toarray(), query_reference, atol=1e-5, rtol=1e-5)
    guard_cfg = dict(cfg, shard_rows=batch)
    guard = root / "resume_check"
    small = documents[: batch + 3]
    export_role(model, small, "document", guard, guard_cfg)
    before = {p.name: data.digest(p) for p in guard.glob("*")}
    export_role(model, small, "document", guard, guard_cfg)
    if before != {p.name: data.digest(p) for p in guard.glob("*")}:
        raise ValueError("Resume modified already committed files")
    restored = sparse.vstack([sparse.load_npz(p) for p in sorted(guard.glob("*.npz"))])
    reference = model.encode_document(
        [r["text"] for r in small],
        batch_size=batch,
        show_progress_bar=False,
        convert_to_sparse_tensor=False,
        save_to_cpu=True,
    ).numpy()
    np.testing.assert_allclose(restored.toarray(), reference, atol=1e-5, rtol=1e-5)
    rng = np.random.default_rng(42)
    indices = rng.choice(len(documents), cfg["pilot_documents"], replace=False)
    samples = []
    for start in range(0, len(indices), batch):
        selected = indices[start : start + batch]
        _, sample = encode_batch(model, [documents[i]["text"] for i in selected], "document", batch)
        samples.append(sample)
    seconds = sum(s["wall_ms"] for s in samples) / 1000
    return dict(
        passed=True,
        documents=len(indices),
        samples=samples,
        documents_per_second=len(indices) / seconds,
        projected_document_encoding_seconds=len(documents) * seconds / len(indices),
        resume_and_direct_checks_passed=True,
    )


def main() -> None:
    """Run bounded checks and complete encoding in one authorized A100 allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = data.load_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("SPLADE encoding requires an allocated CUDA GPU")
    invocation_start = time.perf_counter()
    rows = data.load_rows(cfg)
    groups = {role: [r for r in rows if r["role"] == role] for role in data.ROLES}
    for role, expected in (
        ("query", cfg["expected_queries"]),
        ("document", cfg["expected_documents"]),
    ):
        if len(groups[role]) != expected:
            raise ValueError(f"Unexpected {role} count")
    root = Path(cfg["artifact_dir"])
    root.mkdir(parents=True, exist_ok=True)
    identity = {
        k: cfg[k]
        for k in (
            "model",
            "revision",
            "manifest_sha256",
            "max_seq_length",
            "dtype",
            "embedding_dim",
            "encoding_batch_size",
            "shard_rows",
        )
    }
    state = root / "identity.json"
    if state.exists() and json.loads(state.read_text()) != identity:
        raise ValueError("Existing artifact belongs to another encoding configuration")
    measurement.save(state, identity)
    shutil.copyfile(cfg["manifest"], root / "manifest.jsonl")
    snapshot = model_snapshot(cfg)
    model = SparseEncoder(
        snapshot,
        device="cuda",
        model_kwargs={"torch_dtype": torch.float32},
        tokenizer_kwargs={"padding_side": "right"},
    ).eval()
    model.max_seq_length = cfg["max_seq_length"]
    architecture = validate_model(model, cfg["embedding_dim"])
    out = data.RESULTS / "E10" / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    result = dict(
        status="preflight",
        provenance=data.provenance(cfg),
        artifact_dir=str(root),
        architecture=architecture,
        encoder_source_sha256=data.digest(Path(__file__)),
        timing_scope="Raw text to GPU sparse vectors; CPU export and file writes excluded; marked batches",
    )
    pilot = preflight(model, groups["document"], root, cfg)
    result["preflight"] = pilot
    measurement.save(out / "preflight.json", result)
    print(json.dumps({k: v for k, v in pilot.items() if k != "samples"}), flush=True)
    if pilot["projected_document_encoding_seconds"] > cfg["maximum_projected_seconds"]:
        raise RuntimeError("Pilot exceeds the authorized full-encoding time budget")
    result["roles"] = {}
    for role in data.ROLES:
        result["roles"][role] = export_role(model, groups[role], role, root / role, cfg)
        measurement.save(out / "encoding.json", result)
    result.update(status="complete", invocation_wall_seconds=time.perf_counter() - invocation_start)
    measurement.save(root / "metadata.json", result)
    measurement.save(out / "encoding.json", result)
    print("Complete SPLADEv3 artifacts verified and saved", flush=True)


if __name__ == "__main__":
    main()
