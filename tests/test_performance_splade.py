"""Check SPLADE pruning, ordered artifacts and the existing runner's seven-case grid."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy import sparse

from csrv2_repro.performance import benchmark, data, splade


def test_pruning_preserves_coordinates_weights_and_feature_ties():
    """TopK is neither prefix truncation nor normalization; empty/short rows stay valid."""
    matrix = sparse.csr_matrix(
        np.array([[0, 3, 3, 2, 0], [0, 0, 0, 0, 0], [0, 0, 0, 1, 0]], dtype=np.float32)
    )
    original = matrix.toarray().copy()
    actual = splade.prune(matrix, 1)
    np.testing.assert_array_equal(actual.toarray(), [[0, 3, 0, 0, 0], [0] * 5, [0, 0, 0, 1, 0]])
    assert actual.shape == matrix.shape and actual.has_canonical_format
    np.testing.assert_array_equal(matrix.toarray(), original)
    np.testing.assert_array_equal(splade.prune(matrix, 5).toarray(), original)
    assert splade.prune(matrix, None) is matrix
    with pytest.raises(ValueError):
        splade.prune(matrix, 0)


def test_ordered_shards_verify_ids_and_checksum(tmp_path):
    """Artifact loading rejects swapped IDs and corrupted files before search."""
    root = tmp_path / "document"
    root.mkdir()
    for start, ids in ((0, ["b", "a"]), (2, ["z"])):
        matrix = sparse.csr_matrix(np.ones((len(ids), 5), dtype=np.float32))
        path = root / f"{start:07d}.npz"
        sparse.save_npz(path, matrix)
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    file=path.name,
                    start=start,
                    rows=len(ids),
                    nnz=matrix.nnz,
                    ids=ids,
                    sha256=data.digest(path),
                )
            )
        )
    expected = dict(shards=2, rows=3, nnz=15)
    matrix, _ = splade.load_role(tmp_path, "document", ["b", "a", "z"], 5, expected)
    assert matrix.shape == (3, 5)
    with pytest.raises(ValueError, match="identity"):
        splade.load_role(tmp_path, "document", ["a", "b", "z"], 5, expected)
    path = root / "0000000.npz"
    path.write_bytes(path.read_bytes() + b"corrupted")
    with pytest.raises(ValueError, match="identity"):
        splade.load_role(tmp_path, "document", ["b", "a", "z"], 5, expected)


def test_splade_config_grid_and_legacy_names():
    """The new seven cases cannot collide with original CSRv2 rankings or alter its grid."""
    root = Path(__file__).parents[1]
    cfg = data.load_config(root / "configs/performance/msmarco/spladev3_scoring.toml")
    benchmark.validate_config(cfg)
    grid = benchmark.cases(cfg)
    assert [c["k"] for c in grid] == [2, 4, 8, 16, 32, 64, None]
    assert benchmark.representation_name(cfg, grid[-1]) == "spladev3_full"
    assert benchmark.representation_name({}, dict(method="native_spmm", k=2)) == "csrv2_k2"
    assert benchmark.representation_name({}, dict(method="mrl", k=2)) == "mrl_k2"
    assert benchmark.representation_name({}, dict(method="qwen_dense", k=None)) == "qwen_dense"
    with pytest.raises(ValueError):
        benchmark.validate_config(dict(cfg, methods=["csrv2_kernel"]))


def test_full_only_search_does_not_repeat_existing_caps():
    """An empty k list is valid only when explicitly requesting unpruned SPLADE."""
    root = Path(__file__).parents[1]
    cfg = data.load_config(root / "configs/performance/msmarco/spladev3_full_search.toml")
    benchmark.validate_config(cfg)
    assert "qrels" not in cfg and cfg["scope"] == "search"
    assert benchmark.cases(cfg) == [
        dict(method="native_spmm", k=None, block_size=1000000, selector="contiguous_topk")
    ]
    for bad in (dict(cfg, include_unpruned=False), dict(cfg, ks=[0]), dict(cfg, ks=[2, 2])):
        with pytest.raises(ValueError):
            benchmark.validate_config(bad)


def test_complete_artifact_uses_raw_dot_without_encoder(tmp_path):
    """The real reader preserves SPLADE weight scale, IDs and sparse document storage."""
    rows = [dict(id="q", role="query"), dict(id="d", role="document")]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    source = dict(
        model="fixture",
        revision="pinned",
        dtype="float32",
        embedding_dim=5,
        max_seq_length=512,
        manifest_sha256=data.digest(manifest),
    )
    roles = {}
    for role, value, identifier in (("query", 2.0, "q"), ("document", 3.0, "d")):
        root = tmp_path / role
        root.mkdir()
        matrix = sparse.csr_matrix(np.array([[0, value, 0, 0, 0]], dtype=np.float32))
        path = root / "0000000.npz"
        sparse.save_npz(path, matrix)
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    start=0,
                    file=path.name,
                    rows=1,
                    ids=[identifier],
                    nnz=1,
                    sha256=data.digest(path),
                )
            )
        )
        roles[role] = dict(rows=1, shards=1, nnz=1)
    (tmp_path / "metadata.json").write_text(
        json.dumps(dict(status="complete", provenance=dict(config=source), roles=roles))
    )
    cfg = dict(source, artifact_dir=str(tmp_path), splade=dict(model="fixture", revision="pinned"))
    queries, docs, _, stats = splade.representation(cfg, rows, 2, torch.device("cpu"))
    assert docs[0].layout == torch.sparse_csr and queries.shape == (1, 5)
    assert torch.sparse.mm(docs[0], queries.T).item() == 6.0
    assert stats["query"]["nnz"] == stats["document"]["nnz"] == 1
    unpruned_queries, unpruned_docs, _, _ = splade.representation(
        cfg, rows, None, torch.device("cpu")
    )
    torch.testing.assert_close(unpruned_queries, queries)
    torch.testing.assert_close(unpruned_docs[0].to_dense(), docs[0].to_dense())
    # Exercise the actual unpruned full-search worker, not just its grid/reader.
    run_cfg = data.load_config(
        Path(__file__).parents[1] / "configs/performance/msmarco/spladev3_full_search.toml"
    )
    run_cfg.update(
        cfg,
        manifest=str(manifest),
        device="cpu",
        require_a100_40gb=False,
        query_batch_size=4,
        search_warmup=1,
        search_rounds=2,
        marker_pairs=1,
        preflight_batches=1,
        always_mark=True,
    )
    result_path = tmp_path / "search.json"
    with (
        patch.object(data, "load_rows", return_value=rows),
        patch.object(data, "provenance", return_value={}),
    ):
        benchmark.worker(run_cfg, benchmark.cases(run_cfg)[0], result_path, False, False)
    result = json.loads(result_path.read_text())
    assert result["status"] == "complete" and len(result["samples"]) == 2
    assert result["case"]["k"] is None and "quality" not in result
    assert all("selection_ms" in sample for sample in result["samples"])
    with pytest.raises(ValueError, match="checkpoint"):
        splade.representation(
            dict(cfg, splade=dict(model="fixture", revision="different")),
            rows,
            2,
            torch.device("cpu"),
        )
