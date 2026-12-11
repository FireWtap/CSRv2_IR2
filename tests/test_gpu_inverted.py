"""Check document-only indexing, faithful persistence and exact GPU accumulation."""

import importlib.util
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch
from scipy import sparse

from csrv2_repro.performance import gpu_inverted, measurement, scoring, selection
from csrv2_repro.performance.gpu_inverted import index as implementation


def documents():
    """Include empty rows/columns, signed weights and uneven posting lengths."""
    return sparse.csr_matrix(
        np.array(
            [
                [0, 2, 0, 1, 0],
                [0, 0, 0, 0, 0],
                [0, -3, 0, 4, 0],
                [0, 0, 0, 5, 0],
                [0, 2, 0, 1, 0],
            ],
            dtype=np.float32,
        )
    )


def reconstruct(index):
    """Independently interpret the index as CSC for comparison with original rows."""
    return sparse.csc_matrix(
        (index.weights.numpy(), index.ids.numpy(), index.offsets.numpy()), shape=index.shape
    ).toarray()


def test_document_index_preserves_coordinates_and_roundtrip(tmp_path):
    """Storage orientation changes, but original row IDs and weights do not."""
    matrix = documents()
    index = gpu_inverted.build_index(matrix)
    np.testing.assert_array_equal(reconstruct(index), matrix.toarray())
    assert index.storage_bytes() == (matrix.shape[1] + 1) * 8 + matrix.nnz * 8
    identity = dict(manifest="frozen", model="checkpoint", k=2)
    gpu_inverted.save_index(index, tmp_path, identity)
    restored = gpu_inverted.load_index(tmp_path, identity)
    np.testing.assert_array_equal(reconstruct(restored), matrix.toarray())
    with pytest.raises(FileExistsError):
        gpu_inverted.save_index(index, tmp_path, identity)
    with pytest.raises(ValueError, match="identity"):
        gpu_inverted.load_index(tmp_path, dict(identity, k=4))
    path = tmp_path / "index.npz"
    path.write_bytes(path.read_bytes() + b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        gpu_inverted.load_index(tmp_path, identity)


def test_reject_malformed_postings_even_with_matching_checksum(tmp_path):
    """A valid hash cannot substitute for document bounds/shape validation."""
    matrix = documents()
    index = gpu_inverted.build_index(matrix)
    gpu_inverted.save_index(index, tmp_path, {})
    path = tmp_path / "index.npz"
    ids = index.ids.numpy().copy()
    ids[0] = matrix.shape[0]
    np.savez(
        path,
        offsets=index.offsets.numpy(),
        ids=ids,
        weights=index.weights.numpy(),
        shape=np.array(matrix.shape, dtype=np.int64),
    )
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    metadata["sha256"] = implementation.file_hash(path)
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Invalid"):
        gpu_inverted.load_index(tmp_path, {})


def test_csr_conversion_and_dense_corpus_rejection():
    """The tensor adapter remains sparse, and dense-corpus convenience paths are forbidden."""
    dense = torch.from_numpy(documents().toarray())
    index = gpu_inverted.build_index(dense.to_sparse_csr())
    np.testing.assert_array_equal(reconstruct(index), dense.numpy())
    with pytest.raises(ValueError, match="CSR"):
        gpu_inverted.build_index(dense)
    matrix = documents()
    matrix.data[0] = np.nan
    with pytest.raises(ValueError):
        gpu_inverted.build_index(matrix)


def test_native_baseline_recovers_original_document_weights():
    """The missing SpMM baseline must score exactly the saved index's document rows."""
    from csrv2_repro.performance.gpu_inverted.baselines import native_documents

    matrix = documents()
    stored = gpu_inverted.build_index(matrix)
    restored = native_documents(stored, torch.device("cpu"))
    torch.testing.assert_close(
        restored.to_dense(), torch.from_numpy(matrix.toarray()), atol=0, rtol=0
    )
    assert restored.crow_indices().dtype == restored.col_indices().dtype == torch.int32


def test_document_packing_preserves_empty_signed_and_wide_rows():
    """Packing must retain original document IDs and more than 64 coordinates exactly."""
    from csrv2_repro.performance.gpu_inverted.gather import prepare_documents

    for matrix in (
        documents().toarray(),
        np.zeros((3, 137), dtype=np.float32),
        np.vstack((np.arange(137, dtype=np.float32), np.zeros(137, dtype=np.float32))),
    ):
        dense = torch.from_numpy(matrix)
        packed = prepare_documents(dense.to_sparse_csr(), torch.device("cpu"))
        restored = torch.zeros_like(dense)
        restored.scatter_add_(1, packed.ids.clamp_min(0).long(), packed.weights)
        torch.testing.assert_close(restored, dense, atol=0, rtol=0)
        assert packed.features == matrix.shape[1]
        assert (packed.weights[packed.ids == -1] == 0).all()
    with pytest.raises(ValueError, match="CSR"):
        prepare_documents(torch.ones((2, 3)), torch.device("cpu"))


def test_gather_dispatch_does_not_repeat_existing_pilots(monkeypatch):
    """The new diagnostic must enter only the paired gather comparison."""
    from csrv2_repro.performance.gpu_inverted import gather_comparison, pilot

    calls = []
    monkeypatch.setattr("sys.argv", ["pilot", "--config", "unused.toml", "--gather-comparison"])
    monkeypatch.setattr(pilot.data, "load_config", lambda _: {"fixture": True})
    monkeypatch.setattr(pilot, "run", lambda _: pytest.fail("Repeated full pilot"))
    monkeypatch.setattr(gather_comparison, "run", lambda cfg: calls.append(cfg))
    pilot.main()
    assert calls == [{"fixture": True}]


def test_baselines_only_dispatch_never_repeats_inverted_pilot(monkeypatch):
    """The baseline flag must not enter the completed kernel/index experiment."""
    from csrv2_repro.performance.gpu_inverted import baselines, pilot

    calls = []
    monkeypatch.setattr("sys.argv", ["pilot", "--config", "unused.toml", "--baselines-only"])
    monkeypatch.setattr(pilot.data, "load_config", lambda _: {"fixture": True})
    monkeypatch.setattr(pilot, "run", lambda _: pytest.fail("Repeated inverted experiment"))
    monkeypatch.setattr(baselines, "run", lambda cfg: calls.append(cfg))
    pilot.main()
    assert calls == [{"fixture": True}]


def test_partitioned_dispatch_does_not_run_full_pilot(monkeypatch):
    """The paired diagnostic must not rebuild indexes or run unrelated baselines."""
    from csrv2_repro.performance.gpu_inverted import paired, pilot

    calls = []
    monkeypatch.setattr(
        "sys.argv", ["pilot", "--config", "unused.toml", "--partitioned-comparison"]
    )
    monkeypatch.setattr(pilot.data, "load_config", lambda _: {"fixture": True})
    monkeypatch.setattr(pilot, "run", lambda _: pytest.fail("Repeated full pilot"))
    monkeypatch.setattr(paired, "run", lambda cfg: calls.append(cfg))
    pilot.main()
    assert calls == [{"fixture": True}]


def test_query_packing_keeps_all_entries_and_zero_queries():
    """Variable rows, signed weights and >64 active dimensions are never truncated."""
    dense = torch.zeros((3, 137))
    dense[1, ::2] = 0.5
    dense[2, 7] = -2
    packed = gpu_inverted.prepare_queries(dense)
    assert packed.ids.shape == (3, 69)
    restored = torch.zeros_like(dense)
    for row in range(3):
        mask = packed.ids[row] >= 0
        restored[row, packed.ids[row, mask].long()] = packed.weights[row, mask]
    torch.testing.assert_close(restored, dense, atol=0, rtol=0)
    zero = gpu_inverted.prepare_queries(dense[:1])
    assert zero.ids.tolist() == [[-1]] and zero.weights.tolist() == [[0]]


def test_shared_runner_scopes_and_nested_marker_accounting():
    """Scoring excludes selection; complete search includes it; nested phases are not added twice."""
    docs = torch.from_numpy(documents().toarray())
    index = scoring.prepare_blocks([docs.to_sparse_csr()], "gpu_inverted")[0]
    queries = torch.tensor([[0.0, 1.0, 0.0, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])

    def reference(_index, packed, scores):
        """CPU stand-in solely for checking runner plumbing; GPU correctness has its own test."""
        restored = torch.zeros((len(packed.ids), packed.features))
        for row in range(len(restored)):
            valid = packed.ids[row] >= 0
            restored[row, packed.ids[row, valid].long()] = packed.weights[row, valid]
        scores.copy_(restored @ docs.T)

    with patch.object(implementation, "accumulate", reference):
        result = measurement.execute(
            [index],
            scoring.prepare_query(queries, "gpu_inverted"),
            "gpu_inverted",
            "dense_topk",
            3,
            "scoring",
        )
        torch.testing.assert_close(result, queries @ docs.T)
        best, ids = measurement.execute([index], queries, "gpu_inverted", "dense_topk", 3, "search")
        torch.testing.assert_close(best.T, (queries @ docs.T).topk(3, dim=1).values)
        assert not (ids.sort(dim=0).values.diff(dim=0) == 0).any()
    markers = measurement.Markers(torch.device("cpu"), 1)
    markers.used = {
        "total": 15.0,
        "backend:0": 10.0,
        "initialization:0": 2.0,
        "accumulation:0": 6.0,
        "selection:0": 3.0,
    }
    assert markers.read()["other_stream_ms"] == 2.0
    with pytest.raises(RuntimeError, match="CUDA"):
        gpu_inverted.score(index, gpu_inverted.prepare_queries(queries))


@pytest.mark.parametrize("method", ["gpu_gather", "gpu_gather_vector"])
def test_gather_shared_runner_preserves_rows_and_scoring_scope(method):
    """The registered scorer must preserve layouts and exclude top-10 from scoring."""
    from csrv2_repro.performance.gpu_inverted import gather, gather_vector

    dense = torch.from_numpy(documents().toarray())
    original_blocks = [dense[:2].to_sparse_csr(), dense[2:].to_sparse_csr()]
    blocks = scoring.prepare_blocks(original_blocks, method)
    queries = torch.tensor([[0.0, 1.0, 0.0, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    queries = queries.repeat(256, 1)
    operand = scoring.prepare_query(queries, method)
    assert operand.is_contiguous() and operand.shape == (5, 512)
    assert scoring.document_major(method)
    assert sum(scoring.storage_bytes(block) for block in blocks) == 5 * 2 * 8

    def reference(packed, feature_queries):
        """CPU stand-in checks only dispatch; real kernel correctness is tested on CUDA."""
        restored = torch.zeros((len(packed.ids), packed.features))
        restored.scatter_add_(1, packed.ids.clamp_min(0).long(), packed.weights)
        return restored @ feature_queries

    backend = gather_vector if method == "gpu_gather_vector" else gather
    with patch.object(backend, "score", side_effect=reference):
        with patch.object(selection, "select", side_effect=AssertionError("top10 was timed")):
            output = measurement.execute([blocks[1]], operand, method, "dense_topk", 3, "scoring")
        torch.testing.assert_close(output, dense[2:] @ queries.T)
        actual = measurement.execute(blocks, queries, method, "dense_topk", 3, "search")
        from csrv2_repro.performance.benchmark import verify_search

        verify_search(original_blocks, queries, actual, 3)


def test_vector_gather_rejects_bad_operands_before_compiling():
    """Fixed-width and CPU input errors cannot silently invoke a fallback or compiler."""
    from csrv2_repro.performance.gpu_inverted import gather, gather_vector

    packed = gather.prepare_documents(torch.eye(3).to_sparse_csr(), torch.device("cpu"))
    with patch.object(gather_vector, "load_backend", side_effect=AssertionError("Compiled")):
        with pytest.raises(ValueError, match="512"):
            gather_vector.score(packed, torch.ones((3, 511)))
        with pytest.raises(ValueError, match="FP32"):
            gather_vector.score(packed, torch.ones((3, 512), dtype=torch.float64))
        with pytest.raises(ValueError, match="contiguous"):
            gather_vector.score(packed, torch.ones((512, 3)).T)
        with pytest.raises(ValueError, match="CUDA"):
            gather_vector.score(packed, torch.ones((3, 512)))


def test_vector_sweep_protocol_and_grid():
    """Only the new kernel runs: saved baselines must not be recomputed."""
    import tomllib
    from pathlib import Path

    from csrv2_repro.performance.benchmark import cases, validate_config

    cfg = tomllib.loads(
        (Path(__file__).parents[1] / "configs/E7_msmarco_1m_vector_scoring.toml").read_text()
    )
    validate_config(cfg)
    grid = cases(cfg)
    assert len(grid) == 6
    assert cfg["methods"] == ["gpu_gather_vector"]
    assert {row["block_size"] for row in grid} == {1_000_000}
    assert cfg["scope"] == "scoring"
    assert (cfg["query_batch_size"], cfg["search_warmup"], cfg["search_rounds"]) == (512, 100, 2000)
    assert [row["k"] for row in grid] == [2, 4, 8, 16, 32, 64]
    with pytest.raises(ValueError, match="512"):
        validate_config(dict(cfg, query_batch_size=128))


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="requires CUDA and Triton",
)
def test_real_gpu_kernel():
    """Run exact GPU score/ranking fixtures on the installed Triton/CUDA stack."""
    from csrv2_repro.performance.gpu_inverted.pilot import fixtures

    assert len(fixtures(torch.device("cuda"))) == 25


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="requires CUDA and Triton",
)
def test_real_partitioned_kernel():
    """Partitioning must preserve signed/zero queries, long lists and tied rankings."""
    from csrv2_repro.performance.gpu_inverted.balanced import score
    from csrv2_repro.performance.gpu_inverted.pilot import fixtures

    assert len(fixtures(torch.device("cuda"), score)) == 25


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="requires CUDA and Triton",
)
def test_real_document_gather_kernel():
    """Every stored score must agree with dense dots, including padded and all-zero rows."""
    from csrv2_repro.performance.gpu_inverted.gather_comparison import fixtures

    assert len(fixtures(torch.device("cuda"))) == 29


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_vector_gather_kernel():
    """Check real CUDA scores/rankings and stream ownership, including partial tiles."""
    from csrv2_repro.performance.gpu_inverted import gather_vector
    from csrv2_repro.performance.gpu_inverted.gather_comparison import fixtures

    device = torch.device("cuda")
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        assert len(fixtures(device, gather_vector.score, batch_size=512)) == 29
    torch.cuda.synchronize()
