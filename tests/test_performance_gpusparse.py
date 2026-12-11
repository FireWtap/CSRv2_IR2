"""Official index integrity, scope boundaries and optional real-CUDA kernel parity."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from csrv2_repro.performance import benchmark, data, gpusparse, measurement, scoring, selection


def documents() -> torch.Tensor:
    """Include duplicate documents, an empty row/list and signed weights in original row order."""
    return torch.tensor(
        [[0, 2, 0, 1, 0], [0, 0, 0, 0, 0], [0, -3, 0, 4, 0], [0, 0, 0, 5, 0], [0, 2, 0, 1, 0]],
        dtype=torch.float32,
    )


def restore(index: gpusparse.Index) -> torch.Tensor:
    """Independently interpret official padded postings as original document rows."""
    result = torch.zeros(index.shape)
    postings = index.postings
    for feature in range(index.shape[1]):
        start = int(postings.offsets[feature])
        stop = start + int(postings.lengths[feature])
        result[postings.doc_ids[start:stop].long(), feature] = postings.scores[start:stop]
    return result


def reference_accumulate(index, queries, output) -> None:
    """CPU stand-in tests runner plumbing only, never GPU correctness or performance."""
    dense = torch.zeros((len(queries.ids), queries.features))
    dense.scatter_add_(1, queries.ids.clamp_min(0).long(), queries.weights)
    output.copy_(dense @ restore(index).T)


def test_official_source_pin_and_no_global_import_side_effects():
    """Native users must not import optional Triton, or any GPUSparse module, on import."""
    info = gpusparse.source_info()
    assert info["revision"] == "92bb87b36f10e78ab39c81e9db2412dbb7a3b650"
    assert info["kernel"] == "_fast_scatter_add_kernel" and info["block_pl"] == 128
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, torch; original=torch.sparse.mm; "
            "from csrv2_repro.performance import scoring; "
            "assert original is torch.sparse.mm; assert 'triton' not in sys.modules; "
            "assert not any(k.startswith('_csrv2_gpusparse_') for k in sys.modules)",
        ],
        check=True,
    )


def test_missing_or_changed_dependency_is_a_clear_error_without_breaking_native(
    tmp_path, monkeypatch
):
    """A missing or edited external backend cannot silently become another scorer."""
    with monkeypatch.context() as context:
        context.setattr(gpusparse, "UPSTREAM", tmp_path)
        with pytest.raises(RuntimeError, match="submodule update"):
            gpusparse.source_info()
        assert scoring.score(torch.eye(3), torch.eye(3), "mrl").equal(torch.eye(3))
        for name in gpusparse.FILES:
            (tmp_path / name).write_text("changed upstream source")
        with pytest.raises(ValueError, match="Changed pinned"):
            gpusparse.source_info()


def test_official_builder_preserves_rows_padding_weights_and_never_densifies():
    """Execute real upstream CPU indexing and independently reconstruct all coordinates."""
    dense = documents()
    with patch.object(torch.Tensor, "to_dense", side_effect=AssertionError("Dense corpus")):
        index = gpusparse.prepare_documents(dense.to_sparse_csr())
    assert type(index.postings).__module__ == "_csrv2_gpusparse_gpu_inverted_index"
    assert gpusparse.load_upstream("gpu_inverted_index").BLOCK_SIZE == 32
    torch.testing.assert_close(restore(index), dense, atol=0, rtol=0)
    postings = index.postings
    assert postings.doc_ids.dtype == torch.int32 and postings.offsets.dtype == torch.int64
    assert postings.scores.dtype == torch.float32 and index.shape == (5, 5)
    assert postings.lengths.tolist() == [0, 3, 0, 4, 0]
    assert postings.padded_lengths.tolist() == [0, 32, 0, 32, 0]
    for feature in range(5):
        start = int(postings.offsets[feature])
        stop = start + int(postings.lengths[feature])
        padded_stop = start + int(postings.padded_lengths[feature])
        assert bool((postings.doc_ids[start:stop].diff() > 0).all())
        assert bool((postings.doc_ids[stop:padded_stop] == -1).all())
        assert bool((postings.scores[stop:padded_stop] == 0).all())
    assert scoring.storage_bytes(index) == 64 * 8 + 5 * (8 + 4 + 4 + 4)
    empty = gpusparse.prepare_documents(torch.zeros((3, 7)).to_sparse_csr())
    torch.testing.assert_close(restore(empty), torch.zeros((3, 7)))
    assert empty.postings.doc_ids.numel() == 0


def test_invalid_document_storage_and_nonfinite_values_are_rejected():
    """Only finite canonical FP32 CSR can reach the external index builder."""
    for invalid in (documents(), documents().double().to_sparse_csr()):
        with pytest.raises(ValueError, match="FP32 CSR"):
            gpusparse.prepare_documents(invalid)
    matrix = documents()
    matrix[0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        gpusparse.prepare_documents(matrix.to_sparse_csr())
    duplicate = torch.sparse_csr_tensor(
        torch.tensor([0, 2]), torch.tensor([1, 1]), torch.tensor([1.0, 2.0]), size=(1, 3)
    )
    with pytest.raises(ValueError, match="canonical"):
        gpusparse.prepare_documents(duplicate)
    index = gpusparse.prepare_documents(documents().to_sparse_csr())
    queries = scoring.prepare_query(torch.ones(2, 5), "gpusparse")
    with pytest.raises(RuntimeError, match="CUDA"):
        gpusparse.score(index, queries)


def test_live_query_packing_keeps_every_nonzero_above_64_and_zero_rows():
    """A query packing width is derived from actual nnz, never a hidden sparsity cap."""
    queries = torch.zeros(3, 137)
    queries[1] = torch.arange(137).float()
    queries[2, 0] = -2
    packed = scoring.prepare_query(queries, "gpusparse")
    assert packed.ids.shape == (3, 136) and packed.features == 137
    actual = torch.zeros_like(queries)
    actual.scatter_add_(1, packed.ids.clamp_min(0).long(), packed.weights)
    torch.testing.assert_close(actual, queries, atol=0, rtol=0)
    assert (packed.ids[0] == -1).all() and (packed.weights[0] == 0).all()
    assert scoring.prepare_query(queries[:1], "gpusparse").ids.shape == (1, 1)


def test_all_planned_query_widths_warm_without_truncating_or_caching_query_scores():
    """Variable nnz, zero batches and wraparound cannot introduce a new JIT width mid-run."""
    counts = np.array([0, 137, 0, 1, 2, 70, 0])
    queries = torch.arange(137)[None, :] < torch.from_numpy(counts[:, None])
    examples = gpusparse.query_width_examples(counts, 2, 14)
    expected_widths = set()
    for index in range(14):
        batch = benchmark.query_batch(queries.float(), index * 2, 2)
        expected_widths.add(scoring.prepare_query(batch, "gpusparse").ids.shape[1])
    assert set(examples) == expected_widths == {1, 2, 70, 137}
    for width, start in examples.items():
        batch = benchmark.query_batch(queries.float(), start, 2)
        assert scoring.prepare_query(batch, "gpusparse").ids.shape[1] == width


def test_scopes_include_zeroing_and_only_search_packs_queries_and_selects():
    """Exercise real indexing and existing timers with a labelled CPU scorer stand-in."""
    dense = documents()
    blocks = scoring.prepare_blocks(
        [dense[:3].to_sparse_csr(), dense[3:].to_sparse_csr()], "gpusparse"
    )
    query = torch.tensor([[0.0, 1.0, 0.0, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    prepared = scoring.prepare_query(query, "gpusparse")

    # score() intentionally refuses CPU. Patch only that CUDA entry in this plumbing test.
    def cpu_score(index, packed, phase=None):
        """Run the adapter's real allocation and reference accumulation, with no CUDA claim."""
        if phase:
            output = phase("initialization", gpusparse.initialize, index, packed)
            phase("accumulation", reference_accumulate, index, packed, output)
        else:
            output = gpusparse.initialize(index, packed)
            reference_accumulate(index, packed, output)
        return output

    with patch.object(gpusparse, "score", side_effect=cpu_score):
        with (
            patch.object(
                scoring, "prepare_query", side_effect=AssertionError("Packing in scoring")
            ),
            patch.object(selection, "select", side_effect=AssertionError("Top10 in scoring")),
        ):
            actual = measurement.execute(
                blocks[:1], prepared, "gpusparse", "dense_topk", 3, "scoring"
            )
        torch.testing.assert_close(actual, query @ dense[:3].T)
        markers = measurement.Markers(torch.device("cpu"), len(blocks))
        with patch.object(scoring, "prepare_query", wraps=scoring.prepare_query) as packing:
            (best, ids), times = measurement.measure(
                lambda: measurement.execute(
                    blocks, query, "gpusparse", "dense_topk", 3, "search", markers
                ),
                torch.device("cpu"),
                markers,
            )
            assert packing.call_count == 1
        expected = query @ dense.T
        torch.testing.assert_close(best.T, expected.topk(3, dim=1).values)
        torch.testing.assert_close(expected.gather(1, ids.T), best.T)
        assert not bool((ids.sort(dim=0).values.diff(dim=0) == 0).any())
        assert {
            "query_prepare_ms",
            "backend_ms",
            "selection_ms",
            "merge_ms",
            "initialization_ms",
            "accumulation_ms",
        } <= times.keys()
        assert not scoring.document_major("gpusparse")


def test_upstream_launch_arguments_and_shape_are_unchanged():
    """Dispatch the pinned kernel with the official default grid and block size."""
    index = gpusparse.prepare_documents(documents().to_sparse_csr())
    queries = scoring.prepare_query(torch.ones(2, 5), "gpusparse")
    output = gpusparse.initialize(index, queries)
    calls = []

    class Capture:
        """Capture launch metadata without emulating CUDA arithmetic."""

        def __getitem__(self, grid):
            """Return a recorder for the official grid-indexed kernel call."""

            def launch(*args, **kwargs):
                """Retain the complete index, query and destination arguments."""
                calls.append((grid, args, kwargs))

            return launch

    module = type("KernelModule", (), {"_fast_scatter_add_kernel": Capture()})()
    with patch.object(gpusparse, "load_upstream", return_value=module):
        gpusparse.accumulate(index, queries, output)
    grid, args, kwargs = calls.pop()
    assert tuple(grid) == (2, 5) and kwargs == {"BLOCK_PL": 128}
    assert args[:4] == (
        index.postings.doc_ids,
        index.postings.scores,
        index.postings.offsets,
        index.postings.lengths,
    )
    assert args[4] is queries.ids and args[5] is queries.weights and args[6] is output
    assert args[7:] == (5, 5, 5)


def test_config_grids_reuse_real_artifacts_and_never_repeat_other_models():
    """Four main configs define 24 cases; two endpoint configs are preflight-only inputs."""
    root = Path(__file__).parents[1]
    counts = []
    for model in ("csrv2", "spladev3"):
        for scope in ("scoring", "search", "check"):
            cfg = data.load_config(
                root / f"configs/performance/extensions/{model}_gpusparse_{scope}.toml"
            )
            benchmark.validate_config(cfg)
            grid = benchmark.cases(cfg)
            expected = [2, 64] if scope == "check" else [2, 4, 8, 16, 32, 64]
            assert [c["k"] for c in grid] == expected
            assert {c["method"] for c in grid} == {"gpusparse"}
            assert {c["selector"] for c in grid} == {"dense_topk"}
            assert {c["block_size"] for c in grid} == {1000000}
            assert cfg["scope"] == ("search" if scope == "check" else scope)
            assert cfg["search_warmup"] == 100 and cfg["search_rounds"] == 2000
            assert cfg["query_batch_size"] == 512 and not cfg.get("always_mark")
            assert "qrels" not in cfg and cfg["embedding_source"] == "encoded"
            assert not cfg.get("repeat_corpus_to") and not cfg.get("include_unpruned")
            assert cfg["artifact_dir"].endswith(
                "msmarco_1m_spladev3_fp32" if model == "spladev3" else "msmarco_1m_fp32"
            )
            if scope != "check":
                counts.append(len(grid))
            for invalid in (
                dict(cfg, selection_methods=["padded_row"]),
                dict(cfg, scope="selection"),
                dict(cfg, qrels="unexpected"),
            ):
                with pytest.raises(ValueError, match="GPUSparse"):
                    benchmark.validate_config(invalid)
    assert sum(counts) == 24


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Official Triton kernel requires CUDA")
def test_real_cuda_kernel_and_official_wrapper_on_nondefault_stream():
    """GPU gates run real upstream arithmetic, full query widths and both search block shapes."""
    device = torch.device("cuda")
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        results = gpusparse.fixtures(device)
    torch.cuda.synchronize(device)
    assert len(results) == 8 and all(row["passed"] for row in results)
