"""Verify document-only tile ranges, shared-runner scope and exact CUDA scores."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from csrv2_repro.performance import data, measurement, scoring, selection
from csrv2_repro.performance.benchmark import cases, validate_config
from csrv2_repro.performance.gpu_inverted import blocked, prepare_queries


@pytest.mark.parametrize("empty", [False, True])
def test_tile_ranges_preserve_every_posting_and_original_document(empty):
    """Boundary rows cannot leak into adjacent tiles or lose signed/empty entries."""
    docs = torch.zeros((2 * blocked.TILE + 13, 7))
    if not empty:
        rows = torch.arange(len(docs))
        docs[rows, rows % 6] = rows.float() - 1500
        docs[0] = 0
        docs[blocked.TILE] = docs[blocked.TILE - 1]
    index = blocked.prepare_documents(docs.to_sparse_csr())
    restored = torch.zeros_like(docs)
    visited = torch.zeros(len(index.ids), dtype=torch.int)
    for feature in range(docs.shape[1]):
        for tile in range(index.ranges.shape[1] - 1):
            start, end = index.ranges[feature, tile : tile + 2].tolist()
            ids = index.ids[start:end].long()
            assert ((ids >= tile * blocked.TILE) & (ids < (tile + 1) * blocked.TILE)).all()
            restored[ids, feature] = index.weights[start:end]
            visited[start:end] += 1
    assert (visited == 1).all()
    torch.testing.assert_close(restored, docs, atol=0, rtol=0)
    assert index.storage_bytes() == index.ranges.numel() * 4 + len(index.ids) * 8
    with pytest.raises(ValueError, match="tile"):
        blocked.prepare_documents(docs.to_sparse_csr(), tile=512)


def test_shared_runner_keeps_packing_and_top10_out_of_scoring():
    """Only the candidate executes; its [B,N] layout must survive the existing runner."""
    docs = torch.tensor([[1.0, 0.0, -2.0], [0.0, 0.0, 0.0], [1.0, 0.0, -2.0]])
    q = torch.tensor([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    index = scoring.prepare_blocks([docs.to_sparse_csr()], "gpu_blocked")[0]
    operand = scoring.prepare_query(q, "gpu_blocked")
    assert not scoring.document_major("gpu_blocked")
    with patch.object(blocked, "score", return_value=q @ docs.T):
        with patch.object(selection, "select", side_effect=AssertionError("Timed top10")):
            result = measurement.execute(
                [index], operand, "gpu_blocked", "dense_topk", 2, "scoring"
            )
    torch.testing.assert_close(result, q @ docs.T)
    with pytest.raises(RuntimeError, match="CUDA"):
        blocked.score(index, prepare_queries(q))


def test_custom_sweep_contains_only_retained_scorer():
    """The retained custom scorer has one explicit full sweep, without extra baselines."""
    cfg = data.load_config(
        Path(__file__).parents[1] / "configs/performance/extensions/csrv2_blocked_scoring.toml"
    )
    validate_config(cfg)
    grid = cases(cfg)
    assert cfg["methods"] == ["gpu_blocked"]
    assert cfg["ks"] == [2, 4, 8, 16, 32, 64]
    assert cfg["search_warmup"] == 100 and cfg["search_rounds"] == 2000
    assert cfg["scope"] == "scoring" and cfg["query_batch_size"] == 512
    assert len(grid) == 6 and {c["block_size"] for c in grid} == {1_000_000}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_shared_accumulator():
    """Exercise boundary/zero/signed/tied queries on PyTorch's non-default stream."""
    with torch.cuda.stream(torch.cuda.Stream()):
        assert len(blocked.fixtures(torch.device("cuda"))) == 9
    torch.cuda.synchronize()
