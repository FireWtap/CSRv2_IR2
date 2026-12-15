"""Regression checks for complete native CSRv2/SPLADE search sweeps."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

from csrv2_repro.performance import benchmark, checks, data, measurement, selection, splade


def test_contiguous_selection_keeps_partial_blocks_signed_scores_and_ties():
    """The timed copy changes storage only, including blocks shorter than top_n."""
    scores = torch.tensor([[2.0, -1.0, 0.0, 2.0, -3.0], [0.0] * 5])
    best, ids = [], []
    for start in range(0, 5, 2):
        value, index = selection.select(
            scores[:, start : start + 2].T.contiguous(), 3, "contiguous_topk", document_major=True
        )
        best.append(value)
        ids.append(index + start)
    actual, chosen = selection.merge(best, ids, 3)
    expected = scores.topk(3, dim=1).values.T
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(scores.gather(1, chosen.T).T, expected)
    assert not (chosen.sort(dim=0).values.diff(dim=0) == 0).any()
    assert all(
        x["passed"]
        for x in checks.native_search_fixtures(
            "native_spmm", "contiguous_topk", torch.device("cpu")
        )
    )


def test_sparse_search_configs_are_separate_and_do_not_repeat_baselines():
    """Exactly72 cases use approved methods; no qrels, encoding or hidden SPLADE SpGEMM."""
    root = Path(__file__).parents[1]
    for name, method, selector in (
        ("csrv2_spmm", "native_spmm", "contiguous_topk"),
        ("csrv2_spgemm", "native_spgemm", "padded_row"),
        ("spladev3", "native_spmm", "contiguous_topk"),
    ):
        cfg = data.load_config(root / f"configs/performance/msmarco/{name}_search.toml")
        benchmark.validate_config(cfg)
        grid = benchmark.cases(cfg)
        assert len(grid) == 24 and {c["method"] for c in grid} == {method}
        assert {c["selector"] for c in grid} == {selector}
        assert {c["k"] for c in grid} == {2, 4, 8, 16, 32, 64}
        assert cfg["scope"] == "search" and "qrels" not in cfg
        assert not cfg.get("include_unpruned") and not cfg.get("repeat_corpus_to")
        if name == "spladev3":
            with pytest.raises(ValueError):
                benchmark.validate_config(dict(cfg, methods=["native_spgemm"]))


def test_splade_blocks_preserve_order_zero_rows_weights_and_partial_final_block(tmp_path):
    """Real artifact loading splits sparse storage without normalization or ID permutation."""
    q = np.array([[0, 2, 0, 0, 1], [0] * 5], dtype=np.float32)
    d = np.array(
        [
            [0, 3, 0, 0, 1],
            [0] * 5,
            [1, 0, 0, 0, 4],
            [0, 2, 0, 0, 0],
            [0, 7, 0, 0, 0],
            [3, 0, 1, 0, 0],
            [0, 2, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    rows = [
        dict(id=f"{role}{i}", role=role)
        for role, values in (("query", q), ("document", d))
        for i in range(len(values))
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    source = dict(
        model="fixture",
        revision="pinned",
        dtype="float32",
        embedding_dim=5,
        max_seq_length=512,
        manifest_sha256=data.digest(manifest),
    )
    roles = {}
    for role, values in (("query", q), ("document", d)):
        folder = tmp_path / role
        folder.mkdir()
        matrix = sparse.csr_matrix(values)
        path = folder / "0000000.npz"
        sparse.save_npz(path, matrix)
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    start=0,
                    rows=len(values),
                    nnz=matrix.nnz,
                    file=path.name,
                    ids=[row["id"] for row in rows if row["role"] == role],
                    sha256=data.digest(path),
                )
            )
        )
        roles[role] = dict(rows=len(values), shards=1, nnz=matrix.nnz)
    (tmp_path / "metadata.json").write_text(
        json.dumps(dict(status="complete", provenance=dict(config=source), roles=roles))
    )
    cfg = dict(source, artifact_dir=str(tmp_path), splade=dict(model="fixture", revision="pinned"))
    queries, docs, _, _ = splade.representation(cfg, rows, 2, torch.device("cpu"), block_size=3)
    assert [block.shape[0] for block in docs] == [3, 3, 1]
    torch.testing.assert_close(torch.cat([block.to_dense() for block in docs]), torch.from_numpy(d))
    torch.testing.assert_close(queries, torch.from_numpy(q))
    actual = measurement.execute(docs, queries, "native_spmm", "contiguous_topk", 10, "search")
    reference = torch.from_numpy(q @ d.T)
    torch.testing.assert_close(actual[0].T, reference.topk(7, dim=1).values)
    torch.testing.assert_close(reference.gather(1, actual[1].T), actual[0].T)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA interval requires GPU")
def test_unmarked_cuda_total_survives_without_internal_phase_markers():
    """GPU headline totals exist even when phase instrumentation is rejected."""
    device = torch.device("cuda")
    value = torch.ones(512, 512, device=device)
    output, sample = measurement.measure(lambda: value @ value, device)
    assert output.shape == (512, 512) and sample["total_ms"] > 0
    assert sample["wall_ms"] > 0 and "backend_ms" not in sample
    markers = measurement.Markers(device, 1)
    _, marked = measurement.measure(
        lambda: markers.call("backend:0", torch.mm, value, value), device, markers
    )
    assert marked["total_ms"] >= marked["backend_ms"] > 0
    assert "other_stream_ms" in marked
