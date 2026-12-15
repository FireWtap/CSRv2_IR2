"""Regression checks for the shared performance pipeline, without remote datasets."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from csrv2_repro.performance import benchmark, checks, data, measurement, scoring, selection


def test_original_kernel_sources():
    """Renaming the package must preserve the original author attachment bytes."""
    source = scoring.author_sources()
    assert len(source["files"]) == 4
    assert (
        source["archive_sha256"]
        == "56c469e5b83f6085acd95556b988825f8ab2f952fef44c36a99c5be180da4639"
    )


def test_uncoalesced_output():
    """Duplicate COO contributions must sum before interpreting original document IDs."""
    scores = torch.sparse_coo_tensor(
        torch.tensor([[4, 0, 4, 2], [1, 0, 1, 3]]), torch.tensor([2.0, 9.0, 3.0, 8.0]), (6, 5)
    )
    ids = torch.tensor([4, 1, 0])
    torch.testing.assert_close(checks.selected_scores(scores, ids), scores.to_dense()[ids])


@pytest.mark.parametrize("selector", ["dense_topk", "padded_row"])
def test_ties_zeros_short_rows_and_partial_blocks(selector):
    """Both sparse selectors preserve exact scores and distinct IDs, including all-zero rows."""
    scores = torch.tensor(
        [[1.0, 0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0], [0.1, 0.0, 0.0, 0.0, 0.0]]
    )
    best, ids = selection.select(scores.to_sparse_csr(), 3, selector)
    expected = scores.topk(3, dim=1).values
    torch.testing.assert_close(best.T, expected)
    torch.testing.assert_close(scores.gather(1, ids.T), expected)
    assert not bool((ids.sort(dim=0).values.diff(dim=0) == 0).any())
    block_scores, block_ids = [], []
    for start in range(0, 5, 2):
        values, indices = selection.select(
            scores[:, start : start + 2].to_sparse_csr(), 3, selector
        )
        block_scores.append(values)
        block_ids.append(indices + start)
    best, ids = selection.merge(block_scores, block_ids, 3)
    torch.testing.assert_close(best.T, expected)
    torch.testing.assert_close(scores.gather(1, ids.T), expected)


def test_dense_execution_and_scoring_scope():
    """All scoring is query-major; scoring-only must never invoke selection."""
    docs = torch.arange(35).reshape(7, 5).float()
    queries = torch.arange(15).reshape(3, 5).float()
    blocks = [docs[:4], docs[4:]]
    actual = measurement.execute(blocks, queries, "mrl", "dense_topk", 3, "search")
    benchmark.verify_search(blocks, queries, actual, 3)
    with patch.object(selection, "select", side_effect=AssertionError("selection was timed")):
        output = measurement.execute([docs], queries, "mrl", "dense_topk", 3, "scoring")
    torch.testing.assert_close(output, queries @ docs.T)


def test_csr_assembly_and_variable_length_reference():
    """Chunk assembly preserves empty rows and independent score checks allow variable nnz."""
    dense = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2, 0.4, 0.0], [0.0, 0.0, 0.8]])
    chunks = [dense[:2].to_sparse_csr(), dense[2:].to_sparse_csr()]
    joined = data.join_csr_rows(chunks)
    torch.testing.assert_close(joined.to_dense(), dense)
    queries = torch.arange(12).reshape(4, 3).float()
    check = checks.check_scores(dense @ queries.T, joined, queries)
    assert check["max_absolute_error"] == 0


def test_grid_has_no_duplicate_dense_baselines():
    """Dense does not repeat per k; scoring-only does not repeat per selector."""
    cfg = dict(
        corpus_block_sizes=[10, 100],
        methods=["qwen_dense", "mrl", "native_spgemm"],
        ks=[2, 4],
        selection_methods=["dense_topk", "padded_row"],
        scope="search",
    )
    assert len(benchmark.cases(cfg)) == 14
    cfg["scope"] = "scoring"
    assert len(benchmark.cases(cfg)) == 10


def test_parent_preflight_stops_before_sweep(tmp_path):
    """--preflight-only must never start workers without the preflight flag."""
    cfg = dict(
        run_name="fixture",
        corpus_block_sizes=[10],
        methods=["mrl"],
        ks=[2],
        selection_methods=["dense_topk"],
        scope="scoring",
        max_seconds=100,
        search_warmup=1,
        search_rounds=2,
        marker_pairs=1,
        profile_rounds=1,
    )
    root = tmp_path / "run"
    calls = []

    def fake_run(command, check):
        """Stand in for a successful isolated GPU preflight."""
        calls.append(command)
        assert "--preflight-only" in command
        benchmark.save(
            root / "preflight_000.json",
            dict(status="preflight_passed", setup_seconds=1, probes=[dict(wall_ms=1)]),
        )
        return type("Process", (), {"returncode": 0})()

    with (
        patch.object(benchmark.subprocess, "run", side_effect=fake_run),
        patch.object(benchmark, "provenance", return_value={}),
    ):
        result = benchmark.orchestrate(cfg, tmp_path / "config.toml", root, True, False)
    assert result["status"] == "preflight_passed" and len(calls) == 1
    assert not (root / "case_000.json").exists()


def test_budget_uses_complete_call(tmp_path):
    """A tiny score interval cannot hide prohibitively expensive preparation."""
    cfg = dict(
        corpus_block_sizes=[10],
        methods=["mrl"],
        ks=[2],
        scope="scoring",
        selection_methods=["dense_topk"],
        max_seconds=10,
        search_warmup=100,
        search_rounds=2000,
        marker_pairs=1,
        profile_rounds=1,
    )
    root = tmp_path / "run"

    def fake_run(command, check):
        """Supply successful but expensive complete-call measurements."""
        assert "--preflight-only" in command
        benchmark.save(
            root / "preflight_000.json",
            dict(
                status="preflight_passed",
                setup_seconds=1,
                probes=[dict(wall_ms=1000, score_gpu_ms=0.01)],
            ),
        )
        return type("Process", (), {"returncode": 0})()

    with (
        patch.object(benchmark.subprocess, "run", side_effect=fake_run),
        patch.object(benchmark, "provenance", return_value={}),
    ):
        with pytest.raises(RuntimeError, match="budget"):
            benchmark.orchestrate(cfg, tmp_path / "config.toml", root, False, False)
    assert json.loads((root / "summary.json").read_text())["status"] == "failed"


def test_raw_timing_keeps_slow_samples():
    """Mean and p95 include slow samples rather than filtering them away."""
    stats = measurement.summarize([dict(wall_ms=x) for x in [1.0, 1.0, 100.0]])
    assert stats["wall_ms"]["mean"] == 34 and stats["wall_ms"]["p95"] > 90


def test_existing_cache_path_identity():
    """The E1/E6b cache-key implementation remains the shared source of truth."""
    from csrv2_repro.encoders import embedding_cache_path

    assert data.embedding_cache_path is embedding_cache_path


def test_active_configs_validate():
    """All active grids parse without loading weights or touching the cluster."""
    import tomllib

    root = Path(__file__).resolve().parents[1]
    for name in ("reproduce", "native_scoring"):
        cfg = tomllib.loads((root / f"configs/performance/paper/{name}.toml").read_text())
        benchmark.validate_config(cfg, name == "reproduce")


@pytest.mark.parametrize("preflight", [False, True])
def test_dense_worker_end_to_end(tmp_path, preflight):
    """Exercise preparation, full-corpus correctness, timers and raw checkpoint output."""
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        dict(id=str(i), role=role, text=f"{role}{i}", task="fixture")
        for role, count in (("query", 5), ("document", 7))
        for i in range(count)
    ]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cfg = dict(
        manifest=str(manifest),
        embedding_dim=3,
        dense=dict(model="fixture"),
        dtype="float32",
        device="cpu",
        prepare_batch_size=2,
        top_n=3,
        query_batch_size=3,
        preflight_batches=1,
        search_warmup=1,
        search_rounds=3,
        marker_pairs=1,
        marker_overhead_limit=0.99,
        profile_rounds=1,
        scope="search",
    )
    arrays = {
        ("dense", "query"): np.arange(15, dtype=np.float32).reshape(5, 3),
        ("dense", "document"): np.arange(21, dtype=np.float32).reshape(7, 3),
    }
    case = dict(method="mrl", k=2, block_size=4, selector="dense_topk")
    path = tmp_path / "case.json"
    with (
        patch.object(data, "load_vectors", return_value=(arrays, ["fixture.npy"])),
        patch.object(benchmark, "provenance", return_value={}),
    ):
        benchmark.worker(cfg, case, path, preflight, False)
    result = json.loads(path.read_text())
    if preflight:
        assert result["status"] == "preflight_passed"
        assert result["samples"] == [] and "marker_calibration" in result
        return
    assert result["status"] == "complete" and len(result["samples"]) == 3
    assert result["corpus_blocks"] == 2 and result["documents"] == 7
    assert [x["query_start"] for x in result["samples"]] == [0, 3, 1]
    assert all("wall_ms" in x for x in result["samples"])


@pytest.mark.parametrize("selector", ["dense_topk", "padded_row"])
def test_native_document_major_selection(selector):
    """Keep operator layout unchanged and charge COO conversion only to selection."""
    scores = torch.tensor([[0.9, 0.0], [0.0, 0.0], [0.4, 0.2], [0.4, 0.1]])  # [C,B]
    for matrix in (scores, scores.to_sparse_coo()):
        best, ids = selection.select(matrix, 2, selector, document_major=True)
        expected = scores.topk(2, dim=0).values
        torch.testing.assert_close(best, expected)
        torch.testing.assert_close(scores.gather(0, ids), expected)


def test_marker_calibration_rejects_measurable_overhead():
    """A slower instrumented path must trigger separate profiling, not contaminate headline time."""
    markers = measurement.Markers(torch.device("cpu"), 1)
    samples = iter([1.0, 1.5, 1.5, 1.0])  # plain/marked, then marked/plain
    with patch.object(
        measurement, "measure", side_effect=lambda *args: (None, {"wall_ms": next(samples)})
    ):
        result = measurement.calibrate(lambda events: None, torch.device("cpu"), markers, 2, 0.02)
    assert not result["accepted"] and result["median_relative_overhead"] == 0.5


@pytest.mark.parametrize("preflight_only", [True, False])
def test_preflight_keeps_resource_failures_visible(tmp_path, preflight_only):
    """An infeasible case must not prevent checking other cases or appear completed."""
    cfg = dict(
        corpus_block_sizes=[10],
        methods=["mrl"],
        ks=[2, 4],
        scope="scoring",
        selection_methods=["dense_topk"],
        max_seconds=100,
        search_warmup=1,
        search_rounds=2,
        marker_pairs=1,
        profile_rounds=1,
    )
    root = tmp_path / "run"
    calls = []

    def fake_run(command, check):
        """Fail the first case with a resource error and pass the next one."""
        assert "--preflight-only" in command
        index = int(command[command.index("--case") + 1])
        calls.append(index)
        payload = (
            dict(status="failed", resource_failure=True, error="out of memory")
            if index == 0
            else dict(status="preflight_passed", setup_seconds=1, probes=[dict(wall_ms=1)])
        )
        benchmark.save(root / f"preflight_{index:03d}.json", payload)
        return type("Process", (), {"returncode": 1 if index == 0 else 0})()

    with (
        patch.object(benchmark.subprocess, "run", side_effect=fake_run),
        patch.object(benchmark, "provenance", return_value={}),
    ):
        if preflight_only:
            result = benchmark.orchestrate(cfg, tmp_path / "config.toml", root, True, False)
        else:
            with pytest.raises(RuntimeError, match="All preflights"):
                benchmark.orchestrate(cfg, tmp_path / "config.toml", root, False, False)
            result = json.loads((root / "summary.json").read_text())
    assert calls == [0, 1]
    assert result["status"] == ("preflight_with_failures" if preflight_only else "failed")
    assert [x["status"] for x in result["cases"]] == ["failed", "preflight_passed"]
    assert all((root / row["file"]).exists() for row in result["cases"])


def test_cli_preflight_uses_separate_directory(tmp_path):
    """The public preflight command forwards the flag and leaves the final run name free."""
    with (
        patch.object(
            benchmark.sys, "argv", ["benchmark", "--config", "fixture.toml", "--preflight-only"]
        ),
        patch.object(data, "load_config", return_value={"run_name": "fixture"}),
        patch.object(data, "RESULTS", tmp_path),
        patch.object(benchmark, "validate_config"),
        patch.object(benchmark, "orchestrate", return_value={"status": "preflight_passed"}) as run,
    ):
        benchmark.cli()
    assert run.call_args.args[2] == tmp_path / "E7/fixture_preflight"
    assert run.call_args.args[3] is True


def test_active_config_tree_and_retired_repetition():
    """Every supported grid validates, and old repetition configs cannot silently change meaning."""
    root = Path(__file__).parents[1] / "configs/performance"
    for path in root.rglob("*.toml"):
        cfg = data.load_config(path)
        if "methods" not in cfg:
            continue
        benchmark.validate_config(cfg, path == root / "paper/reproduce.toml")
        assert benchmark.cases(cfg)
        assert not {"gpu_gather", "gpu_gather_vector", "gpu_inverted"}.intersection(cfg["methods"])
    cfg = data.load_config(root / "paper/reproduce.toml")
    with pytest.raises(ValueError, match="retired"):
        benchmark.validate_config({**cfg, "repeat_corpus_to": 1_000_000})
