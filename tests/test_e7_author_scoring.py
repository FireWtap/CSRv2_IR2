"""CPU checks for source integrity, sparse score extraction and honest reporting."""

import json

import pytest
import torch

from csrv2_repro import e7_author_scoring as runner


def test_original_author_sources_are_unchanged():
    """The copied files must match the attachment's recorded hashes without importing it."""
    source = runner.author_sources()
    assert (
        source["archive_sha256"]
        == "56c469e5b83f6085acd95556b988825f8ab2f952fef44c36a99c5be180da4639"
    )
    assert len(source["files"]) == 4


def test_selected_scores_preserves_reordered_rows_and_duplicate_entries():
    """Uncoalesced, shuffled COO entries must map back to original document IDs."""
    indices = torch.tensor([[4, 0, 4, 2, 4], [1, 0, 1, 3, 0]])
    values = torch.tensor([2.0, 9.0, 3.0, 8.0, 4.0])
    scores = torch.sparse_coo_tensor(indices, values, (6, 5))
    ids = torch.tensor([4, 1, 0])
    expected = scores.to_dense()[ids]
    torch.testing.assert_close(runner.selected_scores(scores, ids), expected)
    empty = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.long), torch.empty(0), (6, 5))
    torch.testing.assert_close(runner.selected_scores(empty, ids), torch.zeros((3, 5)))
    torch.testing.assert_close(runner.selected_scores(scores.to_dense(), ids), expected)


def test_correctness_check_handles_dense_and_sparse_output():
    """Validate row mapping against independent dense dot products, including zero queries."""
    documents = torch.arange(65 * 8, dtype=torch.float32).reshape(65, 8) / 1000
    queries = torch.arange(512 * 8, dtype=torch.float32).reshape(512, 8) / 1000
    queries[0] = 0
    scores = documents @ queries.T
    for output in (scores, scores.to_sparse_coo()):
        check = runner.check_scores(output, documents, queries)
        assert check["documents"] == 64 and check["queries"] == 512
        assert check["max_absolute_error"] == 0


def test_report_keeps_missing_and_failed_cases_visible(tmp_path):
    """A failed preflight or missing width cannot become a completed sweep or a zero latency."""
    pytest.importorskip("matplotlib")
    cfg = {"ks": [2, 4, 8, 16, 32, 64]}
    runner.save(
        tmp_path / "mrl_k2.json",
        dict(
            status="complete",
            branch_counts={"dense": 2},
            statistics_ms={
                key: {"mean": value}
                for key, value in (
                    ("score_gpu_ms", 1.5),
                    ("prepare_gpu_ms", 0),
                    ("operator_gpu_ms", 1.5),
                    ("wall_ms", 1.6),
                )
            },
            samples=[{"peak_pytorch_bytes": 100}],
        ),
    )
    runner.save(
        tmp_path / "csrv2_k64_preflight.json", dict(status="failed", error="workspace failure")
    )
    summary = runner.report(cfg, tmp_path)
    assert not summary["complete"]
    failed = next(row for row in summary["cases"] if row["method"] == "csrv2" and row["k"] == 64)
    assert failed["status"] == "failed" and failed["error"] == "workspace failure"
    assert "score_gpu_ms" not in failed
    assert (tmp_path / "scoring_and_preparation.png").is_file()
    assert json.loads((tmp_path / "summary.json").read_text())["complete"] is False


def test_statistics_retain_slow_samples():
    """Tail latency and the arithmetic mean must include the slow call."""
    stats = runner.distribution([1.0, 1.0, 100.0])
    assert stats["mean"] == 34 and stats["median"] == 1
    assert stats["p95"] > 90


def test_slow_preparation_stops_before_the_long_sweep(tmp_path, monkeypatch):
    """The allocation budget must use complete-call cost, not the scoring-only interval."""
    calls = []

    def fake_worker(command, check):
        """Provide successful preflights whose preparation makes the sweep too expensive."""
        calls.append(command)
        method = command[command.index("--method") + 1]
        k = int(command[command.index("--k") + 1])
        runner.save(
            tmp_path / f"{method}_k{k}_preflight.json",
            dict(
                status="preflight_passed",
                probes=[{"wall_ms": 100_000.0, "score_gpu_ms": 0.2}],
            ),
        )

    monkeypatch.setattr(runner.subprocess, "run", fake_worker)
    monkeypatch.setattr(runner.e7, "provenance", lambda cfg: {})
    monkeypatch.setattr(runner, "report", lambda cfg, out: {})
    monkeypatch.setenv("E7_AUTHOR_DEADLINE", str(runner.time.time() + 1000))
    cfg = dict(
        ks=[2, 4, 8, 16, 32, 64], search_warmup=100, search_rounds=2000, setup_allowance_seconds=90
    )
    with pytest.raises(RuntimeError, match="remaining allocation"):
        runner.orchestrate(cfg, tmp_path / "config.toml", tmp_path)
    assert len(calls) == 12
    assert all("--preflight-only" in call for call in calls)
    state = json.loads((tmp_path / "run.json").read_text())
    assert state["status"] == "failed"
