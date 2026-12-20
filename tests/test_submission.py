"""Small regressions for the public entry points. No network or GPU is required."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csrv2_repro.common import REPO_ROOT, load_config
from csrv2_repro.report import archive, cpu, run, tables
from csrv2_repro.retrieval import demo, rank, retrieve


def test_retrieval_handles_ties_across_blocks_and_zero_vectors():
    queries = np.array([[1.0, 0.0], [0, 0]])
    docs = np.array([[0, 1], [1, 1], [0, 0], [1, 0], [2, 0]])
    for block in (1, 2, 10):
        assert rank(queries, docs, block_size=block, top_n=4).tolist() == [
            [3, 4, 1, 0],
            [0, 1, 2, 3],
        ]


def test_offline_demo_and_asymmetric_encoder():
    assert demo() == {"q1": ["d3", "d2"], "q2": ["d1", "d4"]}
    q, d = {"q": "x"}, {"negative": "y", "positive": "x"}
    result = retrieve(
        q,
        d,
        lambda _: np.array([[-1, 1], [1, 2]]),
        encode_queries=lambda _: np.array([[1, 0]]),
        width=1,
    )
    assert result == {"q": ["positive", "negative"]}
    with pytest.raises(ValueError, match="width"):
        retrieve(q, d, lambda items: np.ones((len(items), 2)), width=3)


def test_portable_configs(monkeypatch, tmp_path):
    base = tmp_path / "a worktree with spaces"
    monkeypatch.setenv("SCRATCH_ROOT", str(base))
    for path in (REPO_ROOT / "configs").rglob("*.toml"):
        cfg = load_config(path)
        assert "${SCRATCH_ROOT}" not in str(cfg), path
    model = load_config(REPO_ROOT / "configs/E12_sparse_analysis.toml")["models"][0]
    assert Path(model["sae_dir"]).is_relative_to(base)


def test_archive_rejects_tampering(tmp_path):
    path = tmp_path / "measurements.json.gz"
    checksum = archive.write(path, {"trials": [1, 2, 3]})
    assert archive.load(path, checksum)["trials"] == [1, 2, 3]
    assert archive.write(path, {"trials": [1, 2, 3]}) == checksum
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        archive.load(path, checksum)


def test_selection_follows_protocol_before_dominance():
    rows = [
        ("original", 0.1, 50, 100, "one"),
        ("initial", 0.2, 50, 95, "one"),
        ("confirm", 0.01, 50, 100, "one"),
        ("initial", 0.15, 55, 94, "two"),
        ("initial", 0.4, 49, 100, "three"),
        ("initial", 0.5, 52, 98, "four"),
    ]
    df = pd.DataFrame(rows, columns=["stage", "ms", "mrr", "score_recall", "params"])
    df = df.assign(panel="Inverted", method="seismic", k=64, model="CSRv2-linear")
    result = cpu.choose(df)
    assert result[result.per_model].ms.tolist() == [0.2, 0.5]
    assert len(result) == 4


def test_gpu_clock_and_returned_quality():
    item = {
        "code": "csrv2_linear",
        "prefix": "rq2_das6",
        "backend": "flash",
        "k": 2,
        "returned": 0.25,
        "clocks": {"wall_ms": [3, 5], "device_search_wall_ms": [1, 3]},
    }
    rate = tables.gpu_rates({"gpu": [item]}).iloc[0]
    assert (rate.qps, rate.host_qps, rate.mrr) == (256000, 128000, 25.0)


def test_das6_stage(tmp_path):
    """Catch source changes that would invalidate the isolated hardware adaptations."""
    stage = tmp_path / "runtime"
    subprocess.run(
        [sys.executable, "scripts/rq2_das6/stage.py"],
        cwd=REPO_ROOT,
        check=True,
        env={**os.environ, "DAS6_ROOT": str(tmp_path), "DAS6_STAGE": str(stage)},
    )
    profiles = list((stage / "configs").glob("*.toml"))
    assert len(profiles) == 25
    for p in profiles:
        cfg = load_config(p)
        assert cfg["hardware"] == "RTX A6000"
        assert cfg["manifest"].startswith(str(tmp_path))
        assert "${SCRATCH_ROOT}" not in p.read_text()
    for path in (stage / "src").rglob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    assert (stage / "tools/qwen_flat.py").is_file()
    subprocess.run(["sha256sum", "--quiet", "-c", "receipts/runtime.sha256"], cwd=stage, check=True)
    job = (stage / "tools/seismic19.job").read_text()
    assert "tools/seismic19.py" in job and "receipts/runtime.sha256" in job


def test_notebook_sources_are_clean():
    for path in (REPO_ROOT / "notebooks").glob("*.ipynb"):
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None and not cell["outputs"]
                compile("".join(cell["source"]), str(path), "exec")


def test_report_replay_when_available():
    from csrv2_repro.report.validation import verify

    if not os.getenv("CSRV2_BUNDLE") and not (REPO_ROOT / "outputs/csrv2-v1.json.gz").is_file():
        pytest.skip("Optional submission archive not installed")
    data = run.measurements()
    assert sum(verify(data)["cells"].values()) == 260
    assert len(run.details(data, 2)["cpu_plotted"]) == 136
    scores = run.details(data, 1)["adapter_scores"]
    row = scores.query("k == 16 and model == 'Linear MRL' and protocol == 'full_test'")
    assert len(row) == 8 and round(row.ndcg.mean(), 2) == 38.82
    support = run.details(data, 3)
    assert support["inactivity"].fraction.between(0, 1).all()
    assert set(support["feature_terms"].feature) == {3983, 7719}
    released = support["overlap"].query("model == 'csrv2_released'").iloc[0]
    assert round(released.unmatched_lower_bound, 3) == 0.586
