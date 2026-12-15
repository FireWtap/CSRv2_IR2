"""Independent checks of optional FlashRetrieve indexing and complete-search semantics."""

import numpy as np
import json
import pytest
from scipy import sparse

from csrv2_repro.performance.flash_retrieve import (
    Search,
    batches,
    build_index,
    checked_csr,
    complete_topk,
    fill_zeros,
    matrix_digest,
    query_rows,
    seal_index,
    source_info,
    stored_vectors,
    verify,
    verify_returned,
)
from csrv2_repro.performance.flash_retrieve.__main__ import quantization_check, validate_config


def test_splade_adapter_preserves_raw_weights_without_sae(monkeypatch):
    """Feed the sparse artifact loader directly; no Qwen/SAE or output normalization is allowed."""
    from csrv2_repro.performance import splade
    from csrv2_repro.performance.flash_retrieve import __main__ as runner

    matrix = sparse.csr_matrix(np.array([[0, 3, 4]], dtype=np.float32))
    monkeypatch.setattr(
        splade,
        "load_vectors",
        lambda cfg, rows, k: ({"query": matrix, "document": matrix}, ["cached"], {}),
    )
    monkeypatch.setattr(
        runner.data, "load_vectors", lambda *args: pytest.fail("Unexpected SAE path")
    )
    queries, docs, paths = runner.prepare(dict(representation="spladev3"), [], 2)
    assert queries is matrix and docs is matrix and paths == ["cached"]
    assert (queries @ docs.T).toarray().item() == 25


def test_splade_flash_config_matches_completed_flash_protocol():
    """SPLADE uses the same full-search clock/precision/grid and a distinct artifact/index/run."""
    from pathlib import Path
    from csrv2_repro.performance import data

    root = Path(__file__).parents[1] / "configs/performance/extensions"
    cfg = data.load_config(root / "spladev3_flashretrieve_sweep.toml")
    old = data.load_config(root / "flashretrieve_sweep.toml")
    validate_config(cfg)
    for key in (
        "ks",
        "scope",
        "documents",
        "manifest_sha256",
        "query_batch_size",
        "search_warmup",
        "search_rounds",
        "algorithm",
        "top_n",
        "marker_pairs",
        "marker_overhead_limit",
        "profile_rounds",
    ):
        assert cfg[key] == old[key]
    for key in ("artifact_dir", "index_root", "run_name"):
        assert cfg[key] != old[key]
    with pytest.raises(ValueError):
        validate_config(dict(cfg, embedding_dim=2560))


def test_stored_precision_and_input_guards():
    """Storage rounding is explicit; signed, nonfinite and overflowing features cannot slip through."""
    matrix = sparse.csr_matrix(np.array([[0.33333, 1e-10, 0]], dtype=np.float32))
    rounded = stored_vectors(matrix)
    np.testing.assert_array_equal(
        rounded.toarray(), matrix.toarray().astype(np.float16).astype(np.float32)
    )
    assert rounded.nnz == 1 and matrix.nnz == 2
    for bad in (-1, float("nan"), float("inf"), 65536):
        with pytest.raises(ValueError):
            checked_csr(sparse.csr_matrix(np.array([[bad]], dtype=np.float32)))
    with pytest.raises(ValueError):
        query_rows(sparse.csr_matrix(np.ones((1, 257), dtype=np.float32)))


def test_query_order_and_no_hidden_cutoff():
    """Wrapped batches match the existing runner, and all 137 active features survive."""
    matrix = sparse.csr_matrix(np.ones((3, 137), dtype=np.float32))
    rows = query_rows(matrix)
    assert len(rows[0][0]) == 137
    assert list(batches(list(range(3)), 4, 2)) == [[0, 1, 2, 0], [1, 2, 0, 1]]


@pytest.mark.parametrize("count,positive", [(4, []), (31, []), (31, [0, 3]), (31, list(range(10)))])
def test_zero_fill_is_distinct(count, positive):
    """Sparse rankings become full top10, even for an empty query or fewer than ten matches."""
    ids, values = fill_zeros(np.array(positive), np.ones(len(positive)), count, 10)
    assert len(ids) == min(count, 10) and len(set(ids)) == len(ids)
    assert (values[len(positive) :] == 0).all()
    assert set(positive).issubset(ids)


def test_exactness_check_accepts_ties_but_rejects_wrong_ids():
    """Equal scores permit alternate IDs; returned IDs must still own the reported scores."""
    documents = sparse.csr_matrix(np.array([[1], [1], [1], [0]], dtype=np.float32))
    queries = sparse.csr_matrix(np.array([[1], [0]], dtype=np.float32))
    actual = [(np.array([2, 1]), np.ones(2)), (np.array([3, 0]), np.zeros(2))]
    assert verify(documents, queries, actual, 2)["passed"]
    assert verify_returned(documents, queries, actual)["queries"] == 2
    with pytest.raises(AssertionError):
        verify(documents, queries, [(np.array([3, 1]), np.ones(2)), actual[1]], 2)


def test_mapping_is_online_and_zero_filling_is_inside_call():
    """Use a labelled CPU stand-in to test adapter glue, not GPU speed or correctness."""

    class Engine:
        """Test-only engine returning one positive match."""

        num_docs = 20

        def search_ids_batch(self, mapped):
            """Record current queries so a stale/query-dependent preparation is detectable."""
            self.mapped = mapped
            return [(np.array([17]), np.array([0.5], dtype=np.float32)) for _ in mapped]

    search = object.__new__(Search)
    search.engine, search.feature_ids, search.top_n = Engine(), np.array([7, -1, 3]), 10
    result = search([(np.array([0, 1]), np.array([1.0, 2.0], dtype=np.float32))])
    np.testing.assert_array_equal(search.engine.mapped[0][0], [7])
    assert len(result[0][0]) == 10
    search([(np.array([2]), np.array([3.0], dtype=np.float32))])
    np.testing.assert_array_equal(search.engine.mapped[0][0], [3])


def test_pinned_official_cpu_index_roundtrip(tmp_path):
    """Run the actual official writer/decoder; reject stale or corrupted index reuse."""
    pytest.importorskip("flash_retr")
    from flash_retr import tiled

    assert source_info()["revision"]
    documents = sparse.csr_matrix(np.array([[0, 0.33333], [1, 0], [0, 0]], dtype=np.float32))
    index = build_index(documents, tmp_path / "index")
    ids, weights = tiled.postings_of(index.path, 1)
    np.testing.assert_array_equal(ids, [0])
    np.testing.assert_array_equal(weights.astype(np.float32), stored_vectors(documents).data[:1])
    seal_index(index.path)
    assert build_index(documents, index.path).path == index.path
    altered = documents.copy()
    altered.data[0] += 0.1
    assert matrix_digest(altered) != matrix_digest(documents)
    with pytest.raises(ValueError, match="identity"):
        build_index(altered, index.path)
    (index.path / "corruption").write_text("unexpected file")
    with pytest.raises(ValueError, match="identity"):
        build_index(documents, index.path)


def test_quantization_diagnostic_is_separate():
    """An exact rounded result can differ from FP32; neither implies a relevance score."""
    d = sparse.csr_matrix(np.array([[1], [0.9999]], dtype=np.float32))
    q = sparse.csr_matrix(np.array([[1]], dtype=np.float32))
    result = quantization_check(d, q, [(np.array([1]), np.array([1], dtype=np.float32))])
    assert result["changed_top10_sets"] == 1 and result["max_returned_score_change"] > 0


def test_official_cpu_reordered_tile_and_tail(tmp_path):
    """Decode the actual reordered full tile back to original IDs, including the partial tile."""
    pytest.importorskip("flash_retr")
    from flash_retr import tiled

    count = 65555
    rows = np.arange(count)
    documents = sparse.csr_matrix(
        (np.linspace(0.1, 1, count, dtype=np.float32), (rows, rows % 7)), shape=(count, 7)
    )
    index = build_index(documents, tmp_path / "reordered")
    rounded = stored_vectors(documents).tocsc()
    for token in range(7):
        ids, weights = tiled.postings_of(index.path, token)
        a, b = rounded.indptr[token : token + 2]
        np.testing.assert_array_equal(ids, rounded.indices[a:b])
        np.testing.assert_array_equal(weights.astype(np.float32), rounded.data[a:b])


def test_events_use_upstream_stream(monkeypatch):
    """Keep formatting/collection outside events and all GPU search/completion work inside."""
    from contextlib import nullcontext
    from csrv2_repro.performance.flash_retrieve import __main__ as runner

    recorded, order = [], []

    class Event:
        """Test-only event which records where it was placed."""

        def __init__(self, **kwargs):
            """Accept torch's event constructor arguments."""

        def record(self, stream):
            """Remember the exact stream object."""
            recorded.append(stream)
            order.append("event")

        def synchronize(self):
            """Stand in for event completion on this CPU-only test."""

        def elapsed_time(self, other):
            """Return a labelled synthetic duration, never used as performance evidence."""
            return 1.0

    class Staged:
        """CPU stand-in checking measurement boundaries, not measuring GPU speed."""

        def pack(self, rows):
            """Format the current input before the device-search timer."""
            order.append("pack")
            return len(rows), 1

        def launch(self, count, nonzeros):
            """Represent the native asynchronous launch."""
            order.append("launch")

        def device_results(self, count):
            """Represent GPU top10 completion inside the event interval."""
            order.append("gpu_results")
            return [1]

        def wait(self):
            """Complete the GPU stream before stopping device-search wall time."""
            order.append("wait")

        def collect(self, result):
            """Represent CPU collection after the device-search timer."""
            order.append("collect")
            return result

    monkeypatch.setattr(runner.torch.cuda, "Event", Event)
    monkeypatch.setattr(runner.torch.cuda, "stream", lambda stream: nullcontext())
    stream = object()
    sample, result = runner.measure(Staged(), [1], stream, True)
    assert recorded == [stream, stream] and sample["cuda_search_ms"] == 1 and result == [1]
    assert order == ["pack", "event", "launch", "gpu_results", "event", "wait", "collect"]
    phases = sum(
        sample[key]
        for key in ("query_prepare_wall_ms", "device_search_wall_ms", "collection_wall_ms")
    )
    assert phases == pytest.approx(sample["wall_ms"])
    order.clear()
    unmarked, result = runner.measure(Staged(), [1], stream, False)
    assert order == ["pack", "launch", "gpu_results", "wait", "collect"]
    assert "cuda_search_ms" not in unmarked and result == [1]


@pytest.mark.parametrize("documents", [4, 31])
def test_gpu_completion_algorithm_against_exhaustive_reference(documents):
    """CPU execution of the same tensor operations verifies short rows/zeros/ties and garbage slots."""
    import torch

    raw = torch.full((5, 21), -1, dtype=torch.int32)
    reference = torch.zeros((5, documents), dtype=torch.float32)
    for row, wanted in enumerate((0, 1, 3, 9, 10)):
        count = min(wanted, documents)
        ids = torch.arange(documents - count, documents)
        values = torch.ones(count)  # Deliberate cutoff ties; any tied IDs are valid.
        raw[row, :count] = values.view(torch.int32)
        raw[row, 10 : 10 + count] = ids.to(torch.int32)
        raw[row, 20] = count
        reference[row, ids] = values
    scores, ids = complete_topk(raw, documents, 10)
    torch.testing.assert_close(scores, reference.topk(min(documents, 10), dim=1).values)
    torch.testing.assert_close(scores, reference.gather(1, ids))
    assert all(len(torch.unique(row)) == min(documents, 10) for row in ids)
    assert torch.isfinite(scores).all()


@pytest.mark.parametrize("marked_ms,accepted", [(10.1, True), (11.0, False)])
def test_real_marker_receipt_saves_to_json(tmp_path, marked_ms, accepted):
    """Exercise the actual NumPy calibration and atomic JSON writer, both marker branches."""
    from csrv2_repro.performance.flash_retrieve.__main__ import marker_calibration
    from csrv2_repro.performance.measurement import save

    pairs = [
        {
            "marked": {"device_search_wall_ms": marked_ms},
            "unmarked": {"device_search_wall_ms": 10.0},
        }
    ] * 10
    receipt = marker_calibration(pairs, 0.02)
    path = tmp_path / "case.json"
    save(path, {"markers": receipt, "samples": []})
    saved = json.loads(path.read_text())
    assert saved["markers"]["accepted"] is accepted


def test_config_rejects_scoring_or_external_blocks():
    """A complete retrieval backend cannot masquerade as the paper's scoring-only protocol."""
    from csrv2_repro.common import load_config, REPO_ROOT

    cfg = load_config(REPO_ROOT / "configs/performance/extensions/flashretrieve_check.toml")
    validate_config(cfg)
    for key, value in (("scope", "scoring"), ("documents", 16384), ("ks", [2, 2]), ("ks", [257])):
        with pytest.raises(ValueError):
            validate_config({**cfg, key: value})
    full = load_config(REPO_ROOT / "configs/performance/extensions/flashretrieve_sweep.toml")
    validate_config(full)
    assert full["ks"] == [2, 4, 8, 16, 32, 64]
    assert (full["search_warmup"], full["search_rounds"], full["query_batch_size"]) == (
        100,
        2000,
        512,
    )


def test_complete_worker_receipts_and_rankings_cpu_standin(tmp_path, monkeypatch):
    """Run real worker control flow, calibration, all phases and file writes with a labelled CPU engine."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch

    pytest.importorskip("flash_retr")
    from flash_retr import gpu
    from csrv2_repro.common import REPO_ROOT, load_config
    from csrv2_repro.performance.flash_retrieve import __main__ as runner

    cfg = load_config(REPO_ROOT / "configs/performance/extensions/flashretrieve_check.toml")
    cfg["index_root"] = str(tmp_path / "indexes")
    queries = sparse.csr_matrix(np.ones((6980, 1), dtype=np.float32))
    documents = sparse.csr_matrix(np.ones((1000000, 1), dtype=np.float32))
    instances = []

    class CpuEngine:
        """Stand-in for execution/control-flow testing; never GPU performance evidence."""

        def __init__(self, *args):
            """Expose the native metadata checked by the real worker."""
            self.engine = SimpleNamespace(
                max_batch=512,
                num_docs=1000000,
                host_post=None,
                stream=SimpleNamespace(handle=1),
                index_tile=65536,
                block_size=64,
            )
            self.launches = 0
            instances.append(self)

        def __call__(self, rows):
            """Return exact tied positive scores for the independent all-one corpus."""
            return [(np.arange(10), np.ones(10, dtype=np.float32)) for _ in rows]

        def pack(self, rows):
            """Stand in for query-only formatting."""
            return len(rows), len(rows)

        def launch(self, count, nonzeros):
            """Count executions to detect accidental repeated search per phase."""
            self.launches += 1

        def device_results(self, count):
            """Return the same semantic output on CPU in this explicit test stand-in."""
            return torch.ones(count, 10), torch.arange(10).expand(count, 10)

        def wait(self):
            """CPU operations are already complete."""

        collect = Search.collect

    class Event:
        """Synthetic event for serialization/control-flow checks only."""

        def __init__(self, **kwargs):
            """Accept torch event arguments."""

        def record(self, stream):
            """CPU test has no CUDA stream."""

        def elapsed_time(self, other):
            """Return a synthetic duration, never interpreted as a benchmark."""
            return 1.0

    def fake_build(matrix, path):
        """Keep the worker's index-path/file handling real without GPU construction."""
        path.mkdir()
        return object()

    monkeypatch.setattr(runner, "Search", CpuEngine)
    monkeypatch.setattr(runner, "prepare", lambda *args: (queries, documents, ["CPU_TEST_ONLY"]))
    monkeypatch.setattr(runner, "build_index", fake_build)
    monkeypatch.setattr(runner, "seal_index", lambda *args: None)
    monkeypatch.setattr(
        runner.data, "provenance", lambda cfg: {"config": cfg, "CPU_TEST_ONLY": True}
    )
    monkeypatch.setattr(gpu, "mem_info", lambda: (30 * 2**30, 40 * 2**30))
    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda *args, **kwargs: object())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Event)
    rows = [{"role": "query", "id": str(i)} for i in range(6980)]
    result = runner.run_case(cfg, rows, 2, tmp_path)
    saved = json.loads((tmp_path / "case_k2.json").read_text())
    assert saved["status"] == "complete" and len(saved["samples"]) == cfg["search_rounds"]
    assert saved["headline_metric"] == "device_search_wall_ms"
    assert saved["rankings"]["queries"] == 6980 and saved["public_staged_parity"]
    assert len((tmp_path / "rankings_k2.jsonl").read_text().splitlines()) == 6980
    assert instances[0].launches == (
        2
        + cfg["search_warmup"]
        + 2 * cfg["marker_pairs"]
        + cfg["search_rounds"]
        + len(result["profile_samples"])
    )
    for sample in saved["samples"]:
        assert sample["wall_ms"] == pytest.approx(
            sum(
                sample[key]
                for key in ("query_prepare_wall_ms", "device_search_wall_ms", "collection_wall_ms")
            )
        )


def test_gpu_official_complete_path(tmp_path):
    """Check real CUDA against exhaustive scores across a reordered full tile and partial tail."""
    import torch
    from csrv2_repro.performance.flash_retrieve.__main__ import fixtures

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable; CPU tests do not establish GPU compatibility")
    pytest.importorskip("flash_retr")
    assert fixtures(tmp_path / "gpu_index")["passed"]
