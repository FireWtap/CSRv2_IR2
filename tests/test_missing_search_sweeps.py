"""Keep the seven missing sweeps aligned with completed retrieval comparisons."""

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

from csrv2_repro.performance import benchmark, data
from csrv2_repro.performance.flash_retrieve import __main__ as flash

NATIVE = (
    "msmarco/splade_linear_search.toml",
    "msmarco/csrv2_linear_spgemm_search.toml",
    "msmarco/splade_linear_spgemm_search.toml",
    "msmarco/spladev3_spgemm_search.toml",
)
FLASH = (
    "extensions/spladev3_flashretrieve_sweep.toml",
    "extensions/csrv2_linear_flashretrieve_sweep.toml",
    "extensions/splade_linear_flashretrieve_sweep.toml",
)


def test_seven_sweeps_have_same_workload_and_distinct_destinations():
    """Exactly42 new cases share query/order/timing parameters, without sweeping old baselines."""
    root = Path(__file__).parents[1] / "configs/performance"
    old = data.load_config(root / "extensions/flashretrieve_sweep.toml")
    names, indexes = [], []
    for path in (*NATIVE, *FLASH):
        cfg = data.load_config(root / path)
        for key in (
            "manifest_sha256",
            "ks",
            "query_batch_size",
            "search_warmup",
            "search_rounds",
            "top_n",
            "scope",
            "marker_pairs",
            "marker_overhead_limit",
            "profile_rounds",
        ):
            assert cfg[key] == old[key], (path, key)
        assert cfg["dtype"] == "float32" and cfg["embedding_source"] == "encoded"
        assert cfg["prepare_batch_size"] == 16384
        names.append(cfg["run_name"])
        if path in NATIVE:
            benchmark.validate_config(cfg)
            assert cfg["corpus_block_sizes"] == [1000000] and cfg["max_seconds"] == 5340
            assert cfg["always_mark"] is False and len(benchmark.cases(cfg)) == 6
            assert cfg["selection_methods"] == (
                ["contiguous_topk"] if "spgemm" not in path else ["padded_row"]
            )
            if "spgemm" in path:
                assert cfg["allow_case_failures"] and "qrels" not in cfg
        else:
            flash.validate_config(cfg)
            assert cfg["documents"] == 1000000 and "qrels_sha256" in cfg
            indexes.append(cfg["index_root"])
        if cfg.get("representation") in ("csrv2_linear", "linear_splade"):
            assert cfg["artifact_dir"] == old["artifact_dir"] and cfg["dense"] == old["dense"]
    assert len(set(names)) == 7 and len(set(indexes)) == 3


@pytest.mark.parametrize("representation", ["csrv2_linear", "linear_splade"])
def test_flash_linear_adapter_uses_head_and_preserves_output_scale(monkeypatch, representation):
    """CPU stand-ins reject the released LoRA/SAE path and catch extra output normalization."""
    from csrv2_repro.performance import linear, splade_linear

    q = torch.tensor([[0.0, 3.0, 4.0]])
    docs = torch.tensor([[0.0, 4.0, 3.0], [1.0, 0.0, 0.0]]).to_sparse_csr()
    calls = []
    if representation == "csrv2_linear":
        monkeypatch.setattr(
            data,
            "load_vectors",
            lambda cfg, rows, models: (calls.append(models) or {}, ["original-qwen"]),
        )
        monkeypatch.setattr(linear, "load_head", lambda cfg, device: (object(), {}))
        monkeypatch.setattr(linear, "verify_canaries", lambda *args: calls.append("canaries"))
        monkeypatch.setattr(linear, "check_inputs", lambda vectors: calls.append("unit-inputs"))
        monkeypatch.setattr(
            data, "representation", lambda vectors, name, *args, **kwargs: (q, [docs])
        )
    else:
        monkeypatch.setattr(
            splade_linear, "representation", lambda *args: (q, [docs], ["original-qwen"], {})
        )
        monkeypatch.setattr(
            data, "load_vectors", lambda *args: pytest.fail("Wrong artifact loader")
        )
    queries, documents, paths = flash.prepare(
        dict(representation=representation, documents=2, prepare_batch_size=1), [], 2
    )
    assert sparse.isspmatrix_csr(queries) and sparse.isspmatrix_csr(documents)
    assert paths == ["original-qwen"]
    np.testing.assert_array_equal(queries.toarray(), q.numpy())
    assert (queries @ documents.T).toarray()[0, 0] == 24
    if representation == "csrv2_linear":
        assert calls == [("dense",), "canaries", "unit-inputs"]
