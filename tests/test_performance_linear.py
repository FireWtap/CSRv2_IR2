"""Selected linear head identity, export parity and six-case Pareto integration."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from csrv2_repro.performance import benchmark, data, linear


def fixture_config(root: Path, input_dim: int = 3, hidden_dim: int = 11) -> dict:
    """Create a tiny portable head and independent score canaries with the real schema."""
    generator = torch.Generator().manual_seed(7)
    weights = dict(
        weight=torch.randn(hidden_dim, input_dim, generator=generator),
        pre_bias=torch.randn(input_dim, generator=generator),
        latent_bias=torch.randn(hidden_dim, generator=generator),
    )
    save_file(weights, root / "head.safetensors")
    inputs = F.normalize(torch.randn(16, input_dim, generator=generator), dim=1)
    pre = F.linear(inputs - weights["pre_bias"], weights["weight"], weights["latent_bias"])
    samples = dict(inputs=inputs)
    for k in (1, 2, 4, 8):
        values, ids = pre.topk(k, dim=1)
        codes = F.normalize(torch.zeros_like(pre).scatter(1, ids, values).relu(), dim=1)
        samples[f"csrv2_linear_k{k}_scores"] = codes[:8] @ codes[8:].T
    save_file(samples, root / "canaries.safetensors")
    original = "a" * 64
    (root / "metadata.json").write_text(
        json.dumps(
            dict(
                name="csrv2_linear",
                input_dim=input_dim,
                output_dim=hidden_dim,
                similarity="cosine",
                checkpoint_sha256=original,
            )
        )
    )
    return dict(
        embedding_dim=input_dim,
        ks=[1, 2, 4, 8],
        linear=dict(
            head_dir=str(root),
            hidden_dim=hidden_dim,
            original_checkpoint_sha256=original,
            sha256=data.digest(root / "head.safetensors"),
            metadata_sha256=data.digest(root / "metadata.json"),
            canaries_sha256=data.digest(root / "canaries.safetensors"),
        ),
    )


@torch.inference_mode()
def test_safe_head_roundtrip_biases_canaries_and_cache_coordinates(tmp_path):
    """Loading preserves full latent coordinates and dense-cache input is not MRL-truncated."""
    cfg = fixture_config(tmp_path)
    sae, _ = linear.load_head(cfg, torch.device("cpu"))
    assert linear.verify_canaries(cfg, sae, torch.device("cpu"))["passed"]
    assert not sae.normalize and not any(p.requires_grad for p in sae.parameters())
    arrays = {
        ("dense", role): np.random.default_rng(i).normal(size=(7, 3)).astype(np.float32)
        for i, role in enumerate(data.ROLES)
    }
    q, blocks = data.representation(
        arrays, "dense", 2, sae, 4, torch.device("cpu"), sae_prepare_block_size=3
    )
    for role, actual in (("query", q), ("document", torch.cat([b.to_dense() for b in blocks]))):
        inputs = torch.from_numpy(arrays["dense", role])
        pre = F.linear(inputs - sae.pre_bias, sae.encoder.weight, sae.latent_bias)
        values, ids = pre.topk(2, dim=1)
        expected = F.normalize(torch.zeros_like(pre).scatter(1, ids, values).relu(), dim=1)
        torch.testing.assert_close(actual, expected)
        assert actual.shape == (7, 11) and (actual > 0).sum(1).max() <= 2
    path = tmp_path / "head.safetensors"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Changed linear head"):
        linear.load_head(cfg, torch.device("cpu"))


def test_linear_pareto_grid_and_distinct_quality_names():
    """Exactly six cases use the dense-base artifact and cannot overwrite released CSR results."""
    cfg = data.load_config(
        Path(__file__).parents[1] / "configs/performance/msmarco/linear_scoring.toml"
    )
    benchmark.validate_config(cfg)
    grid = benchmark.cases(cfg)
    assert len(grid) == 6 and {c["method"] for c in grid} == {"native_spmm"}
    assert [c["k"] for c in grid] == [2, 4, 8, 16, 32, 64]
    assert all(c["block_size"] == 1000000 for c in grid)
    assert benchmark.representation_name(cfg, grid[0]) == "csrv2_linear_k2"
    with pytest.raises(ValueError):
        benchmark.validate_config(dict(cfg, methods=["qwen_dense"]))


def test_controller_uses_inline_checks_without_repreparing_the_grid(tmp_path):
    """Use each existing worker once for timing and quality, without separate parent preflights."""
    config = Path(__file__).parents[1] / "configs/performance/msmarco/linear_scoring.toml"
    calls = []

    def fake_worker(cfg, case, path, preflight, reproduction):
        """Check worker mode and write minimal completed quality metadata."""
        assert not preflight and not reproduction
        calls.append(case["k"])
        path.write_text(json.dumps(dict(status="complete", case=case, quality=dict(k=case["k"]))))

    with (
        patch.object(benchmark, "worker", side_effect=fake_worker),
        patch.object(data, "RESULTS", tmp_path),
        patch.object(data, "provenance", return_value={}),
    ):
        linear.run(config)
    assert calls == [2, 4, 8, 16, 32, 64]
    state = json.loads(next(tmp_path.glob("E7/*/summary.json")).read_text())
    assert state["status"] == "complete" and len(state["quality"]) == state["quality_expected"] == 6


@pytest.mark.parametrize(
    "scope,method",
    [("scoring", "native_spmm"), ("search", "native_spmm"), ("search", "native_spgemm")],
)
def test_real_worker_uses_dense_base_and_keeps_quality_outside_scoring(tmp_path, scope, method):
    """Exercise actual linear scoring/search workers; only scoring owns canonical quality."""
    if method == "native_spgemm" and not torch.backends.mkl.is_available():
        pytest.skip("CSR x CSR CPU multiplication requires MKL; exercised on Linux before dispatch")
    head = fixture_config(tmp_path, input_dim=2560, hidden_dim=16)
    cfg = data.load_config(
        Path(__file__).parents[1] / "configs/performance/msmarco/linear_scoring.toml"
    )
    rows = [
        dict(id=f"{role}{i}", text=f"text{i}", task="fixture", role=role)
        for role, count in (("query", 4), ("document", 7))
        for i in range(count)
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    labels = tmp_path / "qrels.json"
    labels.write_text(json.dumps({f"query{i}": {f"document{i}": 1} for i in range(4)}))
    cfg.update(
        linear=head["linear"],
        manifest=str(manifest),
        qrels=str(labels),
        qrels_sha256=data.digest(labels),
        rankings_dir=str(tmp_path / "rankings"),
        device="cpu",
        require_a100_40gb=False,
        query_batch_size=4,
        search_rounds=2,
        search_warmup=1,
        preflight_batches=1,
        marker_pairs=1,
        ks=[2],
        scope=scope,
        selection_methods=["contiguous_topk"],
    )
    if scope == "search":
        for key in ("qrels", "qrels_sha256", "quality_batch_size", "rankings_dir"):
            cfg.pop(key, None)
    vectors = {
        ("dense", role): F.normalize(torch.randn(count, 2560), dim=1).numpy()
        for role, count in (("query", 4), ("document", 7))
    }
    path = tmp_path / "case.json"
    with (
        patch.object(data, "load_rows", return_value=rows),
        patch.object(data, "load_vectors", return_value=(vectors, ["fixture"])) as load,
        patch.object(data, "provenance", return_value={}),
    ):
        benchmark.worker(
            cfg,
            dict(
                method=method,
                k=2,
                selector="padded_row" if method == "native_spgemm" else "contiguous_topk",
                block_size=1000000,
            ),
            path,
            False,
            False,
        )
    assert load.call_args.args[2] == ("dense",)
    result = json.loads(path.read_text())
    assert result["status"] == "complete" and len(result["samples"]) == 2
    assert result["linear_canaries"]["passed"] and result["ranking_check"]["documents"] == 7
    if scope == "scoring":
        assert result["quality"]["queries"] == 4
        assert result["quality"]["representation"] == "csrv2_linear_k2"
        assert all("selection_ms" not in sample for sample in result["samples"])
    else:
        assert "quality" not in result
        assert all(
            "selection_ms" in sample and "merge_ms" in sample for sample in result["samples"]
        )


def test_linear_search_config_uses_existing_selector_and_no_quality_rerun():
    """The missing six cases use the same path as released CSRv2 full search."""
    cfg = data.load_config(
        Path(__file__).parents[1] / "configs/performance/msmarco/linear_search.toml"
    )
    benchmark.validate_config(cfg)
    assert cfg["scope"] == "search" and "qrels" not in cfg
    grid = benchmark.cases(cfg)
    assert len(grid) == 6 and all(c["selector"] == "contiguous_topk" for c in grid)
