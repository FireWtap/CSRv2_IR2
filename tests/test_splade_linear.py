"""Check Samuele's latent adapter and native timing integration without training or GPU use."""

import io
import json
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save
from torch.nn import functional as F

from csrv2_repro.performance import benchmark, data, splade_linear


def fixture_config(root):
    """Build a hash-bound portable archive with an independently calculated raw-dot canary."""
    rng = torch.Generator().manual_seed(7)
    weights = dict(weight=torch.randn(11, 2560, generator=rng), bias=torch.linspace(-1, 1, 11))
    inputs = F.normalize(torch.randn(16, 2560, generator=rng), dim=1)
    codes = torch.log1p(torch.relu(inputs @ weights["weight"].T + weights["bias"]))
    values, ids = codes.topk(2, dim=1)
    codes = torch.zeros_like(codes).scatter(1, ids, values)
    tensors = save(weights)
    import hashlib

    checksum = hashlib.sha256(tensors).hexdigest()
    meta = dict(
        name="linear_splade",
        similarity="dot_product",
        input_dim=2560,
        output_dim=11,
        checkpoint_sha256="original",
        inference_sha256=checksum,
    )
    archive_path = root / "bundle.tar"
    with tarfile.open(archive_path, "w") as archive:
        for name, payload in {
            "linear_splade/head.safetensors": tensors,
            "linear_splade/metadata.json": json.dumps(meta).encode(),
            "canaries.safetensors": save(
                dict(inputs=inputs, linear_splade_k2_scores=codes[:8] @ codes[8:].T)
            ),
        }.items():
            member = tarfile.TarInfo("bundle/" + name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    cfg = dict(
        embedding_dim=2560,
        ks=[2],
        prepare_batch_size=3,
        linear=dict(
            archive=str(archive_path),
            archive_sha256=data.digest(archive_path),
            sha256=checksum,
            hidden_dim=11,
            original_checkpoint_sha256="original",
        ),
    )
    return cfg, inputs, codes


@torch.inference_mode()
def test_head_canaries_raw_scale_and_chunk_order(tmp_path):
    """Chunked preparation preserves raw SPLADE codes rather than using the cosine SAE path."""
    cfg, inputs, expected = fixture_config(tmp_path)
    vectors = {("dense", role): inputs.numpy() for role in data.ROLES}
    with patch.object(data, "load_vectors", return_value=(vectors, [])):
        q, blocks, _, info = splade_linear.representation(cfg, [], 2, torch.device("cpu"))
    torch.testing.assert_close(q, expected)
    torch.testing.assert_close(blocks[0].to_dense(), expected)
    assert len(blocks) == 1 and blocks[0].shape == (16, 11)
    assert info["canaries"]["passed"] and info["normalization"] == "none"
    assert not torch.allclose(q.norm(dim=1), torch.ones(16))
    with pytest.raises(ValueError, match="identity"):
        splade_linear.load_head(dict(cfg, embedding_dim=3), torch.device("cpu"))
    path = Path(cfg["linear"]["archive"])
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="archive"):
        splade_linear.load_head(cfg, torch.device("cpu"))


def test_linear_splade_six_case_grid_matches_existing_csr_linear():
    """The new model changes only the head/scoring rule, not the existing latency protocol."""
    root = Path(__file__).parents[1] / "configs/performance/msmarco"
    cfg = data.load_config(root / "splade_linear_search.toml")
    old = data.load_config(root / "linear_search.toml")
    benchmark.validate_config(cfg)
    assert benchmark.cases(cfg) == benchmark.cases(old)
    for key in (
        "manifest_sha256",
        "artifact_dir",
        "dense",
        "query_prompt",
        "document_prompt",
        "scope",
        "search_rounds",
        "search_warmup",
        "query_batch_size",
    ):
        assert cfg[key] == old[key]
    assert benchmark.representation_name(cfg, benchmark.cases(cfg)[0]) == "linear_splade_k2"
    with pytest.raises(ValueError):
        benchmark.validate_config(dict(cfg, methods=["csrv2_kernel"]))


@pytest.mark.parametrize("method", ["native_spmm", "native_spgemm"])
def test_real_worker_search_and_untimed_quality(tmp_path, method):
    """Exercise native scoring, exact ranking checks and qrel evaluation through the real worker."""
    if method == "native_spgemm" and not torch.backends.mkl.is_available():
        pytest.skip("CSR x CSR CPU multiplication requires MKL; exercised on Linux before dispatch")
    head, inputs, _ = fixture_config(tmp_path)
    cfg = data.load_config(
        Path(__file__).parents[1] / "configs/performance/msmarco/splade_linear_search.toml"
    )
    rows = [
        dict(id=f"{role}{i}", text="fixture", role=role, task="fixture")
        for role, count in (("query", 4), ("document", 7))
        for i in range(count)
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    labels = tmp_path / "qrels.json"
    labels.write_text(json.dumps({f"query{i}": {f"document{i}": 1} for i in range(4)}))
    cfg.update(
        head,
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
        always_mark=True,
    )
    vectors = {
        ("dense", role): inputs[:count].numpy() for role, count in (("query", 4), ("document", 7))
    }
    if method == "native_spgemm":
        for key in ("qrels", "qrels_sha256", "rankings_dir", "quality_batch_size"):
            cfg.pop(key, None)
    path = tmp_path / "case.json"
    with (
        patch.object(data, "load_rows", return_value=rows),
        patch.object(data, "load_vectors", return_value=(vectors, [])) as loader,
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
    result = json.loads(path.read_text())
    assert loader.call_args.args[2] == ("dense",)
    assert result["status"] == "complete" and len(result["samples"]) == 2
    assert result["normalization"] == "none" and result["similarity"] == "dot"
    if method == "native_spmm":
        assert result["quality"]["representation"] == "linear_splade_k2"
    else:
        assert "quality" not in result
    assert all("selection_ms" in sample for sample in result["samples"])
