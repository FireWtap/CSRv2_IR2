"""Guard inference semantics that differ between the three portable heads."""

import json
import hashlib

import pytest
import torch
from safetensors.torch import save_file
from csrv2_repro.handoff_inference import FrozenHead, load_head


def test_sparse_head_preserves_feature_ids_and_bias_order():
    model = FrozenHead(
        "csrv2_linear",
        {
            "weight": torch.tensor([[1.0, 0.0], [0.0, 2.0], [-1.0, 0.0]]),
            "pre_bias": torch.tensor([1.0, 0.0]),
            "latent_bias": torch.tensor([0.0, 1.0, 0.0]),
        },
    )
    x = torch.tensor([[3.0, 2.0], [-2.0, 0.0]])
    assert torch.equal(model.encode(x, 1), torch.tensor([[0.0, 5.0, 0.0], [0.0, 0.0, 3.0]]))
    assert torch.equal(model.encode(x, 3), torch.tensor([[2.0, 5.0, 0.0], [0.0, 1.0, 3.0]]))


def test_mrl_untrained_intermediate_prefix_is_valid_and_not_topk():
    model = FrozenHead("linear_mrl", {"weight": torch.eye(4)})
    x = torch.tensor([[1.0, -2.0, 3.0, 100.0]])
    assert torch.equal(model.encode(x, 3), torch.tensor([[1.0, -2.0, 3.0, 0.0]]))
    assert torch.equal(model.encode(x, 4), x)


def test_splade_prunes_log_relu_and_does_not_normalize_scores():
    model = FrozenHead("linear_splade", {"weight": torch.eye(3), "bias": torch.ones(3)})
    x = torch.tensor([[0.0, 2.0, -2.0]])
    z = model.encode(x, 2)
    torch.testing.assert_close(z, torch.tensor([[2.0, 4.0, 1.0]]).log())
    torch.testing.assert_close(model.similarity(z, 2 * z), 2 * (z * z).sum().reshape(1, 1))


def test_mrl_similarity_is_cosine_and_handles_zero_vectors():
    model = FrozenHead("linear_mrl", {"weight": torch.eye(2)})
    x = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    assert torch.equal(model.similarity(x, x * 2), torch.tensor([[1.0, 0.0], [0.0, 0.0]]))


@pytest.mark.parametrize("k", [0, -1, 3, 1.5, True, None])
def test_invalid_k_rejected(k):
    model = FrozenHead("linear_mrl", {"weight": torch.eye(2)})
    with pytest.raises(ValueError):
        model.encode(torch.ones(1, 2), k)


def test_load_checks_tensor_checksum(tmp_path):
    path = tmp_path / "head.safetensors"
    save_file({"weight": torch.eye(2)}, path)
    metadata = {
        "name": "linear_mrl",
        "inference_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    assert torch.equal(load_head(tmp_path).encode(torch.ones(1, 2), 1), torch.tensor([[1.0, 0.0]]))
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_head(tmp_path)
