"""Regression checks for the isolated adapter merge and paired analysis."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from peft import LoraConfig
from transformers import BertConfig, BertModel
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder
from csrv2_repro.performance import encoding

spec = importlib.util.spec_from_file_location(
    "merge_diagnostic", Path(__file__).parents[1] / "scripts/diagnose_lora_merge.py"
)
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


@pytest.mark.parametrize("implementation", [diagnostic, encoding])
def test_integrated_adapter_merge_preserves_outputs(implementation):
    """Transformers-integrated adapters merge without requiring a PeftModel wrapper."""
    torch.manual_seed(42)
    model = BertModel(
        BertConfig(
            vocab_size=16,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
        )
    )
    model.add_adapter(LoraConfig(r=2, lora_alpha=4, target_modules=["query", "value"]))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.2)
    model.eval()
    tokens = torch.tensor([[1, 2, 3], [3, 4, 5]])
    with torch.inference_mode():
        expected = model(tokens).last_hidden_state
        assert implementation.merge_lora(model) == 2
        actual = model(tokens).last_hidden_state
    assert not implementation.adapter_layers(model)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="No LoRA"):
        implementation.merge_lora(model)


def test_paired_bootstrap_uses_batches_not_repeats():
    """Repeated measurements reduce within-batch noise without inflating sample count."""
    samples = [
        dict(condition=name, batch=batch, round=r, wall_ms=batch + offset)
        for r in range(3)
        for batch in range(5)
        for name, offset in (("base", 10), ("unmerged", 14), ("merged", 11))
    ]
    result = diagnostic.paired_summary(samples)
    assert result["independent_units"] == 5
    delta = result["paired_differences"]["unmerged_minus_merged"]
    assert delta["mean_ms"] == 3
    np.testing.assert_allclose(delta["ci95_ms"], [3, 3])
    with pytest.raises(ValueError, match="Incomplete"):
        diagnostic.paired_summary(samples[:-1])


def test_sparse_ties_are_reported_and_material_errors_fail():
    """A near-tied top-k feature may change support while preserving projection scores."""
    head = SparseAutoEncoder(input_dim=2, hidden_dim=2, k=1, k_aux=1).eval()
    with torch.no_grad():
        head.encoder.weight.copy_(torch.eye(2))
    reference = torch.tensor([[1.0, 1.000001]])
    actual = torch.tensor([[1.000001, 1.0]])
    check = diagnostic.check_output(actual, reference, head, 1)
    assert check["sparse_support_changed_rows"] == 1
    assert check["sparse_max_error"] > 1
    with pytest.raises(AssertionError):
        diagnostic.check_output(actual + 0.1, reference, head, 1)
