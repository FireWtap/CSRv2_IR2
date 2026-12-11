"""Production LoRA merging must preserve outputs and remove adapter wrappers."""

import pytest
import torch
from peft import LoraConfig
from transformers import BertConfig, BertModel
from csrv2_repro.performance import encoding


def test_integrated_adapter_merge_preserves_outputs():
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
        assert encoding.merge_lora(model) == 2
        actual = model(tokens).last_hidden_state
    assert not encoding.adapter_layers(model)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="No LoRA"):
        encoding.merge_lora(model)
