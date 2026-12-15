"""Artifact identity and interruption/resume tests using deterministic local inference."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from csrv2_repro.performance import data, encoding


class Encoder(torch.nn.Module):
    """Small encode-compatible backbone with deterministic text vectors."""

    def __init__(self):
        """Keep a real module so hooks and canonical encode plumbing can be exercised."""
        super().__init__()
        self.layer = torch.nn.Identity()
        self.seen = []

    def tokenize(self, texts):
        """Represent each text by its length and final character code."""
        return torch.tensor([[len(text), ord(text[-1]), 1] for text in texts]).float()

    def encode(self, texts, prompt, **kwargs):
        """Mirror the public ST encode contract without model downloads."""
        self.seen.append(tuple(texts))
        return self.layer(self.tokenize([(prompt or "") + text for text in texts]))


def fixture_config(tmp_path):
    """Create a real ordered manifest and tiny FP32 artifact configuration."""
    rows = [
        dict(id=str(i), text=f"{role}{i}", role=role, task="new_task")
        for role, count in (("query", 3), ("document", 5))
        for i in range(count)
    ]
    manifest = tmp_path / "inputs.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cfg = dict(
        run_name="encoding",
        manifest=str(manifest),
        artifact_dir=str(tmp_path / "artifact"),
        encoding_models=["dense"],
        dense=dict(model="fixture", revision="pinned"),
        dtype="float32",
        max_seq_length=512,
        padding_side="left",
        embedding_dim=3,
        prompt_mode="query",
        query_prompt="instruction:",
        document_prompt="",
        encoding_batch_size=2,
        encoding_k=2,
        encoding_warmup=0,
        marker_pairs=1,
        marker_overhead_limit=0.99,
        device="cpu",
    )
    return cfg, rows


def test_resume_and_independent_benchmark_name(tmp_path):
    """Committed vectors survive failure and are reused under a new benchmark run name."""
    cfg, rows = fixture_config(tmp_path)
    encoder = Encoder()
    original = encoding.encode_batch

    def interrupted(*args, **kwargs):
        """Interrupt after calibration and the first committed input batch."""
        journal = Path(cfg["artifact_dir"]) / "batches.jsonl"
        if journal.exists() and len(journal.read_text().splitlines()) == 1:
            raise RuntimeError("simulated interruption")
        return original(*args, **kwargs)

    with (
        patch.object(encoding, "load_backbone", return_value=(encoder, None)),
        patch.object(data, "provenance", return_value={}),
        patch.object(encoding, "encode_batch", side_effect=interrupted),
    ):
        with pytest.raises(RuntimeError, match="interruption"):
            encoding.run(cfg)
    root = Path(cfg["artifact_dir"])
    journal = encoding.read_journal(root / "batches.jsonl")
    assert len(journal) == 1 and journal[0]["stop"] == 2
    assert not (root / "metadata.json").exists()
    resumed = Encoder()
    with (
        patch.object(encoding, "load_backbone", return_value=(resumed, None)),
        patch.object(data, "provenance", return_value={}),
    ):
        result = encoding.run(cfg)
    assert result["complete"]
    assert result["pipeline_timing"]["logged_invocations_wall_seconds"] > 0
    assert [s["status"] for s in result["pipeline_timing"]["sessions"]] == ["failed", "complete"]
    assert ("query0", "query1") not in resumed.seen
    records = encoding.read_journal(root / "batches.jsonl")
    assert sum(x["texts"] for x in records) == 8
    read_cfg = {**cfg, "run_name": "different_search_name", "embedding_source": "encoded"}
    vectors, _ = data.load_vectors(read_cfg, rows, ("dense",))
    expected = Encoder().encode(
        ["document0", "document1", "document2", "document3", "document4"], ""
    )
    np.testing.assert_array_equal(vectors["dense", "document"], expected.numpy())
    changed = {**read_cfg, "query_prompt": "changed"}
    with pytest.raises(ValueError, match="settings"):
        data.load_vectors(changed, rows, ("dense",))


def test_startup_resume_guard(tmp_path):
    """The inline guard stops after one commit and verifies all saved model/role vectors."""
    from csrv2_repro.performance.encoding_check import check_resume

    cfg, _ = fixture_config(tmp_path)
    with (
        patch.object(encoding, "load_backbone", side_effect=lambda *args: (Encoder(), None)),
        patch.object(data, "provenance", return_value={}),
    ):
        checked = check_resume(cfg)
    assert checked["status"] == "passed"
    assert checked["texts_per_role"] == dict(query=3, document=3)
    assert set(checked["max_absolute_errors"].values()) == {0.0}
    resumed = Path(checked["artifacts"]) / "resumed"
    sessions = encoding.read_journal(resumed / "sessions.jsonl")
    assert [row["status"] for row in sessions] == ["checkpointed", "complete"]


def test_manifest_order_mixed_prompts_and_resume(tmp_path):
    """Mixed-source batches retain input order/prompts across an interrupted commit."""
    cfg, rows = fixture_config(tmp_path)
    cfg.update(encoding_order="manifest", merge_lora=True)
    for i, row in enumerate(rows):
        row["task"] = "A" if i % 2 else "other_source"
    Path(cfg["manifest"]).write_text("".join(json.dumps(row) + "\n" for row in rows))

    def instruction(_cfg, task, role):
        """Give sources different-length prompts so incorrect pairing changes vectors."""
        return f"{task}/{role}: "

    with (
        patch.object(encoding, "load_backbone", side_effect=lambda *args: (Encoder(), None)),
        patch.object(data, "provenance", return_value={}),
        patch.object(data, "prompt_for", side_effect=instruction),
    ):
        partial = encoding.run(cfg, batch_limit=1)
        assert not partial["complete"]
        result = encoding.run(cfg)
        assert result["complete"]
        arrays, _ = data.load_vectors({**cfg, "embedding_source": "encoded"}, rows, ("dense",))
        for role in data.ROLES:
            selected = [row for row in rows if row["role"] == role]
            expected = Encoder().encode(
                [instruction(cfg, row["task"], role) + row["text"] for row in selected], ""
            )
            np.testing.assert_array_equal(arrays["dense", role], expected.numpy())
        records = encoding.read_journal(Path(cfg["artifact_dir"]) / "batches.jsonl")
        assert {r["key"] for r in records} == {
            "dense/query/__manifest__",
            "dense/document/__manifest__",
        }
        for key in ("merge_lora", "encoding_order"):
            changed = {**cfg, key: False if key == "merge_lora" else "task"}
            with pytest.raises(ValueError, match="changed"):
                encoding.run(changed)


def test_mixed_prompt_reference_checks_each_original_instruction(tmp_path):
    """Marked mixed-prefix encoding agrees with the full public batch encode call."""
    cfg, _ = fixture_config(tmp_path)
    result = encoding.verify_batch(
        Encoder(), None, ["one", "two"], ["prefix: ", "longer prefix: "], cfg, torch.device("cpu")
    )
    assert result["canonical_max_error"] == 0
    assert result["marked_plain_max_error"] == 0


def test_merge_options_change_artifact_identity_but_not_legacy_defaults(tmp_path):
    """New merge/order settings cannot reuse an old completed encoding artifact."""
    cfg, rows = fixture_config(tmp_path)
    old = data.artifact_settings(cfg, rows)
    assert "merge_lora" not in old and "encoding_order" not in old
    new = data.artifact_settings({**cfg, "merge_lora": True, "encoding_order": "manifest"}, rows)
    assert new != old and new["merge_lora"] and new["encoding_order"] == "manifest"


def test_preflight_does_not_publish_or_allocate_corpus_arrays(tmp_path):
    """A bounded encoding check must not create a completed or resumable full run."""
    cfg, _ = fixture_config(tmp_path)
    with (
        patch.object(encoding, "load_backbone", return_value=(Encoder(), None)),
        patch.object(data, "provenance", return_value={}),
    ):
        result = encoding.run(cfg, preflight=True)
    root = Path(cfg["artifact_dir"])
    assert result["status"] == "preflight_passed"
    assert not list(root.glob("*.npy"))
    assert not (root / "encoding_state.json").exists()
    assert not (root / "metadata.json").exists()


def test_wrong_corpus_size_fails_before_model_loading(tmp_path):
    """A wrongly prepared manifest must not spend GPU time or allocate vector files."""
    cfg, _ = fixture_config(tmp_path)
    cfg["expected_documents"] = 1_000_000
    with patch.object(encoding, "load_backbone") as load:
        with pytest.raises(ValueError, match="expected_documents"):
            encoding.run(cfg)
    load.assert_not_called()


def test_corrupt_artifact_is_rejected(tmp_path):
    """A changed vector file cannot silently be used for a new benchmark."""
    cfg, rows = fixture_config(tmp_path)
    with (
        patch.object(encoding, "load_backbone", return_value=(Encoder(), None)),
        patch.object(data, "provenance", return_value={}),
    ):
        encoding.run(cfg)
    path = Path(cfg["artifact_dir"]) / "dense_document.npy"
    array = np.load(path, mmap_mode="r+")
    array[0, 0] += 1
    array.flush()
    with pytest.raises(ValueError, match="changed"):
        data.load_vectors({**cfg, "embedding_source": "encoded"}, rows, ("dense",))


def test_journal_partial_tail_and_invalid_progress(tmp_path):
    """Trim uncommitted tails but reject gaps, duplicate commits and corrupted complete lines."""
    path = tmp_path / "journal"
    row = dict(key="dense/query/task", offset=0, stop=2)
    path.write_text(json.dumps(row) + '\n{"key":')
    assert encoding.read_journal(path) == [row]
    assert path.read_text() == json.dumps(row) + "\n"
    with pytest.raises(ValueError, match="gap"):
        encoding.journal_progress([row, row])
    path.write_text("bad\n")
    with pytest.raises(ValueError, match="Corrupted"):
        encoding.read_journal(path)


def test_adapter_base_is_pinned_without_editing_source(tmp_path):
    """Resolve the adapter's unpinned base only in a separate local config copy."""
    source = tmp_path / "released"
    source.mkdir()
    original = '{"base_model_name_or_path":"unpinned","revision":null}'
    (source / "adapter_config.json").write_text(original)
    (source / "weights.safetensors").write_bytes(b"fixture")
    cfg = dict(csrv2=dict(model="adapter"), dense=dict(model="base"))
    with patch.object(
        encoding, "model_snapshot", side_effect=[str(source), "/pinned/base/snapshot"]
    ):
        target = Path(encoding.pinned_adapter(cfg, tmp_path / "output"))
    copied = json.loads((target / "adapter_config.json").read_text())
    assert copied["base_model_name_or_path"] == "/pinned/base/snapshot"
    assert (source / "adapter_config.json").read_text() == original
    assert (target / "weights.safetensors").is_symlink()


def test_adapter_directory_cannot_reuse_another_snapshot(tmp_path):
    """A preflight root must never make a later checkpoint load stale adapter files."""
    for name in ("A", "B"):
        source = tmp_path / name
        source.mkdir()
        (source / "adapter_config.json").write_text("{}")
        (source / "weights.safetensors").write_text(name)
    cfg = dict(csrv2=dict(model="A"), dense=dict(model="base"))
    with patch.object(
        encoding, "model_snapshot", side_effect=lambda spec: str(tmp_path / spec["model"])
    ):
        first = Path(encoding.pinned_adapter(cfg, tmp_path / "output"))
        second = Path(
            encoding.pinned_adapter({**cfg, "csrv2": dict(model="B")}, tmp_path / "output")
        )
        assert first != second
        assert (first / "weights.safetensors").read_text() == "A"
        assert (second / "weights.safetensors").read_text() == "B"
        (second / "weights.safetensors").unlink()
        (second / "weights.safetensors").symlink_to(first / "weights.safetensors")
        with pytest.raises(ValueError, match="Adapter link differs"):
            encoding.pinned_adapter({**cfg, "csrv2": dict(model="B")}, tmp_path / "output")


def test_nonfinite_sae_output_is_rejected():
    """Valid pre-head vectors must not hide an invalid sparse head."""
    from sentence_transformers import SentenceTransformer, models
    from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

    backbone = SentenceTransformer(
        modules=[models.BoW(["one", "two", "three"]), models.Normalize()], device="cpu"
    )
    sae = SparseAutoEncoder(input_dim=3, hidden_dim=8, k=2, k_aux=2).eval()
    with torch.no_grad():
        sae.encoder.weight.fill_(float("nan"))
    with torch.inference_mode(), pytest.raises(ValueError, match="Invalid SAE output"):
        encoding.encode_batch(
            backbone,
            sae,
            ["one two"],
            None,
            dict(encoding_batch_size=1, encoding_k=2, embedding_dim=3),
            torch.device("cpu"),
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_canonical_sentence_transformer_output(device):
    """Instrumentation must preserve real ST.encode outputs; CUDA also exercises module hooks."""
    from sentence_transformers import SentenceTransformer, models

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hook validation requires a GPU")
    backbone = SentenceTransformer(
        modules=[models.BoW(["one", "two", "three"]), models.Normalize()], device=device
    )
    texts = ["one two", "two three", "one"]
    expected = backbone.encode(texts, prompt="", batch_size=3, convert_to_tensor=True)
    cfg = dict(encoding_batch_size=3, encoding_k=2, embedding_dim=3)
    actual, stats = encoding.encode_batch(backbone, None, texts, None, cfg, torch.device(device))
    torch.testing.assert_close(actual, expected)
    assert stats["texts"] == 3 and stats["tokenization_wall_ms"] >= 0
    if device == "cuda":
        assert stats["model_forward_stream_ms"] >= 0


@pytest.mark.parametrize("merged", [False, True])
def test_transformer_lora_sae_equivalence(tmp_path, merged):
    """Exercise real local Transformer loading, active LoRA and SAE inference, without downloads."""
    from peft import LoraConfig, get_peft_model
    from sentence_transformers import SentenceTransformer, SparseEncoder, models
    from sentence_transformers.sparse_encoder.models import SparseAutoEncoder
    from transformers import BertConfig, BertModel, BertTokenizerFast

    torch.manual_seed(42)
    base = tmp_path / "base"
    base.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "one", "two", "three"]
    (base / "vocab.txt").write_text("\n".join(vocab))
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            max_position_embeddings=64,
        )
    ).save_pretrained(base)
    BertTokenizerFast(vocab_file=str(base / "vocab.txt")).save_pretrained(base)
    dense = SentenceTransformer(
        modules=[models.Transformer(str(base)), models.Pooling(8), models.Normalize()],
        device="cpu",
    )
    dense.save(str(tmp_path / "dense"), create_model_card=False)
    transformer = models.Transformer(str(base))
    transformer.auto_model = get_peft_model(
        transformer.auto_model,
        LoraConfig(r=2, lora_alpha=4, lora_dropout=0.1, target_modules=["query", "value"]),
    )
    # Nonzero B matrices ensure that silently dropping the adapter fails the comparison.
    with torch.no_grad():
        for name, parameter in transformer.auto_model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.2)
    head = SparseAutoEncoder(input_dim=8, hidden_dim=16, k=2, k_aux=4)
    reference = SparseEncoder(
        modules=[transformer, models.Pooling(8), models.Normalize(), head], device="cpu"
    )
    reference.save(str(tmp_path / "adapted"), create_model_card=False)
    cfg = dict(
        dense=dict(model="dense"),
        csrv2=dict(model="adapted"),
        dtype="float32",
        padding_side="left",
        max_seq_length=16,
        embedding_dim=8,
        encoding_batch_size=3,
        encoding_k=2,
    )
    if merged:
        cfg["merge_lora"] = True
    texts = ["one two", "one two three " * 20, "three"]
    reference.max_seq_length = 16
    reference.tokenizer.padding_side = "left"
    outputs, backbones = {}, {}
    with patch.object(
        encoding, "model_snapshot", side_effect=lambda spec: str(tmp_path / spec["model"])
    ):
        for name in ("dense", "csrv2"):
            backbone, sae = encoding.load_backbone(
                cfg, name, torch.device("cpu"), tmp_path / "loaded"
            )
            backbones[name] = backbone
            assert backbone.tokenizer.padding_side == "left"
            assert not backbone.training
            if sae is not None:
                if merged:
                    assert not encoding.adapter_layers(backbone)
                    assert backbone._performance_merge["merged_layers"] == 2
                else:
                    assert backbone[0].auto_model.active_adapters() == ["default"]
                    assert any("lora_B" in key for key, _ in backbone.named_parameters())
            for prompt in ("", "one: "):
                expected = backbone.encode(
                    texts, prompt=prompt, batch_size=3, convert_to_tensor=True
                )
                with torch.inference_mode():
                    actual, stats = encoding.encode_batch(
                        backbone, sae, texts, prompt, cfg, torch.device("cpu")
                    )
                torch.testing.assert_close(actual, expected)
                encoding.verify_batch(backbone, sae, texts, prompt, cfg, torch.device("cpu"))
                assert actual.dtype == torch.float32
                torch.testing.assert_close(actual.norm(dim=1), torch.ones(len(texts)))
                assert stats["texts_at_token_limit"] == 1
                outputs[name, prompt] = actual
                if sae is None:
                    continue
                for k in (2, 4, 8, 16):
                    expected_sparse = reference.encode(
                        texts,
                        prompt=prompt,
                        batch_size=3,
                        convert_to_tensor=True,
                        convert_to_sparse_tensor=False,
                        max_active_dims=k,
                    )
                    with torch.inference_mode():
                        recomposed = sae({"sentence_embedding": actual.clone()}, max_active_dims=k)[
                            "sentence_embedding"
                        ]
                    torch.testing.assert_close(recomposed, expected_sparse, atol=2e-5, rtol=1e-5)
                    assert bool((recomposed >= 0).all())
                    assert bool(((recomposed != 0).sum(dim=1) <= k).all())
                torch.testing.assert_close(actual, expected)
            encoding.verify_batch(
                backbone, sae, texts, ["one: ", "three: ", "two: "], cfg, torch.device("cpu")
            )
    assert not torch.allclose(outputs["dense", ""], outputs["csrv2", ""])
    rows = [
        dict(id=str(i), text=text, role=role, task="local")
        for role in ("query", "document")
        for i, text in enumerate(texts)
    ]
    manifest = tmp_path / "inputs.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cfg.update(
        run_name="local",
        manifest=str(manifest),
        artifact_dir=str(tmp_path / "artifacts"),
        encoding_models=["dense", "csrv2"],
        encoding_batch_size=2,
        encoding_warmup=0,
        marker_pairs=1,
        marker_overhead_limit=0.99,
        prompt_mode="query",
        query_prompt="one: ",
        document_prompt="",
        device="cpu",
    )
    with (
        patch.object(
            encoding, "model_snapshot", side_effect=lambda spec: str(tmp_path / spec["model"])
        ),
        patch.object(data, "provenance", return_value={}),
        patch.object(
            SparseAutoEncoder, "decode", side_effect=AssertionError("Inference must not decode")
        ),
    ):
        preflight = encoding.run(cfg, preflight=True)
        assert preflight["status"] == "preflight_passed"
        for name in ("dense", "csrv2"):
            resource = [
                x for x in preflight["probes"][name] if x.get("kind") == "token_limit_resource"
            ]
            assert len(resource) == 1 and resource[0]["texts_at_token_limit"] == 2
            assert any(x.get("kind") == "partial_batch" for x in preflight["probes"][name])
        assert not list(Path(cfg["artifact_dir"]).glob("*.npy"))
        result = encoding.run(cfg)
    assert result["complete"]
    vectors, _ = data.load_vectors({**cfg, "embedding_source": "encoded"}, rows)
    for name in ("dense", "csrv2"):
        for role, prompt in (("query", "one: "), ("document", "")):
            # BERT uses absolute positions: left-padding changes across batch sizes.
            # Use identical input batches when comparing the saved rows to ST.encode.
            expected = torch.cat(
                [
                    backbones[name].encode(
                        texts[start : start + 2],
                        prompt=prompt,
                        batch_size=2,
                        convert_to_tensor=True,
                    )
                    for start in range(0, len(texts), 2)
                ]
            )
            np.testing.assert_allclose(vectors[name, role], expected.numpy(), atol=1e-6, rtol=1e-5)
