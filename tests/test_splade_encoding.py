"""Verify ordered sparse persistence and fail-closed resume without a GPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from csrv2_repro.performance import splade_encoding as encoding


def test_checkpoint_lazy_pooling_dimension():
    """SPLADEv3's null pooling width is filled by forward, without changing weights."""
    import torch
    from sentence_transformers.sparse_encoder.models import SpladePooling

    class Model(list):
        """Expose the real pooling metadata contract with a small fake MLM."""

        max_active_dims = None

        def get_sentence_embedding_dimension(self):
            """Read the same last-module dimension as SparseEncoder."""
            return self[-1].get_sentence_embedding_dimension()

    model = Model([SimpleNamespace(get_sentence_embedding_dimension=lambda: 5), SpladePooling()])
    assert encoding.validate_model(model, 5)["initial_pooling_width"] is None
    result = model[-1](
        {"token_embeddings": torch.ones(2, 3, 5), "attention_mask": torch.ones(2, 3)}
    )
    assert result["sentence_embedding"].shape == (2, 5)
    assert encoding.validate_model(model, 5)["initial_pooling_width"] == 5
    with pytest.raises(ValueError):
        encoding.validate_model(model, 6)
    model.max_active_dims = 2
    with pytest.raises(ValueError):
        encoding.validate_model(model, 5)


def test_ordered_shards_partial_batch_and_resume(tmp_path, monkeypatch):
    """Retain vocabulary coordinates and row IDs across shard boundaries and a resume."""
    rows = [dict(id=str(i), text=str(i)) for i in range(11)]
    calls = []

    def encode(_model, texts, _role, _batch):
        """Return distinguishable row values at original vocabulary positions."""
        calls.extend(texts)
        values = np.array([int(t) + 1 for t in texts], dtype=np.float32)
        matrix = sparse.csr_matrix(
            (values, (np.arange(len(texts)), np.full(len(texts), 17))), shape=(len(texts), 20)
        )
        return matrix, dict(wall_ms=1.0)

    monkeypatch.setattr(encoding, "encode_batch", encode)
    cfg = dict(shard_rows=4, encoding_batch_size=3, embedding_dim=20)
    result = encoding.export_role(None, rows, "document", tmp_path, cfg)
    restored = sparse.vstack([sparse.load_npz(p) for p in sorted(tmp_path.glob("*.npz"))])
    assert restored.shape == (11, 20)
    np.testing.assert_array_equal(restored.toarray()[:, 17], np.arange(1, 12))
    assert calls == [str(i) for i in range(11)]
    calls.clear()
    assert encoding.export_role(None, rows, "document", tmp_path, cfg) == result
    assert not calls
    with pytest.raises(ValueError, match="identity"):
        encoding.saved_shard(tmp_path, 0, list(reversed(rows[:4])), 20)
    path = tmp_path / "0000000.npz"
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="identity"):
        encoding.saved_shard(tmp_path, 0, rows[:4], 20)


def test_orphan_payload_is_not_a_committed_shard(tmp_path):
    """Interrupted writes without a final journal entry must be recomputed."""
    sparse.save_npz(tmp_path / "0000000.npz", sparse.eye(2, dtype=np.float32, format="csr"))
    assert encoding.saved_shard(tmp_path, 0, [dict(id="0"), dict(id="1")], 2) is None


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_reject_invalid_weights(value):
    """Stored payloads contain only positive finite FP32 entries."""
    matrix = sparse.csr_matrix(([value], ([0], [1])), shape=(1, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Invalid"):
        encoding.checked_csr(matrix, 1, 3)


def test_saved_shape_is_checked_even_when_hash_matches(tmp_path):
    """Hashes alone cannot certify the expected role length or vocabulary width."""
    path = tmp_path / "0000000.npz"
    sparse.save_npz(path, sparse.eye(2, dtype=np.float32, format="csr"))
    (tmp_path / "0000000.json").write_text(
        json.dumps(
            dict(
                file=path.name,
                sha256=encoding.data.digest(path),
                ids=["a", "b"],
            )
        )
    )
    with pytest.raises(ValueError, match="Invalid"):
        encoding.saved_shard(tmp_path, 0, [dict(id="a"), dict(id="b")], 3)
