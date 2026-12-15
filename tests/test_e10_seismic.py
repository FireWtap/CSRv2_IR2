"""Check exact-reference evaluation, export identity and the optional native API."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse

from csrv2_repro import e10_seismic as e10


def test_ties_zeros_and_missing_results() -> None:
    """Allow alternative cutoff IDs but penalize missing strict winners and short lists."""
    documents = sparse.csr_matrix(np.array([[1], [0.5], [0.5], [0]], dtype=np.float32))
    query = sparse.csr_matrix(np.ones((1, 1), dtype=np.float32))
    reference = e10.exact_reference(documents, query, 2)[0]
    # Document 2 is a valid replacement for document 1 at the cutoff.
    result = [("q", 1.0, "0"), ("q", 0.5, "2")]
    assert (
        e10.retrieval_metrics(documents, query, reference, result, 2)["tie_aware_recall_at_10"] == 1
    )
    result = [("q", 0.5, "1"), ("q", 0.5, "2")]
    assert (
        e10.retrieval_metrics(documents, query, reference, result, 2)["tie_aware_recall_at_10"]
        == 0.5
    )
    assert e10.retrieval_metrics(documents, query, reference, [], 2)["tie_aware_recall_at_10"] == 0
    zero = sparse.csr_matrix((1, 1), dtype=np.float32)
    reference = e10.exact_reference(documents, zero, 2)[0]
    result = [("q", 0.0, "2"), ("q", 0.0, "3")]
    assert (
        e10.retrieval_metrics(documents, zero, reference, result, 2)["tie_aware_recall_at_10"] == 1
    )
    with pytest.raises(ValueError, match="duplicate"):
        e10.retrieval_metrics(documents, zero, reference, [result[0], result[0]], 2)


def test_reference_matches_dense() -> None:
    """Check sparse FP32 reference scores against a direct dense product."""
    rng = np.random.default_rng(7)
    docs = rng.random((31, 8), dtype=np.float32)
    queries = rng.random((4, 8), dtype=np.float32)
    refs = e10.exact_reference(sparse.csr_matrix(docs), sparse.csr_matrix(queries), 10)
    scores = queries @ docs.T
    for i, reference in enumerate(refs):
        assert set(reference["ids"]) == set(np.argsort(-scores[i])[:10])
        assert reference["cutoff"] == pytest.approx(np.sort(scores[i])[-10])


@pytest.fixture
def exported(tmp_path: Path) -> tuple[dict, Path]:
    """Exercise real SAE export plumbing with a tiny deterministic head and fake caches."""
    import torch
    from sentence_transformers.sparse_encoder.models import SparseAutoEncoder
    from csrv2_repro.performance import data as e7

    class Head(torch.nn.Module):
        """Small positive projection retaining the requested active coordinates."""

        def __init__(self) -> None:
            """Use fixed weights so export and reference results are reproducible."""
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(1, 25).reshape(8, 3).float())

        def forward(self, features: dict, max_active_dims: int) -> dict:
            """Return TopK activations in the same dictionary format as the released head."""
            scores = features["sentence_embedding"] @ self.weight.T
            values, ids = scores.topk(max_active_dims, dim=1)
            return {"sentence_embedding": torch.zeros_like(scores).scatter_(1, ids, values)}

    cfg = dict(
        run_name="fixture",
        task="SciFact",
        split="test",
        dtype="float32",
        max_seq_length=512,
        padding_side="left",
        prompt_mode="both",
        embedding_dim=3,
        cache_root=str(tmp_path),
        prepare_batch_size=5,
        active_features=[2],
        top_n=10,
        threads=1,
        warmup_queries=2,
        search_rounds=2,
        heap_factors=[0.7],
        seed=42,
        index=dict(
            n_postings=100,
            centroid_fraction=0.1,
            min_cluster_size=2,
            summary_energy=1.0,
            max_fraction=1.5,
        ),
        csrv2=dict(model="fixture", revision="fixture", cache_run="fixture"),
    )
    rng = np.random.default_rng(42)
    docs = rng.random((20, 3), dtype=np.float32)
    docs[-1] = 0
    queries = rng.random((3, 3), dtype=np.float32)
    queries[-1] = 0
    rows = [
        dict(id=str(i), task="SciFact", role=role, text=f"{role}{i}")
        for role, count in (("query", len(queries)), ("document", len(docs)))
        for i in range(count)
    ]
    arrays = {("csrv2", "document"): docs, ("csrv2", "query"): queries}
    with (
        patch.object(e7, "load_rows", return_value=rows),
        patch.object(e7, "load_cached", return_value=(arrays, ["fixture.npy"])),
        patch.object(SparseAutoEncoder, "load", return_value=Head()),
    ):
        e10.export_vectors(cfg, tmp_path, "cpu")
    return cfg, tmp_path


def test_export_identity(exported: tuple[dict, Path]) -> None:
    """Keep document IDs, nonzeros, unit norms and manifest hashes aligned."""
    cfg, root = exported
    metadata = json.loads((root / "export.json").read_text())
    assert metadata["complete"]
    assert metadata["manifest_sha256"] == e10.digest(root / "manifest.jsonl")
    matrix = sparse.load_npz(root / "k2" / "document.npz")
    assert matrix.shape == (20, 8) and matrix.nnz == 38
    rows = [json.loads(line) for line in (root / "k2" / "documents.jsonl").read_text().splitlines()]
    assert [row["id"] for row in rows] == list(range(20))
    for i, row in enumerate(rows):
        restored = np.zeros(8, dtype=np.float32)
        for key, value in row["vector"].items():
            restored[int(key)] = value
        np.testing.assert_array_equal(restored, matrix[i].toarray().ravel())
    with pytest.raises(FileExistsError):
        e10.export_vectors(cfg, root, "cpu")
    cfg["repeat_corpus_to"] = 1_000_000
    with pytest.raises(ValueError, match="repetition"):
        e10.validate_config(cfg)


def test_native_seismic(exported: tuple[dict, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the real Linux binding, including a zero query and numeric feature IDs."""
    pytest.importorskip("seismic")
    cfg, root = exported
    monkeypatch.setattr(e10, "RESULTS", root / "results")
    e10.run_search(cfg, root)
    result = json.loads((root / "results" / "E10" / "fixture" / "summary.json").read_text())
    assert result["complete"] and result["index_document_dtype"] == "float16"
    width = result["widths"][0]
    assert width["documents"] == 20 and width["queries"] == 3 and width["zero_queries"] == 1
    measurement = width["measurements"][0]
    assert len(measurement["samples_ms"]) == 6
    assert 0 <= measurement["tie_aware_recall_at_10"] <= 1
    from seismic import SeismicIndex, get_seismic_string

    index = SeismicIndex.load(str(root / "k2" / "index.index.seismic"))
    assert (
        index.search(
            "unknown",
            np.array(["9999"], dtype=get_seismic_string()),
            np.array([1.0], dtype=np.float32),
            k=10,
            query_cut=1,
            heap_factor=0.7,
        )
        == []
    )
