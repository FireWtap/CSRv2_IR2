"""Audit actual FP16 saved-ranking relevance independently of GPU search."""

import json
from unittest.mock import patch

import pytest

from csrv2_repro.performance import data
from csrv2_repro.performance.flash_retrieve.quality import evaluate


def test_saved_ranks_use_actual_order_and_reject_corruption(tmp_path):
    """Known labels/ranks yield MRR and nDCG exactly; a changed file must fail its checksum."""
    rows = [dict(id="q", role="query"), *[dict(id=str(i), role="document") for i in range(10)]]
    qrels = tmp_path / "qrels.json"
    qrels.write_text(json.dumps({"q": {"1": 1}}))
    cfg = dict(
        manifest_sha256="fixture",
        qrels=str(qrels),
        qrels_sha256=data.digest(qrels),
        documents=10,
        top_n=10,
        ks=[2],
    )
    path = tmp_path / "rankings_k2.jsonl"
    path.write_text(
        json.dumps(dict(qid="q", corpus_row_ids=list(range(10)), scores=[0] * 10)) + "\n"
    )
    case = dict(
        status="complete",
        document_dtype="float16",
        provenance=dict(config=cfg),
        rankings=dict(file=path.name, queries=1, sha256=data.digest(path)),
    )
    (tmp_path / "case_k2.json").write_text(json.dumps(case))
    with patch.object(data, "load_rows", return_value=rows):
        result = evaluate(cfg, tmp_path)
        assert result["quality"]["2"]["metrics"]["mrr_at_10"] == 0.5
        assert result["quality"]["2"]["metrics"]["ndcg_at_10"] == pytest.approx(0.6309297536)
        assert result["document_dtype"] == "float16"
        path.write_text(path.read_text() + "\n")
        with pytest.raises(ValueError, match="Changed"):
            evaluate(cfg, tmp_path)
