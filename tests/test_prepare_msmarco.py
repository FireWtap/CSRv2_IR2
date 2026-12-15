"""Validate the sampling policy and source/artifact identity on a tiny official-format fixture."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "prepare_msmarco_corpus", Path(__file__).parents[1] / "scripts/prepare_msmarco_corpus.py"
)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


@pytest.fixture
def source(tmp_path):
    """Keep shared positives, multiple positives and meaningful text whitespace."""
    root = tmp_path / "source"
    root.mkdir()
    (root / "collection.tsv").write_text(
        "".join(f"{i}\t passage {i} with spaces  \n" for i in range(20))
    )
    (root / "queries.dev.small.tsv").write_text("20\tsecond query\n3\tfirst query\n")
    (root / "qrels.dev.small.tsv").write_text("3 0 1 1\n3 0 9 1\n20 0 9 1\n")
    return root


def test_protected_uniform_sample_is_reproducible():
    """Protect every relevant ID while selecting exactly the requested unique population."""
    required = {"1", "9"}
    actual = prepare.select_documents(required, corpus_size=20, size=8)
    repeated = prepare.select_documents(required, corpus_size=20, size=8)
    np.testing.assert_array_equal(actual, repeated)
    assert len(actual) == len(set(actual)) == 8
    assert {1, 9}.issubset(actual)
    expected_background = np.random.Generator(np.random.PCG64(42)).choice(
        [i for i in range(20) if i not in (1, 9)], size=6, replace=False
    )
    np.testing.assert_array_equal(actual, np.sort(np.r_[1, 9, expected_background]))
    np.testing.assert_array_equal(prepare.select_documents(required, 20, 20), np.arange(20))
    with pytest.raises(ValueError):
        prepare.select_documents(required, 20, 1)
    with pytest.raises(ValueError):
        prepare.select_documents({"21"}, 20, 8)


def test_manifest_roundtrip_and_reader(source, tmp_path):
    """A full build validates every selected text and remains compatible with the encoder."""
    from csrv2_repro.performance.data import load_rows

    output = tmp_path / "dataset"
    report = prepare.build(source, output, corpus_size=20, expected_queries=2, size=8)
    assert report["valid"] and report["known_relevant_coverage"] == 1
    assert report["required_passages"] == 2 and report["qrels"] == 3
    assert prepare.validate(source, output, 20, 2, 8) == report
    rows = load_rows({"manifest": str(output / "manifest.jsonl")})
    assert len(rows) == 10 and [r["id"] for r in rows[:2]] == ["3", "20"]
    assert all(r["text"].startswith(" ") and r["text"].endswith("  ") for r in rows[2:])
    with pytest.raises(ValueError, match="checksum"):
        load_rows({"manifest": str(output / "manifest.jsonl"), "manifest_sha256": "wrong"})
    with pytest.raises(FileExistsError):
        prepare.build(source, output, 20, 2, 8)


@pytest.mark.parametrize("mutation", ["text", "extra", "qrels", "ids"])
def test_output_corruption_fails_validation(source, tmp_path, mutation):
    """Changed text/IDs/labels and extra rows cannot pass the pre-encoding gate."""
    output = tmp_path / "dataset"
    prepare.build(source, output, 20, 2, 8)
    path = output / "manifest.jsonl"
    if mutation == "text":
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1]["text"] = "changed"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif mutation == "extra":
        with path.open("a") as stream:
            stream.write('{"id":"extra"}\n')
    elif mutation == "qrels":
        (output / "qrels.json").write_text("{}")
    else:
        (output / "passage_ids.txt").write_text("0\n")
    with pytest.raises(ValueError):
        prepare.validate(source, output, 20, 2, 8)


def test_duplicate_or_missing_source_passages_are_rejected(source, tmp_path):
    """Verify the complete source ID range, even for passages outside the selected set."""
    path = source / "collection.tsv"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-1]) + lines[0])
    with pytest.raises(ValueError, match="Duplicate"):
        prepare.build(source, tmp_path / "dataset", 20, 2, 8)
    assert not (tmp_path / "dataset").exists()


def test_queries_without_relevance_labels_are_rejected(source, tmp_path):
    """Never silently drop queries or publish evaluation queries with lost judgments."""
    (source / "qrels.dev.small.tsv").write_text("3 0 1 1\n")
    with pytest.raises(ValueError, match="no known relevant"):
        prepare.build(source, tmp_path / "dataset", 20, 2, 8)
