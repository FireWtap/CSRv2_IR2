"""Check the unchanged corpus algorithm and lossless E7 manifest conversion."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "prepare_paper_corpus", Path(__file__).parents[1] / "scripts/prepare_paper_corpus.py"
)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
audit_spec = importlib.util.spec_from_file_location(
    "verify_paper_corpus", Path(__file__).parents[1] / "scripts/verify_paper_corpus.py"
)
audit = importlib.util.module_from_spec(audit_spec)
audit_spec.loader.exec_module(audit)


def write_rows(path, rows):
    """Write small original-format JSONL fixtures with literal Unicode text."""
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def source_fixture(tmp_path):
    """Build two original sources and a shuffled five-document output."""
    source = tmp_path / "source"
    source.mkdir()
    sources = [
        dict(task="A", unique_documents=6, unique_queries=1, sample_count=3),
        dict(task="B", unique_documents=4, unique_queries=1, sample_count=2),
    ]
    summary = dict(size=5, seed=42, sources=sources)
    (source / "manifest.json").write_text(json.dumps(summary))
    documents = [
        dict(id=str(i), text=f"  α\nDocument {i}  ", task=task, source_id=f"old-{i}", split="test")
        for i, task in enumerate(["A", "B", "A", "B", "A"])
    ]
    queries = [
        dict(id=f"{task}:0", text=f"query {task}", task=task, source_id="q0", split="test")
        for task in ("A", "B")
    ]
    write_rows(source / "corpus_1m.jsonl", documents)
    write_rows(source / "queries.jsonl", queries)
    return source, documents, queries


def test_original_is_unchanged_and_quotas_agree():
    """Attachment checksum and independent quota calculation match the original code."""
    original = prepare.original_module()
    assert len(original.SOURCES) == 11
    assert original.SOURCES[4].repository == "mteb/climate-fever"
    corpora = [
        original.Corpus(original.Source(name, name), Path(name), count, 1)
        for name, count in (("A", 7), ("B", 3), ("C", 2))
    ]
    original.allocate_samples(corpora, 5)
    independent = prepare.quotas(
        [dict(task=c.source.task, unique_documents=c.document_count) for c in corpora], 5
    )
    assert independent == {c.source.task: c.sample_count for c in corpora}
    assert sum(independent.values()) == 5


def test_original_sampling_replaces_cross_source_duplicates(tmp_path):
    """The attachment skips already-selected texts without shrinking a source quota."""
    original = prepare.original_module()
    path = tmp_path / "corpus.jsonl"
    write_rows(path, [dict(text=f"text{i}") for i in range(10)])
    corpus = original.Corpus(original.Source("A", "A"), path, 10, 0, sample_count=5)
    seen = {"text0", "text1", "text2"}
    sample = original.sample_corpus(corpus, original.random.Random(42), seen)
    assert len(sample) == 5 and not {x["text"] for x in sample} & {"text0", "text1", "text2"}


def test_manifest_preserves_every_original_text_id_and_order(tmp_path):
    """Adapting formats never changes whitespace, sampling, row order or role IDs."""
    source, documents, queries = source_fixture(tmp_path)
    output = tmp_path / "inputs"
    report = prepare.adapt(source, output, size=5)
    rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
    assert report["documents"] == 5 and report["queries"] == 2
    assert [r["text"] for r in rows] == [r["text"] for r in documents + queries]
    assert [r["id"] for r in rows] == [r["id"] for r in documents + queries]
    assert all(set(r) == {"id", "text", "role", "task"} for r in rows)
    report["input_hashes"] = {
        name: prepare.digest(tmp_path / name)
        for name in [
            "source/corpus_1m.jsonl",
            "source/queries.jsonl",
            "source/manifest.json",
            "inputs/manifest.jsonl",
        ]
    }
    (output / "verification.json").write_text(json.dumps(report))
    assert prepare.verify(tmp_path)["passed"]
    rows[0]["text"] += "changed"
    write_rows(output / "manifest.jsonl", rows)
    with pytest.raises(ValueError, match="changed"):
        prepare.verify(tmp_path)


@pytest.mark.parametrize("problem", ["duplicate", "order", "quota"])
def test_invalid_original_outputs_cannot_be_published(tmp_path, problem):
    """Reject wrong original quotas, repeated text and reordered document IDs."""
    source, documents, _ = source_fixture(tmp_path)
    if problem == "duplicate":
        documents[1]["text"] = documents[0]["text"]
    elif problem == "order":
        documents.reverse()
    else:
        documents[0]["task"] = "B"
    write_rows(source / "corpus_1m.jsonl", documents)
    with pytest.raises(ValueError):
        prepare.adapt(source, tmp_path / "inputs", size=5)
    assert not (tmp_path / "inputs/manifest.jsonl").exists()


def test_paper_configs_match_inputs_and_available_prompt_names():
    """New configs share merged artifacts, resolve all11 prompts and avoid fake qrels."""
    import tomllib

    from csrv2_repro.performance import benchmark, data

    root = Path(__file__).parents[1]
    configs = {
        name: tomllib.loads((root / f"configs/performance/paper/{name}.toml").read_text())
        for name in ("encoding", "reproduce", "native_scoring")
    }
    assert configs["encoding"]["merge_lora"]
    assert configs["encoding"]["encoding_order"] == "manifest"
    expected_prompts = {}
    for source in prepare.original_module().SOURCES:
        for role in data.ROLES:
            expected_prompts[source.task, role] = data.prompt_for(
                configs["encoding"], source.task, role
            )
    assert len(expected_prompts) == 22
    assert all(text for (task, role), text in expected_prompts.items() if role == "query")
    assert all(
        text is None for (task, role), text in expected_prompts.items() if role == "document"
    )
    assert configs["encoding"]["prompt_mode"] == "query"
    assert configs["encoding"]["document_prompt"] == ""
    for name in ("reproduce", "native_scoring"):
        cfg = configs[name]
        benchmark.validate_config(cfg, reproduction=name == "reproduce")
        assert "repeat_corpus_to" not in cfg and "qrels" not in cfg
        for field in ("manifest_sha256", "artifact_dir", "merge_lora", "encoding_order"):
            assert cfg[field] == configs["encoding"][field]
        assert all(
            data.prompt_for(cfg, task, role) == text
            for (task, role), text in expected_prompts.items()
        )
    assert len(benchmark.cases(configs["reproduce"])) == 11
    assert len(benchmark.cases(configs["native_scoring"])) == 10


def test_independent_sampling_replay_matches_original(tmp_path):
    """Independent quota/seed/replacement/shuffle replay matches a known original build."""
    original = prepare.original_module()
    source = tmp_path / "source"
    source.mkdir()
    counts = [dict(task="A", unique_documents=6), dict(task="B", unique_documents=4)]
    corpora = []
    for task, texts in (
        ("A", [f"text{i}" for i in range(6)]),
        ("B", ["text0", "text1", "other2", "other3"]),
    ):
        path = source / f"{task}.jsonl"
        write_rows(
            path,
            [
                dict(text=text, task=task, source_id=str(i), split="all")
                for i, text in enumerate(texts)
            ],
        )
        corpora.append(original.Corpus(original.Source(task, task), path, len(texts), 0))
    original.allocate_samples(corpora, 5)
    rng, used, selected = original.random.Random(42), set(), []
    for corpus in corpora:
        selected.extend(original.sample_corpus(corpus, rng, used))
    rng.shuffle(selected)
    expected = [audit.signature(record) for record in selected]
    sequence, quotas, replacements = audit.replay(tmp_path, counts, 5, 42)
    assert sequence == expected
    assert quotas == {c.source.task: c.sample_count for c in corpora}
    assert replacements == {c.source.task: c.duplicates_replaced for c in corpora}
    assert sequence != audit.replay(tmp_path, counts, 5, 43)[0]
    assert sequence != list(reversed(sequence))


def test_independent_raw_source_normalization_and_parquet(tmp_path):
    """Audit reconstructs title/text and dedup directly from both source formats."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    corpus = tmp_path / "train.parquet"
    pq.write_table(
        pa.table(
            {"_id": [1, 2, 3], "title": [" Title ", "Title", None], "text": [" body ", "body", " "]}
        ),
        corpus,
    )
    query = tmp_path / "queries.jsonl"
    write_rows(query, [dict(id="q", text=" query "), dict(id="q2", text="query")])
    source = dict(task="A", files=["corpus/train-00000.parquet", "queries.jsonl"])
    paths = dict(zip(source["files"], [corpus, query]))
    assert list(audit.canonical_rows(source, "document", paths)) == [
        dict(text="Title\nbody", task="A", source_id="1", split="train")
    ]
    assert list(audit.canonical_rows(source, "query", paths)) == [
        dict(text="query", task="A", source_id="q", split="all")
    ]


def test_independent_bundle_audit_rejects_bad_manifest(tmp_path):
    """Full-row inspection catches drift rather than trusting a successful old receipt."""
    source, _, _ = source_fixture(tmp_path)
    report = prepare.adapt(source, tmp_path / "inputs", size=5)
    health, sequence = audit.inspect_bundle(tmp_path, report)
    assert health["distinct_documents"] == len(sequence) == 5
    manifest = tmp_path / "inputs/manifest.jsonl"
    rows = list(audit.records(manifest))
    rows[0], rows[1] = rows[1], rows[0]
    write_rows(manifest, rows)
    with pytest.raises(ValueError, match="order"):
        audit.inspect_bundle(tmp_path, report)


@pytest.mark.parametrize("problem", ["failed_receipt", "seed", "quota", "empty", "id_gap"])
def test_reuse_rechecks_semantics_even_with_matching_hashes(tmp_path, problem):
    """A reused bundle must validate semantics as well as consistent file checksums."""
    source, documents, _ = source_fixture(tmp_path)
    output = tmp_path / "inputs"
    report = prepare.adapt(source, output, size=5)
    summary_path = source / "manifest.json"
    summary = json.loads(summary_path.read_text())
    manifest_path = output / "manifest.jsonl"
    rows = list(audit.records(manifest_path))
    if problem == "failed_receipt":
        report["passed"] = False
    elif problem == "seed":
        summary["seed"] = 43
    elif problem == "quota":
        summary["sources"][0]["sample_count"] -= 1
    elif problem == "empty":
        documents[0]["text"] = rows[0]["text"] = " "
    elif problem == "id_gap":
        documents[0]["id"] = rows[0]["id"] = "99"
    summary_path.write_text(json.dumps(summary))
    write_rows(source / "corpus_1m.jsonl", documents)
    write_rows(manifest_path, rows)
    files = [
        "source/corpus_1m.jsonl",
        "source/queries.jsonl",
        "source/manifest.json",
        "inputs/manifest.jsonl",
    ]
    report["input_hashes"] = {name: prepare.digest(tmp_path / name) for name in files}
    report["manifest_sha256"] = report["input_hashes"]["inputs/manifest.jsonl"]
    (output / "verification.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):
        prepare.verify(tmp_path)
