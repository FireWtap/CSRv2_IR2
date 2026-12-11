"""Run the unchanged CSRv2 corpus builder, then freeze our ordered E7 inputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, try_to_load_from_cache

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "src/csrv2_repro/performance/csrv2_corpus/build_corpus_1m.py"
SIZE, SEED = 1_000_000, 42


def digest(path: Path) -> str:
    """Hash files incrementally, including multi-gigabyte source corpora."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def original_module():
    """Read the source list/helpers from the attachment without running its CLI."""
    receipt = json.loads(ORIGINAL.with_name("SOURCE.json").read_text())
    if digest(ORIGINAL) != receipt["sha256"]:
        raise ValueError("Original corpus builder checksum differs")
    spec = importlib.util.spec_from_file_location("original_csrv2_corpus", ORIGINAL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclass resolves annotations through this entry.
    spec.loader.exec_module(module)
    return module


def source_revisions(module) -> list[dict]:
    """Record current source commits; detect changes while the unmodified script runs."""
    api = HfApi()
    sources = []
    for source in module.SOURCES:
        info = api.dataset_info(source.repository)
        files = [x.rfilename for x in info.siblings if module.is_data_file(x.rfilename)]
        if not any(x.startswith("corpus") for x in files):
            raise ValueError(f"No corpus files at {source.repository}")
        if not any(x.startswith("queries") for x in files):
            raise ValueError(f"No query files at {source.repository}")
        sources.append(
            dict(task=source.task, repository=source.repository, revision=info.sha, files=files)
        )
    return sources


def quotas(sources: list[dict], size: int) -> dict[str, int]:
    """Independently recompute the script's proportional largest-remainder quotas."""
    total = sum(source["unique_documents"] for source in sources)
    if total < size or total <= 0:
        raise ValueError("Too few unique source documents")
    counts = {s["task"]: size * s["unique_documents"] // total for s in sources}
    order = sorted(sources, key=lambda s: size * s["unique_documents"] % total, reverse=True)
    for source in order[: size - sum(counts.values())]:
        counts[source["task"]] += 1
    return counts


def adapt(source: Path, output: Path, size: int = SIZE) -> dict:
    """Copy documents/queries into four-field rows, preserving text and original order."""
    summary = json.loads((source / "manifest.json").read_text())
    expected = quotas(summary["sources"], size)
    if summary["size"] != size or any(
        s["sample_count"] != expected[s["task"]] for s in summary["sources"]
    ):
        raise ValueError("Original summary has incorrect size or sampling quotas")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.jsonl"
    temporary = output / "manifest.tmp"
    seen_texts, query_ids = set(), set()
    counts = {"document": Counter(), "query": Counter()}
    with temporary.open("w", encoding="utf-8") as target:
        for role, filename in (("document", "corpus_1m.jsonl"), ("query", "queries.jsonl")):
            with (source / filename).open(encoding="utf-8") as stream:
                for position, line in enumerate(stream):
                    record = json.loads(line)
                    text, task, identity = record["text"], record["task"], record["id"]
                    if not isinstance(text, str) or not text.strip() or task not in expected:
                        raise ValueError("Empty text or unknown source task")
                    if role == "document":
                        if identity != str(position) or text in seen_texts:
                            raise ValueError("Duplicate document text or changed document order")
                        seen_texts.add(text)
                    else:
                        key = (task, identity)
                        if key in query_ids:
                            raise ValueError("Duplicate query ID within a source")
                        query_ids.add(key)
                    counts[role][task] += 1
                    row = dict(id=identity, text=text, role=role, task=task)
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
    expected_queries = {s["task"]: s["unique_queries"] for s in summary["sources"]}
    if dict(counts["document"]) != expected or dict(counts["query"]) != expected_queries:
        raise ValueError("Prepared rows differ from original per-source counts")
    temporary.replace(manifest)
    # Independent second pass: no sorting, normalization or additional filtering was introduced.
    with manifest.open(encoding="utf-8") as target:
        for role, filename in (("document", "corpus_1m.jsonl"), ("query", "queries.jsonl")):
            with (source / filename).open(encoding="utf-8") as stream:
                for line in stream:
                    original = json.loads(line)
                    actual = json.loads(next(target))
                    if actual != dict(
                        id=original["id"], text=original["text"], role=role, task=original["task"]
                    ):
                        raise ValueError("Manifest changes original text, ID, task or order")
        if next(target, None) is not None:
            raise ValueError("Manifest contains extra rows")
    return dict(
        passed=True,
        documents=len(seen_texts),
        queries=len(query_ids),
        manifest_sha256=digest(manifest),
        seed=summary["seed"],
        counts={role: dict(value) for role, value in counts.items()},
        distinct_document_texts=True,
        original_text_and_order_preserved=True,
    )


def verify(output: Path) -> dict:
    """Recheck frozen files and original-to-manifest equality without any downloads."""
    original_module()  # Reuse must still verify that the reference script is unchanged.
    report = json.loads((output / "inputs/verification.json").read_text())
    if report.get("passed") is not True:
        raise ValueError("Build verification receipt is not successful")
    hashes = {}
    for name, expected in report["input_hashes"].items():
        hashes[name] = digest(output / name)
        if hashes[name] != expected:
            raise ValueError(f"Frozen corpus file changed: {name}")
    if hashes.get("inputs/manifest.jsonl") != report["manifest_sha256"]:
        raise ValueError("Manifest identity differs from the verification receipt")
    summary = json.loads((output / "source/manifest.json").read_text())
    if summary["size"] != report["documents"] or summary["seed"] != report["seed"]:
        raise ValueError("Original size/seed differs from the verification receipt")
    expected_documents = quotas(summary["sources"], summary["size"])
    expected_queries = {s["task"]: s["unique_queries"] for s in summary["sources"]}
    if any(s["sample_count"] != expected_documents[s["task"]] for s in summary["sources"]):
        raise ValueError("Original sampling quotas differ")
    manifest = output / "inputs/manifest.jsonl"
    counts = {"document": Counter(), "query": Counter()}
    texts, identities, query_texts = set(), set(), {}
    with manifest.open(encoding="utf-8") as stream:
        for role, filename in (("document", "corpus_1m.jsonl"), ("query", "queries.jsonl")):
            with (output / "source" / filename).open(encoding="utf-8") as raw:
                for position, line in enumerate(raw):
                    original, row = json.loads(line), json.loads(next(stream))
                    if (
                        row.keys() != {"id", "text", "role", "task"}
                        or any(not isinstance(value, str) for value in row.values())
                        or not row["text"].strip()
                    ):
                        raise ValueError("Invalid manifest schema or empty text")
                    if row != dict(
                        id=original["id"], text=original["text"], role=role, task=original["task"]
                    ):
                        raise ValueError("Manifest no longer matches original output")
                    key = (role, row["task"], row["id"])
                    if key in identities:
                        raise ValueError("Duplicate input identity")
                    identities.add(key)
                    counts[role][row["task"]] += 1
                    if role == "document":
                        if row["text"] in texts or row["id"] != str(position):
                            raise ValueError("Duplicate document text or nonsequential ID")
                        texts.add(row["text"])
                    else:
                        seen = query_texts.setdefault(row["task"], set())
                        if row["text"] in seen:
                            raise ValueError("Duplicate query text within a source")
                        seen.add(row["text"])
        actual = {role: dict(c) for role, c in counts.items()}
        if (
            next(stream, None)
            or actual != report["counts"]
            or actual != {"document": expected_documents, "query": expected_queries}
            or len(texts) != report["documents"]
            or sum(counts["query"].values()) != report["queries"]
        ):
            raise ValueError("Input count mismatch")
    return report


def build(output: Path) -> dict:
    """Run the exact attachment on CPU and publish only verified, frozen inputs."""
    if (output / "inputs/verification.json").exists():
        report = verify(output)
        if report["documents"] != SIZE or report["seed"] != SEED:
            raise ValueError("Existing corpus does not match the fixed size/seed")
        return report
    module = original_module()
    if (output / "source").exists():
        raise FileExistsError("Unverified source directory exists; preserve it before a retry")
    output.mkdir(parents=True, exist_ok=True)
    sources = source_revisions(module)
    provenance = dict(
        builder_sha256=digest(ORIGINAL),
        wrapper_sha256=digest(Path(__file__)),
        sources=sources,
        size=SIZE,
        seed=SEED,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    )
    (output / "build_started.json").write_text(json.dumps(provenance, indent=2) + "\n")
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(ORIGINAL),
            "--output",
            str(output / "source"),
            "--size",
            str(SIZE),
            "--seed",
            str(SEED),
        ],
        check=True,
    )
    if source_revisions(module) != sources:
        raise ValueError("Source dataset revisions/order changed during construction")
    for source in sources:
        hashes = {}
        for filename in source["files"]:
            cached = try_to_load_from_cache(
                source["repository"], filename, revision=source["revision"], repo_type="dataset"
            )
            if not isinstance(cached, str):
                raise ValueError(f"Cannot identify downloaded source bytes: {filename}")
            hashes[filename] = digest(Path(cached))
        source["file_hashes"] = hashes
    report = adapt(output / "source", output / "inputs")
    report["provenance"] = provenance
    files = [
        "source/corpus_1m.jsonl",
        "source/queries.jsonl",
        "source/manifest.json",
        "inputs/manifest.jsonl",
        "build_started.json",
    ]
    report["input_hashes"] = {name: digest(output / name) for name in files}
    (output / "inputs/verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return verify(output)


def main() -> None:
    """Build once or verify an existing completed bundle at the chosen output root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.output.resolve())
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("passed", "documents", "queries", "manifest_sha256", "counts")
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
