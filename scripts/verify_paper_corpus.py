"""Independently audit the frozen mixed corpus against raw sources and seeded sampling.

Read-only on the corpus and Hugging Face cache: no downloads, encoding or builder
calls. This verifier deliberately does not import the preparation wrapper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from csrv2_repro.common import load_config
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import try_to_load_from_cache

REPO = Path(__file__).resolve().parents[1]
BUILDER_SHA = "bab6aa7bc0f07c9a36e2b027e394c3442c10123d3d1d2f200d09e0d39b5aec2c"


def require(condition: bool, message: str) -> None:
    """Stop before publishing a successful audit when an invariant fails."""
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    """Compute an incremental checksum without loading large files into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(path: Path):
    """Read raw JSONL or Parquet strictly, including invalid UTF-8/JSON detection."""
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def signature(record: dict) -> bytes:
    """Identify all original document fields independently of its final shuffled ID."""
    fields = [record[k] for k in ("task", "source_id", "split", "text")]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).digest()


def inspect_bundle(root: Path, receipt: dict) -> tuple[dict, list[bytes]]:
    """Scan every final row for schema, IDs, empty/duplicate texts and exact manifest joins."""
    counts = {"document": Counter(), "query": Counter()}
    doc_texts, query_texts, identities = set(), defaultdict(set), set()
    sequence, lengths = [], []
    controls, query_document_overlap = Counter(), 0
    with (root / "inputs/manifest.jsonl").open(encoding="utf-8") as manifest:
        for role, filename in (("document", "corpus_1m.jsonl"), ("query", "queries.jsonl")):
            for position, row in enumerate(records(root / "source" / filename)):
                require(
                    set(row) == {"id", "text", "task", "source_id", "split"}, "Original row schema"
                )
                require(
                    all(isinstance(value, str) for value in row.values()),
                    "Non-string original field",
                )
                require(bool(row["text"].strip()), "Empty text")
                require(row["task"] in receipt["counts"][role], "Unexpected source task")
                key = (role, row["task"], row["id"])
                require(key not in identities, "Duplicate manifest identity")
                identities.add(key)
                target = json.loads(next(manifest))
                require(
                    target == {k: row[k] for k in ("id", "text", "task")} | {"role": role},
                    "Manifest changes original fields/order",
                )
                counts[role][row["task"]] += 1
                if role == "document":
                    require(row["id"] == str(position), "Document IDs are not sequential")
                    require(row["text"] not in doc_texts, "Duplicate document text")
                    doc_texts.add(row["text"])
                    sequence.append(signature(row))
                    lengths.append(len(row["text"]))
                    for character, label in (("\x00", "NUL"), ("\ufffd", "replacement_character")):
                        controls[label] += character in row["text"]
                else:
                    require(
                        row["text"] not in query_texts[row["task"]],
                        "Duplicate query text within source",
                    )
                    query_texts[row["task"]].add(row["text"])
                    query_document_overlap += row["text"] in doc_texts
        require(next(manifest, None) is None, "Extra manifest rows")
    require(len(sequence) == receipt["documents"], "Document count mismatch")
    require(sum(counts["query"].values()) == receipt["queries"], "Query count mismatch")
    require(
        {role: dict(c) for role, c in counts.items()} == receipt["counts"],
        "Per-source count mismatch",
    )
    return dict(
        counts={role: dict(c) for role, c in counts.items()},
        distinct_documents=len(doc_texts),
        document_characters=dict(
            zip(
                ("min", "median", "p95", "max"),
                [float(x) for x in np.percentile(lengths, [0, 50, 95, 100])],
            )
        ),
        original_control_characters=dict(controls),
        query_document_text_overlap=query_document_overlap,
        manifest_schema_ids_text_and_order=True,
    ), sequence


def canonical_rows(source: dict, role: str, paths: dict):
    """Reconstruct source text/dedup directly from frozen downloads, not prepared files."""
    seen = set()
    for filename in source["files"]:
        if not filename.startswith("corpus" if role == "document" else "queries"):
            continue
        split = Path(filename).name.split("-")[0] if "/" in filename else "all"
        for row in records(paths[filename]):
            parts = [
                str(row[name]).strip() for name in ("title", "text") if row.get(name) is not None
            ]
            text = "\n".join(part for part in parts if part)
            if not text or text in seen:
                continue
            seen.add(text)
            identity = row["_id"] if "_id" in row else row.get("id", "")
            yield dict(text=text, task=source["task"], source_id=str(identity), split=split)


def inspect_sources(root: Path, receipt: dict) -> tuple[list[dict], dict]:
    """Check every raw source checksum and every prepared source/query record."""
    result, hashes = [], {}
    query_stream = iter(records(root / "source/queries.jsonl"))
    for source in receipt["provenance"]["sources"]:
        paths = {}
        for filename, expected in source["file_hashes"].items():
            cached = try_to_load_from_cache(
                source["repository"], filename, revision=source["revision"], repo_type="dataset"
            )
            require(isinstance(cached, str), f"Pinned source missing from cache: {filename}")
            paths[filename] = Path(cached)
            require(
                digest(paths[filename]) == expected,
                f"Changed raw source: {source['task']}:{filename}",
            )
        prepared = root / "source" / f"{source['task']}.jsonl"
        count = 0
        for expected, actual in zip_longest(
            canonical_rows(source, "document", paths), records(prepared)
        ):
            require(
                expected == actual,
                f"Prepared document differs from raw source: {source['task']}, row{count}",
            )
            count += 1
        queries = 0
        for row in canonical_rows(source, "query", paths):
            expected = {**row, "id": f"{source['task']}:{queries}"}
            require(
                next(query_stream, None) == expected,
                f"Query differs from raw source: {source['task']}",
            )
            queries += 1
        result.append(dict(task=source["task"], unique_documents=count, unique_queries=queries))
        hashes[prepared.name] = digest(prepared)
        print(
            f"Raw source verified: {source['task']} / {count:,} documents / {queries:,} queries",
            flush=True,
        )
    require(next(query_stream, None) is None, "Extra source query rows")
    return result, hashes


def replay(root: Path, counts: list[dict], size: int, seed: int) -> tuple[list[bytes], dict, dict]:
    """Independently replay quotas, replacement and shuffle without writing a new corpus."""
    total = sum(source["unique_documents"] for source in counts)
    shares = {s["task"]: Fraction(size * s["unique_documents"], total) for s in counts}
    quotas = {task: int(share) for task, share in shares.items()}
    order = sorted(shares, key=lambda task: shares[task] - quotas[task], reverse=True)
    for task in order[: size - sum(quotas.values())]:
        quotas[task] += 1
    rng, used, selected, replacements = random.Random(seed), set(), [], {}
    for source in counts:
        task, count = source["task"], source["unique_documents"]
        target = quotas[task]
        if target == 0:
            replacements[task] = 0
            continue
        permutation = rng.sample(range(count), count)
        reserve = min(count, target + max(10000, target // 10))
        rank = {index: position for position, index in enumerate(permutation[:reserve])}
        del permutation
        path = root / "source" / f"{task}.jsonl"
        with path.open(encoding="utf-8") as stream:
            candidates = [(rank[index], line) for index, line in enumerate(stream) if index in rank]
        accepted, discarded = 0, 0
        for _, line in sorted(candidates):
            row = json.loads(line)
            if row["text"] in used:
                discarded += 1
                continue
            used.add(row["text"])
            selected.append(signature(row))
            accepted += 1
            if accepted == target:
                break
        require(accepted == target, f"Sampling reserve exhausted: {task}")
        replacements[task] = discarded
    rng.shuffle(selected)
    require(len(selected) == size, "Wrong replay size")
    return selected, quotas, replacements


def audit(root: Path) -> dict:
    """Audit all frozen bytes and independently reconstruct all selected document identities."""
    started = time.perf_counter()
    receipt = json.loads((root / "inputs/verification.json").read_text())
    summary = json.loads((root / "source/manifest.json").read_text())
    builder = REPO / "src/csrv2_repro/performance/csrv2_corpus/build_corpus_1m.py"
    require(
        digest(builder) == receipt["provenance"]["builder_sha256"] == BUILDER_SHA,
        "Original builder changed",
    )
    require(
        receipt["passed"] is True and summary["size"] == receipt["documents"] == 1000000,
        "Invalid build receipt",
    )
    require(
        summary["seed"] == receipt["seed"] == receipt["provenance"]["seed"] == 42, "Seed mismatch"
    )
    for filename, expected in receipt["input_hashes"].items():
        require(digest(root / filename) == expected, f"Changed frozen output: {filename}")
    manifest_hash = digest(root / "inputs/manifest.jsonl")
    require(manifest_hash == receipt["manifest_sha256"], "Manifest identity mismatch")
    for name in ("encoding", "reproduce", "native_scoring"):
        cfg = load_config((REPO / f"configs/performance/paper/{name}.toml"))
        require(cfg["manifest_sha256"] == manifest_hash, f"Config input mismatch: {name}")
        require(
            cfg["expected_documents"] == receipt["documents"]
            and cfg["expected_queries"] == receipt["queries"],
            f"Config count mismatch: {name}",
        )
    health, actual = inspect_bundle(root, receipt)
    counts, prepared_hashes = inspect_sources(root, receipt)
    require(len(counts) == len(summary["sources"]) == 11, "Source count mismatch")
    require(
        sum(s["unique_documents"] for s in counts) == summary["total_source_unique_documents"],
        "Source total mismatch",
    )
    expected, quotas, replacements = replay(root, counts, summary["size"], summary["seed"])
    require(actual == expected, "Selected records or seeded shuffle differ")
    for source, stored in zip(counts, summary["sources"]):
        require(
            all(stored[key] == value for key, value in source.items()),
            "Stored source counts differ",
        )
        task = source["task"]
        require(
            stored["sample_count"] == quotas[task] == health["counts"]["document"][task],
            "Quota mismatch",
        )
        require(
            stored["cross_source_sample_duplicates_replaced"] == replacements[task],
            "Replacement mismatch",
        )
    for filename, expected_hash in receipt["input_hashes"].items():
        require(digest(root / filename) == expected_hash, "Corpus changed during read-only audit")
    return dict(
        passed=True,
        documents=len(actual),
        queries=receipt["queries"],
        **health,
        raw_source_records_verified=sum(
            x["unique_documents"] + x["unique_queries"] for x in counts
        ),
        all_raw_source_hashes_verified=True,
        prepared_source_hashes=prepared_hashes,
        seed_replay_all_documents_and_order=True,
        seed=summary["seed"],
        sampling_quotas=quotas,
        cross_source_replacements=replacements,
        manifest_sha256=receipt["manifest_sha256"],
        frozen_files_unchanged=True,
        elapsed_seconds=time.perf_counter() - started,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        python=sys.version,
        audit_source_sha256=digest(Path(__file__)),
    )


def main() -> None:
    """Write a small audit report outside the corpus; never modify frozen inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(
        not args.output.resolve().is_relative_to(args.root.resolve()),
        "Audit output must be outside frozen corpus",
    )
    report = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
