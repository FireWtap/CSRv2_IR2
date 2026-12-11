"""Prepare the fixed MS MARCO v1 dev/small 1M passage subset (D-036).

Keep every positively judged passage, uniformly sample the remaining IDs
without replacement, and preserve original text/IDs. This performs no encoding.
The CLI fixes the research policy; small sizes are only exposed to unit tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

CORPUS_SIZE = 8_841_823
QUERY_COUNT = 6_980
TARGET_SIZE = 1_000_000
SEED = 42
TASK = "MSMARCO"
SOURCE_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/"
ARCHIVE_MD5 = "31644046b18952c1386cd4564ba2ae69"
SOURCE_FILES = ("collection.tsv", "queries.dev.small.tsv", "qrels.dev.small.tsv")


def digest(path: Path, algorithm: str = "sha256") -> str:
    """Hash an input/output incrementally rather than loading large files."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def read_tsv(path: Path):
    """Yield original ID/text pairs, preserving text whitespace and embedded tabs."""
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].strip():
                raise ValueError(f"Malformed or empty text at {path}:{number}")
            yield parts[0], parts[1]


def read_labels(source: Path, expected_queries: int) -> tuple[dict, dict]:
    """Require unique official queries, unique positive qrels and coverage of every query."""
    queries = {}
    for qid, text in read_tsv(source / "queries.dev.small.tsv"):
        if qid in queries:
            raise ValueError(f"Duplicate query ID: {qid}")
        queries[qid] = text
    if len(queries) != expected_queries:
        raise ValueError(f"Expected {expected_queries} queries, found {len(queries)}")
    labels = {qid: {} for qid in queries}
    with (source / "qrels.dev.small.tsv").open() as stream:
        for line in stream:
            qid, iteration, pid, grade = line.split()
            if (
                qid not in labels
                or iteration != "0"
                or not pid.isdigit()
                or pid != str(int(pid))
                or int(grade) != 1
            ):
                raise ValueError(f"Unexpected dev/small qrel: {line.strip()}")
            if pid in labels[qid]:
                raise ValueError(f"Duplicate relevance judgment: {qid}/{pid}")
            labels[qid][pid] = int(grade)
    if any(not judgments for judgments in labels.values()):
        raise ValueError("An evaluation query has no known relevant passage")
    return queries, labels


def select_documents(
    required: set[str], corpus_size: int = CORPUS_SIZE, size: int = TARGET_SIZE, seed: int = SEED
) -> np.ndarray:
    """Protect qrels, then sample uniformly from eligible IDs with NumPy PCG64."""
    if not required or not len(required) <= size <= corpus_size:
        raise ValueError("Invalid sample size or empty required passage set")
    protected = np.array(sorted(map(int, required)), dtype=np.int64)
    if (
        len(np.unique(protected)) != len(required)
        or protected[0] < 0
        or protected[-1] >= corpus_size
    ):
        raise ValueError("Required IDs are outside the canonical v1 passage ID range")
    mask = np.ones(corpus_size, dtype=bool)
    mask[protected] = False
    eligible = np.flatnonzero(mask)
    rng = np.random.Generator(np.random.PCG64(seed))
    background = rng.choice(eligible, size=size - len(protected), replace=False)
    return np.sort(np.concatenate((protected, background)))


def input_metadata(source: Path) -> dict:
    """Record exact input bytes and check the official archive if it is available."""
    metadata = {
        name: dict(sha256=digest(source / name), bytes=(source / name).stat().st_size)
        for name in SOURCE_FILES
    }
    archive = source / "collectionandqueries.tar.gz"
    if archive.exists():
        if digest(archive, "md5") != ARCHIVE_MD5:
            raise ValueError("Official collectionandqueries archive checksum mismatch")
        metadata[archive.name] = dict(
            sha256=digest(archive), reference_md5=ARCHIVE_MD5, url=SOURCE_URL + archive.name
        )
    return metadata


def write_manifest(
    source: Path, output: Path, queries: dict, selected: np.ndarray, corpus_size: int
) -> dict:
    """Stream all source passages, verifying the complete ID range and selecting once."""
    wanted = np.zeros(corpus_size, dtype=bool)
    wanted[selected] = True
    seen = np.zeros(corpus_size, dtype=bool)
    docs = count = 0
    with (output / "manifest.jsonl").open("w", encoding="utf-8") as stream:
        for qid in sorted(queries, key=int):
            stream.write(
                json.dumps(
                    dict(id=qid, text=queries[qid], role="query", task=TASK), ensure_ascii=False
                )
                + "\n"
            )
        for pid, text in read_tsv(source / "collection.tsv"):
            index = int(pid)
            if index >= corpus_size or pid != str(index) or seen[index]:
                raise ValueError(f"Duplicate, noncanonical or out-of-range passage ID: {pid}")
            seen[index] = True
            count += 1
            if wanted[index]:
                stream.write(
                    json.dumps(
                        dict(id=pid, text=text, role="document", task=TASK), ensure_ascii=False
                    )
                    + "\n"
                )
                docs += 1
    if count != corpus_size or not seen.all() or docs != len(selected):
        raise ValueError("Incomplete collection or missing selected passages")
    return dict(source_documents=count, documents=docs, queries=len(queries))


def validate(
    source: Path,
    output: Path,
    corpus_size: int = CORPUS_SIZE,
    expected_queries: int = QUERY_COUNT,
    size: int = TARGET_SIZE,
) -> dict:
    """Independently rescan artifacts and source to check IDs, text, qrels and reproducibility."""
    queries, labels = read_labels(source, expected_queries)
    saved_labels = json.loads((output / "qrels.json").read_text())
    if (
        saved_labels != labels
        or (output / "qrels.tsv").read_bytes() != (source / "qrels.dev.small.tsv").read_bytes()
    ):
        raise ValueError("Saved relevance labels differ from the official qrels")
    required = {pid for judgments in labels.values() for pid in judgments}
    selected = select_documents(required, corpus_size, size)
    saved = np.loadtxt(output / "passage_ids.txt", dtype=np.int64, ndmin=1)
    if not np.array_equal(saved, selected):
        raise ValueError("Saved IDs differ from the deterministic sample")
    seen = np.zeros(corpus_size, dtype=bool)
    wanted = np.zeros(corpus_size, dtype=bool)
    wanted[selected] = True
    qseen, docs = set(), 0
    text_hashes = set()
    lengths = np.empty(size, dtype=np.int64)
    source_chars = 0
    with (output / "manifest.jsonl").open(encoding="utf-8") as stream:
        for qid in sorted(queries, key=int):
            row = json.loads(next(stream, "null"))
            if row != dict(id=qid, text=queries[qid], role="query", task=TASK):
                raise ValueError("Query text, order or identity changed")
            qseen.add(qid)
        # Compare every selected passage text against the source, not just a sample.
        for pid, text in read_tsv(source / "collection.tsv"):
            index = int(pid)
            source_chars += len(text)
            if wanted[index]:
                row = json.loads(next(stream, "null"))
                if row != dict(id=pid, text=text, role="document", task=TASK) or seen[index]:
                    raise ValueError("Selected passage text/order/identity changed or repeated")
                seen[index] = True
                text_hashes.add(hashlib.sha256(text.encode()).digest())
                lengths[docs] = len(text)
                docs += 1
        if next(stream, None) is not None:
            raise ValueError("Unexpected extra manifest rows")
    if docs != size or len(qseen) != expected_queries or not seen[selected].all():
        raise ValueError("Wrong output counts or missing selected passages")
    if not all(seen[int(pid)] for pid in required):
        raise ValueError("A known relevant passage was dropped")
    metadata = json.loads((output / "metadata.json").read_text())
    if metadata["inputs"] != input_metadata(source):
        raise ValueError("Source inputs changed")
    for name, expected in metadata["outputs"].items():
        if digest(output / name) != expected:
            raise ValueError(f"Output checksum changed: {name}")
    return dict(
        valid=True,
        documents=docs,
        queries=len(qseen),
        qrels=sum(map(len, labels.values())),
        required_passages=len(required),
        background_passages=size - len(required),
        known_relevant_coverage=1.0,
        synthetic_repeats=0,
        exact_selected_text_matches=docs,
        deterministic_selection=True,
        distinct_document_texts=len(text_hashes),
        repeated_text_rows=docs - len(text_hashes),
        source_mean_document_chars=source_chars / corpus_size,
        selected_document_chars=dict(
            mean=float(lengths.mean()),
            median=float(np.median(lengths)),
            p95=float(np.percentile(lengths, 95)),
            max=int(lengths.max()),
        ),
    )


def build(
    source: Path,
    output: Path,
    corpus_size: int = CORPUS_SIZE,
    expected_queries: int = QUERY_COUNT,
    size: int = TARGET_SIZE,
) -> dict:
    """Publish only a fully validated bundle; refuse to replace an existing dataset."""
    if output.exists():
        raise FileExistsError(output)
    inputs = input_metadata(source)
    queries, labels = read_labels(source, expected_queries)
    required = {pid for judgments in labels.values() for pid in judgments}
    selected = select_documents(required, corpus_size, size)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        counts = write_manifest(source, staging, queries, selected, corpus_size)
        np.savetxt(staging / "passage_ids.txt", selected, fmt="%d")
        shutil.copyfile(source / "qrels.dev.small.tsv", staging / "qrels.tsv")
        (staging / "qrels.json").write_text(json.dumps(labels, sort_keys=True) + "\n")
        metadata = dict(
            schema_version=1,
            dataset="MS MARCO v1 passage dev/small 1M subset",
            policy="all known relevant passage IDs plus uniform background without replacement",
            seed=SEED,
            rng="NumPy PCG64",
            numpy=np.__version__,
            counts=counts,
            required_passages=len(required),
            background_passages=size - len(required),
            query_order="numeric query ID",
            document_order="official collection order",
            inputs=inputs,
            outputs={
                name: digest(staging / name)
                for name in ("manifest.jsonl", "qrels.json", "qrels.tsv", "passage_ids.txt")
            },
            script_sha256=digest(Path(__file__)),
            source_url=SOURCE_URL,
            limitations=[
                "Scores are not directly comparable to the full 8.8M collection",
                "Unjudged background passages are not guaranteed nonrelevant",
                "Original IDs retained; naturally repeated texts are not deduplicated",
            ],
        )
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        report = validate(source, staging, corpus_size, expected_queries, size)
        (staging / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        staging.rename(output)
    return report


def main() -> None:
    """Generate the agreed 1M subset or independently verify an existing bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, type=Path, help="Directory of official input TSVs"
    )
    parser.add_argument("--output", required=True, type=Path, help="Dataset bundle directory")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    report = (
        validate(args.source, args.output) if args.verify_only else build(args.source, args.output)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
