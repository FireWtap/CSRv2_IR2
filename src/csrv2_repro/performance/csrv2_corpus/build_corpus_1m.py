"""Build a proportionally sampled corpus from eleven MTEB datasets."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, TextIO

import pyarrow.parquet as parquet
from huggingface_hub import HfApi, hf_hub_download


@dataclass(frozen=True)
class Source:
    task: str
    repository: str


@dataclass
class Corpus:
    source: Source
    path: Path
    document_count: int
    query_count: int
    sample_count: int = 0
    duplicates_replaced: int = 0


SOURCES = [
    Source("ArguAna", "mteb/arguana"),
    Source("NFCorpus", "mteb/nfcorpus"),
    Source("CQADupstackGaming", "mteb/cqadupstack-gaming"),
    Source("CQADupstackUnix", "mteb/cqadupstack-unix"),
    Source("ClimateFEVERHardNegatives", "mteb/climate-fever"),
    Source("FiQA2018", "mteb/fiqa"),
    Source("SCIDOCS", "mteb/scidocs"),
    Source("SciFact", "mteb/scifact"),
    Source("AskUbuntuDupQuestions", "mteb/AskUbuntuDupQuestions"),
    Source("StackOverflowDupQuestions", "mteb/StackOverflowDupQuestions"),
    Source("SciDocsRR", "mteb/SciDocsRR"),
]


def write_record(stream: TextIO, record: dict) -> None:
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_records(path: Path) -> Iterator[dict]:
    if path.suffix == ".parquet":
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=8192):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def document_text(record: dict) -> str:
    fields = []
    for name in ("title", "text"):
        value = record.get(name)
        if value is not None and str(value).strip():
            fields.append(str(value).strip())
    return "\n".join(fields)


def is_data_file(filename: str) -> bool:
    if filename in {"corpus.jsonl", "queries.jsonl"}:
        return True
    folder = filename.split("/")[0]
    return filename.endswith(".parquet") and folder in {"corpus", "queries"}


def download_source(source: Source) -> list[tuple[str, Path]]:
    dataset = HfApi().dataset_info(source.repository)
    filenames = [
        entry.rfilename
        for entry in dataset.siblings
        if is_data_file(entry.rfilename)
    ]
    files = [
        (
            filename,
            Path(hf_hub_download(
                repo_id=source.repository,
                filename=filename,
                repo_type="dataset",
            )),
        )
        for filename in filenames
    ]
    print(f"Downloaded {source.task}", flush=True)
    return files


def merge_unique_records(
    files: list[tuple[str, Path]],
    task: str,
) -> Iterator[dict]:
    seen_texts = set()

    for filename, path in files:
        split = Path(filename).name.split("-")[0] if "/" in filename else "all"

        for record in read_records(path):
            text = document_text(record)
            if not text or text in seen_texts:
                continue

            seen_texts.add(text)
            yield {
                "text": text,
                "task": task,
                "source_id": str(record.get("_id", record.get("id", ""))),
                "split": split,
            }


def prepare_corpus(
    source: Source,
    files: list[tuple[str, Path]],
    output_directory: Path,
    query_output: TextIO,
) -> Corpus:
    corpus_files = [
        (name, path) for name, path in files if name.startswith("corpus")
    ]
    query_files = [
        (name, path) for name, path in files if name.startswith("queries")
    ]
    corpus_path = output_directory / f"{source.task}.jsonl"
    document_count = 0

    with corpus_path.open("w", encoding="utf-8") as corpus_output:
        for record in merge_unique_records(corpus_files, source.task):
            write_record(corpus_output, record)
            document_count += 1

    query_count = 0
    for record in merge_unique_records(query_files, source.task):
        record = {"id": f"{source.task}:{query_count}", **record}
        write_record(query_output, record)
        query_count += 1

    print(
        f"Prepared {source.task}: "
        f"{document_count:,} documents, {query_count:,} queries",
        flush=True,
    )
    return Corpus(source, corpus_path, document_count, query_count)


def allocate_samples(corpora: list[Corpus], target_size: int) -> None:
    total_documents = sum(corpus.document_count for corpus in corpora)
    if target_size > total_documents:
        raise ValueError("Requested corpus size exceeds the available documents.")

    for corpus in corpora:
        corpus.sample_count = target_size * corpus.document_count // total_documents

    remainder = target_size - sum(corpus.sample_count for corpus in corpora)
    ranked_corpora = sorted(
        corpora,
        key=lambda corpus: target_size * corpus.document_count % total_documents,
        reverse=True,
    )
    for corpus in ranked_corpora[:remainder]:
        corpus.sample_count += 1


def sample_corpus(
    corpus: Corpus,
    generator: random.Random,
    seen_texts: set[str],
) -> list[dict]:
    if corpus.sample_count == 0:
        return []

    random_order = generator.sample(
        range(corpus.document_count), corpus.document_count
    )
    priorities = {index: rank for rank, index in enumerate(random_order)}
    reserve_size = min(
        corpus.document_count,
        corpus.sample_count + max(10_000, corpus.sample_count // 10),
    )

    with corpus.path.open(encoding="utf-8") as stream:
        candidates = [
            (priorities[index], line)
            for index, line in enumerate(stream)
            if priorities[index] < reserve_size
        ]

    selected = []
    for _, line in sorted(candidates):
        record = json.loads(line)
        text = record["text"]

        if text in seen_texts:
            corpus.duplicates_replaced += 1
            continue

        seen_texts.add(text)
        selected.append(record)
        if len(selected) == corpus.sample_count:
            break

    if len(selected) != corpus.sample_count:
        raise ValueError(
            f"{corpus.source.task}: not enough distinct candidates; "
            "increase the sampling reserve."
        )

    print(f"Sampled {corpus.source.task}: {len(selected):,}", flush=True)
    return selected


def save_summary(
    output_directory: Path,
    corpora: list[Corpus],
    size: int,
    seed: int,
) -> None:
    summary = {
        "seed": seed,
        "size": size,
        "total_source_unique_documents": sum(
            corpus.document_count for corpus in corpora
        ),
        "sources": [
            {
                "task": corpus.source.task,
                "repo": corpus.source.repository,
                "unique_documents": corpus.document_count,
                "unique_queries": corpus.query_count,
                "sample_count": corpus.sample_count,
                "cross_source_sample_duplicates_replaced": corpus.duplicates_replaced,
            }
            for corpus in corpora
        ],
    }
    path = output_directory / "manifest.json"
    path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_corpus(output_directory: Path, size: int, seed: int) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=len(SOURCES)) as executor:
        downloads = list(executor.map(download_source, SOURCES))

    corpora = []
    query_path = output_directory / "queries.jsonl"
    with query_path.open("w", encoding="utf-8") as query_output:
        for source, files in zip(SOURCES, downloads):
            corpora.append(
                prepare_corpus(source, files, output_directory, query_output)
            )

    allocate_samples(corpora, size)

    generator = random.Random(seed)
    seen_texts = set()
    documents = []
    for corpus in corpora:
        documents.extend(sample_corpus(corpus, generator, seen_texts))
    generator.shuffle(documents)

    corpus_path = output_directory / "corpus_1m.jsonl"
    with corpus_path.open("w", encoding="utf-8") as corpus_output:
        for index, record in enumerate(documents):
            write_record(corpus_output, {**record, "id": str(index)})

    save_summary(output_directory, corpora, len(documents), seed)
    print(f"Saved {len(documents):,} documents to {corpus_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--size", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()

    build_corpus(arguments.output, arguments.size, arguments.seed)


if __name__ == "__main__":
    main()
