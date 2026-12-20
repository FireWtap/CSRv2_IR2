"""Reconstruct the two original MS MARCO training manifests from the official TSVs.

Row order determines the seeded validation partition. The two packed masks store
one shard bit per numerically sorted judged ID. No text or judgments are bundled.
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from prepare_msmarco_corpus import read_tsv

from csrv2_repro.common import REPO_ROOT, load_config
from csrv2_repro.report.archive import digest

PROFILE = REPO_ROOT / "configs/performance/msmarco"


def partition(role, texts, streams):
    """Emit UTF-8 records with original IDs and stable within-shard order."""
    packed = np.fromfile(PROFILE / f"{role}_shard.bin", dtype=np.uint8)
    bits = np.unpackbits(packed)[: len(texts)]
    for key, shard in zip(sorted(texts, key=int), bits, strict=True):
        row = {"id": key, "text": texts[key], "role": role, "task": "MSMARCOTrain"}
        print(json.dumps(row, ensure_ascii=False), file=streams[shard])


def build(source, destination):
    if destination.exists():
        raise FileExistsError(f"Use a new inputs directory: {destination}")
    labels = {}
    with (source / "qrels.train.tsv").open() as stream:
        for line in stream:
            q, _, d, grade = line.split()
            if grade != "1":
                raise ValueError(f"Expected binary positives, got {grade}")
            labels.setdefault(q, {})[d] = 1
    wanted = {p for docs in labels.values() for p in docs}
    if len(labels) != 502939 or len(wanted) != 516472 or sum(map(len, labels.values())) != 532751:
        raise ValueError("Unexpected judged training pool")
    if any(q in labels for q, _ in read_tsv(source / "queries.dev.small.tsv")):
        raise ValueError("dev.small query found in training")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "inputs"
        folder.mkdir()
        (folder / "qrels.json").write_text(json.dumps(labels) + "\n")
        with ExitStack() as stack:
            files = [
                stack.enter_context((folder / f"manifest_{i}.jsonl").open("w", encoding="utf-8"))
                for i in (0, 1)
            ]
            for role, filename, selected in (
                ("query", "queries.train.tsv", labels),
                ("document", "collection.tsv", wanted),
            ):
                texts = {key: text for key, text in read_tsv(source / filename) if key in selected}
                if len(texts) != len(selected):
                    raise ValueError(f"Missing judged {role} text")
                partition(role, texts, files)
        for i in (0, 1):
            cfg = load_config(PROFILE / f"train_{i}.toml")
            if digest(folder / f"manifest_{i}.jsonl") != cfg["manifest_sha256"]:
                raise ValueError(f"Shard {i} does not match the reference texts and row order")
        folder.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.output)
