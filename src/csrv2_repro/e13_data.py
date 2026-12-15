"""Materialize E13's pinned English tasks and freeze train/evaluation partitions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import unicodedata
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .common import load_config, upstream_prompts

CONFIG = "configs/E13_nonretrieval.toml"
METHODS = ("csrv2_linear", "linear_mrl", "linear_splade")


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(obj):
    return hashlib.sha256(pack(obj)).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(pack(obj))
    tmp.replace(path)
    return digest(path)


def read(path, expected):
    if digest(path) != expected:
        raise ValueError(f"checksum mismatch: {path}")
    return json.loads(path.read_bytes())


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def task_for(name, cfg):
    import mteb

    if version("mteb") != cfg["mteb"]:
        raise ValueError("unexpected MTEB release")
    subset = cfg["subsets"].get(name, "default")
    task = mteb.get_task(
        name, languages=["eng"], hf_subsets=None if subset == "default" else [subset]
    )
    if task.hf_subsets != [subset] or len(task.metadata.dataset["revision"]) != 40:
        raise ValueError((name, task.hf_subsets))
    return task


def extract(ds, family):
    if family == "pair_classification":
        # These datasets store one row of arrays per split.
        return [
            (a, b, y)
            for row in ds
            for a, b, y in zip(row["sentence1"], row["sentence2"], row["labels"], strict=True)
        ]
    columns = {
        "classification": ("text", "label"),
        "clustering": ("sentences", "labels"),
        "sts": ("sentence1", "sentence2", "score"),
        "reranking": ("query", "positive", "negative"),
    }[family]
    return list(zip(*(ds[col] for col in columns), strict=True))


def load_source(name, family, cfg):
    task = task_for(name, cfg)
    task.load_data()
    ds = task.dataset
    if "test" not in ds:
        ds = ds[task.hf_subsets[0]]
    if "test" not in ds or set(ds) - {"train", "test", "validation", "dev"}:
        raise ValueError((name, ds.keys()))
    rows = {k: extract(ds[k], family) for k in sorted(ds)}
    meta = dict(
        dataset=task.metadata.dataset,
        subset=task.hf_subsets[0],
        source_counts={k: len(v) for k, v in rows.items()},
        source_sha256={k: fingerprint(v) for k, v in rows.items()},
        prompt_sha256=fingerprint(upstream_prompts()[name]),
    )
    if family == "clustering":
        meta["fraction"] = task.max_fraction_of_documents_to_embed
        meta["maximum"] = task.max_document_to_embed
    print(name, meta["source_counts"], flush=True)
    return rows, meta


def components(rows):
    # Connect pairs via either endpoint. At Sprint, shared negative candidates
    # connect every example, so use anchor groups there and purge boundary rows.
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in rows:
        left, right = root(normalize(a)), root(normalize(b))
        if left != right:
            parent[max(left, right)] = min(left, right)
    return [root(normalize(a)) for a, _, _ in rows]


def cluster_keys(sources):
    # Keep a title and its title+abstract variant in one partition, even when
    # the two tasks use different row orders. Match complete title prefixes.
    titles = {
        normalize(row[0])
        for name, (ds, _) in sources.items()
        if "P2P" not in name
        for row in ds["test"]
    }
    titles.discard("")

    def key(text):
        s = normalize(text)
        if s in titles:
            return s
        for i in range(1, min(len(s), longest + 1)):
            if s[i] == " " and s[:i] in titles:
                return s[:i]
        return s

    longest = max(map(len, titles), default=0)
    keys = {
        name: [key(row[0]) if "P2P" in name else normalize(row[0]) for row in ds["test"]]
        for name, (ds, _) in sources.items()
    }
    # The two biomedical collections have aligned records. Use the complete
    # title at the same row, including when a shorter title is also a prefix.
    for stem in ("Biorxiv", "Medrxiv"):
        short, long = (stem + "Clustering" + side + ".v2" for side in ("S2S", "P2P"))
        if long not in keys:
            continue
        for i, (title, row) in enumerate(zip(keys[short], sources[long][0]["test"], strict=True)):
            if not normalize(row[0]).startswith(title):
                raise ValueError(f"{stem} title mismatch at row {i}")
        keys[long] = keys[short]
    return keys


def split_indices(keys, seed):
    units = sorted(set(keys))
    if len(units) < 2:
        raise ValueError("need multiple independent groups")
    order = np.random.RandomState(seed).permutation(len(units))
    held = {units[i] for i in order[: math.ceil(len(units) * 0.2)]}
    return [i for i, k in enumerate(keys) if k not in held], [
        i for i, k in enumerate(keys) if k in held
    ]


def identity(row, family):
    if family in ("sts", "pair_classification"):
        return tuple(sorted((normalize(row[0]), normalize(row[1]))))
    return normalize(row[0])


def protected_texts(row, family):
    if family in ("sts", "pair_classification"):
        return tuple(normalize(s) for s in row[:2])
    if family == "reranking":
        return tuple(normalize(s) for s in (row[0], *row[1], *row[2]))
    return (normalize(row[0]),)


def partition(sources, family, seed):
    """Split once for the family, then protect the union across its tasks."""
    fallback = not any("train" in ds for ds, _ in sources.values())
    if fallback != (family in {"pair_classification", "clustering"}):
        raise ValueError(f"unexpected train availability for {family}")
    cluster = cluster_keys(sources) if family == "clustering" else {}
    test_texts, reserved, protected_titles = set(), set(), set()
    plans = {}
    for name, (ds, meta) in sources.items():
        test = ds["test"]
        if fallback:
            if family == "clustering":
                keys = cluster[name]
                policy = "title"
            elif name == "SprintDuplicateQuestions":
                keys = [normalize(r[0]) for r in test]
                policy = "first_sentence"
            else:
                keys = components(test)
                policy = "connected_pairs"
            train_idx, test_idx = split_indices(keys, seed)
            if set(train_idx) & set(test_idx) or len(train_idx) + len(test_idx) != len(test):
                raise ValueError("invalid fallback split")
            if cluster:
                protected_titles.update(keys[i] for i in test_idx)
            source = "test"
            meta.update(groups=len(set(keys)), heldout_groups=len({keys[i] for i in test_idx}))
        else:
            source = "train"
            policy = "native" if "train" in ds else "evaluation_only"
            train_idx = list(range(len(ds.get("train", []))))
            test_idx = list(range(len(test)))
        for k in ("validation", "dev"):
            reserved.update(identity(r, family) for r in ds.get(k, []))
        for i in test_idx:
            test_texts.update(protected_texts(test[i], family))
        meta.update(
            policy=policy,
            train_source=source if train_idx else None,
            assigned_train=len(train_idx),
            test=len(test_idx),
        )
        plans[name] = (source, train_idx, test_idx)

    for name, (source, train_idx, test_idx) in plans.items():
        ds, meta = sources[name]
        train, kept = [], []
        for i in train_idx:
            row = ds[source][i]
            if identity(row, family) in reserved:
                continue
            if cluster and cluster[name][i] in protected_titles:
                continue
            if family == "reranking":
                # No test candidate or query may re-enter through a train list.
                q, pos, neg = row
                if normalize(q) in test_texts:
                    continue
                pos = [s for s in pos if normalize(s) not in test_texts]
                neg = [s for s in neg if normalize(s) not in test_texts]
                if not pos:
                    continue
                row = (q, pos, neg)
            elif any(s in test_texts for s in protected_texts(row, family)):
                continue
            train.append(row)
            kept.append(i)
        test = [ds["test"][i] for i in test_idx]
        seen = {s for r in train for s in protected_texts(r, family)}
        if seen & test_texts or not test or (train_idx and not train):
            raise ValueError(f"empty or overlapping partition for {name}")
        if family == "pair_classification" and (
            set(r[2] for r in test) != {0, 1} or not any(r[2] == 1 for r in train)
        ):
            raise ValueError("degenerate pair partition")
        meta.update(
            train=len(train),
            purged=len(train_idx) - len(train),
            test_text_overlap=0,
            train_ids_sha256=fingerprint(kept),
            test_ids_sha256=fingerprint(test_idx),
        )
        yield name, meta, (kept, train), (test_idx, test)


def materialize(root, family, cfg):
    sources = {name: load_source(name, family, cfg) for name in cfg["tasks"][family]}
    manifest = dict(family=family, config_sha256=fingerprint(cfg), tasks={})
    for name, meta, training, testing in partition(sources, family, cfg["split_seed"]):
        for split, (ids, rows) in (("train", training), ("test", testing)):
            desc = dict(name=name, family=family, split=split, indices=ids, rows=rows)
            meta[split + "_sha256"] = write(root / family / name / (split + ".json"), desc)
        manifest["tasks"][name] = meta
        print(
            name,
            meta["policy"],
            "train",
            meta["train"],
            "test",
            meta["test"],
            "purged",
            meta["purged"],
        )
    write(root / family / "manifest.json", manifest)


def load_rows(root, manifest, name, split):
    meta = manifest["tasks"][name]
    family = manifest["family"]
    data = read(root / family / name / (split + ".json"), meta[split + "_sha256"])
    if (data["name"], data["family"], data["split"]) != (name, family, split) or (
        len(data["rows"]) != meta[split]
        or fingerprint(data["indices"]) != meta[split + "_ids_sha256"]
    ):
        raise ValueError("wrong source split")
    return data["rows"]


def text_index(rows, family):
    """Deduplicate by exact input string and prompt role within one task/split."""
    texts = {}

    def add(text, doc=False):
        if not isinstance(text, str):
            raise TypeError("expected text")
        return texts.setdefault((doc, text), len(texts))

    indexed = []
    for row in rows:
        if family in ("classification", "clustering"):
            entry = (add(row[0]), row[1])
        elif family == "reranking":
            entry = (add(row[0]), [add(s, True) for s in row[1]], [add(s, True) for s in row[2]])
        else:
            entry = (add(row[0]), add(row[1]), row[2])
        indexed.append(entry)
    return list(texts), indexed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--root", type=Path, default=Path(os.environ["E13"]) / "data")
    parser.add_argument("families", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config)
    for family in args.families or cfg["tasks"]:
        materialize(args.root, family, cfg)
