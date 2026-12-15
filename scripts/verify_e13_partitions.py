"""Replay the E13 manifests directly against pinned MTEB examples, without the splitter."""

import hashlib
import json
import os
import unicodedata
from pathlib import Path

import mteb

from csrv2_repro.common import load_config, provenance, write_json

CONFIG = "configs/E13_nonretrieval.toml"


def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(ds, family):
    if family == "pair_classification":
        assert len(ds) == 1
        data = ds[0]
    else:
        data = ds
    cols = {
        "classification": ("text", "label"),
        "clustering": ("sentences", "labels"),
        "reranking": ("query", "positive", "negative"),
        "sts": ("sentence1", "sentence2", "score"),
        "pair_classification": ("sentence1", "sentence2", "labels"),
    }[family]
    return [list(row) for row in zip(*(data[c] for c in cols), strict=True)]


def texts(row, family):
    if family in {"classification", "clustering"}:
        return [row[0]]
    if family == "reranking":
        return [row[0], *row[1], *row[2]]
    return row[:2]


def identity(row, family):
    if family in {"sts", "pair_classification"}:
        return tuple(sorted(map(normalized, row[:2])))
    return normalized(row[0])


def verify_family(root, family, cfg, record):
    base = root / family
    assert hash_file(base / "manifest.json") == record["manifest_sha256"]
    native = family in {"classification", "sts", "reranking"}
    train_text, test_text, validation, train_ids = set(), set(), set(), set()
    paired = {}
    counts = {}
    # Use the complete held-out set when checking filtered training candidate lists.
    if family == "reranking":
        for name in cfg["tasks"][family]:
            raw = json.loads((base / name / "test.json").read_bytes())
            test_text.update(normalized(s) for row in raw["rows"] for s in texts(row, family))
    for name in cfg["tasks"][family]:
        meta = record["tasks"][name]
        subset = cfg["subsets"].get(name, "default")
        t = mteb.get_task(
            name, languages=["eng"], hf_subsets=[subset] if subset != "default" else None
        )
        assert t.metadata.dataset == meta["dataset"] and t.hf_subsets == [subset]
        t.load_data()
        ds = t.dataset if "test" in t.dataset else t.dataset[subset]
        src = {k: unpack(ds[k], family) for k in ds}
        assert {k: len(rows) for k, rows in src.items()} == meta["source_counts"]
        for split, rows in src.items():
            raw = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
            assert hashlib.sha256(raw).hexdigest() == meta["source_sha256"][split]
            if split in ("dev", "validation"):
                validation.update(identity(r, family) for r in rows)
        assert native or "train" not in ds
        indices = {}
        for role in ("train", "test"):
            path = base / name / (role + ".json")
            assert hash_file(path) == meta[role + "_sha256"]
            blob = json.loads(path.read_bytes())
            assert (blob["name"], blob["split"], blob["family"]) == (name, role, family)
            ix = blob["indices"]
            assert len(ix) == len(set(ix)) == len(blob["rows"]) == meta[role]
            indices[role] = set(ix)
            source = role if native else "test"
            if native and role == "test":
                assert ix == list(range(len(src["test"])))
            if source not in src:
                assert not ix
            for i, actual in zip(ix, blob["rows"], strict=True):
                assert 0 <= i < len(src[source])
                expected = src[source][i]
                if role == "train" and family == "reranking":
                    expected = [
                        expected[0],
                        *[
                            [s for s in side if normalized(s) not in test_text]
                            for side in expected[1:]
                        ],
                    ]
                    assert expected[1]
                assert actual == expected, (name, role, i)
                if role == "train":
                    train_ids.add(identity(actual, family))
                target = train_text if role == "train" else test_text
                target.update(map(normalized, texts(actual, family)))
        if not native:
            assert not indices["train"] & indices["test"]
            assert len(src["test"]) == len(indices["train"]) + len(indices["test"]) + meta["purged"]
            assert meta["heldout_groups"] == (meta["groups"] + 4) // 5
        if name.startswith(("Biorxiv", "Medrxiv")):
            paired[name] = indices
        counts[name] = {k: len(v) for k, v in indices.items()}
        print("verified", name, counts[name], flush=True)
        del src, ds, t
    if family == "clustering":
        for stem in ("Medrxiv", "Biorxiv"):
            assert paired[stem + "ClusteringS2S.v2"] == paired[stem + "ClusteringP2P.v2"]
    assert train_text and test_text and train_text.isdisjoint(test_text)
    assert train_ids.isdisjoint(validation)
    return dict(
        manifest_sha256=record["manifest_sha256"],
        tasks=counts,
        normalized_train_test_text_overlap=len(train_text & test_text),
        train_validation_example_overlap=len(train_ids & validation),
        all_source_hashes_verified=True,
        all_evaluation_rows_match_source=True,
        official_test_in_full=native,
    )


if __name__ == "__main__":
    cfg = load_config(CONFIG)
    root = Path(os.environ["E13"]) / "data"
    audit = json.loads(Path("results/E13/splits.json").read_bytes())
    report = dict(provenance=provenance(cfg), families={})
    for f in ("sts", "pair_classification", "reranking", "classification", "clustering"):
        report["families"][f] = verify_family(root, f, cfg, audit["families"][f])
    write_json(Path("results/E13/source_verification.json"), report)
