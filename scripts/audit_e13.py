"""Independent partition and coverage audit before scheduling E13."""

import json
import os
from pathlib import Path
from collections import Counter

from csrv2_repro.common import load_config, provenance, write_json
from csrv2_repro.e13_data import CONFIG, digest, fingerprint, load_rows, normalize, text_index
from csrv2_repro.e13_encode import verify_model


def audit(root, family, cfg):
    path = root / "data" / family / "manifest.json"
    manifest = json.loads(path.read_bytes())
    assert fingerprint(manifest) == digest(path) and manifest["config_sha256"] == fingerprint(cfg)
    assert list(manifest["tasks"]) == cfg["tasks"][family]
    train, test = set(), set()
    for name, m in manifest["tasks"].items():
        ids = {}
        for split, union in (("train", train), ("test", test)):
            data = json.loads((path.parent / name / f"{split}.json").read_bytes())
            assert data["split"] == split
            ids[split] = set(data["indices"])
            source = "test" if split == "test" else m["train_source"]
            assert len(ids[split]) == m[split]
            assert all(0 <= i < m["source_counts"][source] for i in ids[split])
            rows = load_rows(root / "data", manifest, name, split)
            texts, idx = text_index(rows, family)
            union.update(normalize(text) for _, text in texts)
            m[split + "_vectors"] = len(texts)
            m[split + "_chars"] = sum(len(s) for _, s in texts)
            if family in {"sts", "pair_classification"}:
                m[split + "_positives"] = sum(
                    r[2] >= (cfg["sts_threshold"] if family == "sts" else 1) for r in idx
                )
            if family == "reranking":
                m[split + "_positives"] = sum(len(r[1]) for r in idx)
                m[split + "_negatives"] = sum(len(r[2]) for r in idx)
            if family in {"classification", "clustering"}:
                m[split + "_classes"] = len(Counter(str(row[1]) for row in rows))
        if m["train_source"] == "test":
            assert not ids["train"] & ids["test"]
            assert m["assigned_train"] + m["test"] == m["source_counts"]["test"]
        else:
            assert m["train_source"] in (None, "train")
            assert m["test"] == m["source_counts"]["test"]
        print(
            name,
            m["train_vectors"],
            m["test_vectors"],
            (m["train_chars"] + m["test_chars"]) // 1000000,
            "M chars",
            m.get("train_positives", ""),
        )
    if not train or not test or train & test:
        raise ValueError(f"{family}: empty data or train/test overlap")
    manifest.update(
        manifest_sha256=digest(path),
        distinct_train_texts=len(train),
        distinct_test_texts=len(test),
        train_test_intersection=len(train & test),
    )
    return manifest


if __name__ == "__main__":
    cfg = load_config(CONFIG)
    root = Path(os.environ["E13"])
    verify_model(root, cfg)
    info = provenance(cfg)
    result = {f: audit(root, f, cfg) for f in cfg["tasks"]}
    write_json(Path("results/E13/splits.json"), dict(provenance=info, families=result))
