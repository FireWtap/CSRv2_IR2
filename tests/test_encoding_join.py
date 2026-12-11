"""Concurrent model artifacts must join without changing values or accepting corruption."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from csrv2_repro.performance import data

spec = importlib.util.spec_from_file_location(
    "encoding_join", Path(__file__).parents[1] / "scripts/combine_paper_encoding.py"
)
join = importlib.util.module_from_spec(spec)
spec.loader.exec_module(join)


def artifacts(tmp_path):
    """Build two independent completed artifacts using the production identity format."""
    rows = [dict(id=role, role=role, task="fixture", text="hello") for role in data.ROLES]
    manifest = tmp_path / "input.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cfg = dict(
        run_name="joint",
        manifest=str(manifest),
        artifact_dir=str(tmp_path / "joint"),
        embedding_source="encoded",
        encoding_models=["dense", "csrv2"],
        dtype="float32",
        embedding_dim=3,
        max_seq_length=512,
        padding_side="left",
        prompt_mode="query",
        query_prompt="query: ",
        document_prompt="",
        merge_lora=True,
        encoding_order="manifest",
        dense=dict(model="dense", revision="fixed"),
        csrv2=dict(model="sparse", revision="fixed"),
    )
    parts = []
    for index, name in enumerate(data.MODELS):
        part = {**cfg, "encoding_models": [name], "artifact_dir": str(tmp_path / name)}
        root = Path(part["artifact_dir"])
        root.mkdir()
        (root / "manifest.jsonl").write_bytes(manifest.read_bytes())
        arrays, records = {}, []
        for role in data.ROLES:
            path = root / f"{name}_{role}.npy"
            np.save(path, np.full((1, 3), index + 1, dtype=np.float32))
            arrays[f"{name}/{role}"] = dict(file=path.name, sha256=data.digest(path))
            records.append(dict(key=f"{name}/{role}/__manifest__", offset=0, stop=1, texts=1))
        meta = dict(
            complete=True,
            settings=data.artifact_settings(part, rows),
            arrays=arrays,
            manifest_sha256=data.digest(manifest),
            provenance=dict(job=name),
            measurements={name: {"fixture": 1}},
        )
        (root / "metadata.json").write_text(json.dumps(meta))
        (root / "encoding_state.json").write_text(json.dumps(dict(protocol={"batch": 8})))
        (root / "batches.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        parts.append(part)
    return cfg, parts, rows


def test_join_roundtrip_and_hardlinks(tmp_path):
    """Search reads the combined result unchanged, and no vector data is copied."""
    cfg, parts, rows = artifacts(tmp_path)
    result = join.combine(cfg, parts)
    vectors, _ = data.load_vectors(cfg, rows)
    assert result["complete"] and len(vectors) == 4
    assert len(Path(result["journal"]).read_text().splitlines()) == 4
    for index, name in enumerate(data.MODELS):
        for role in data.ROLES:
            np.testing.assert_array_equal(vectors[name, role], np.full((1, 3), index + 1))
            filename = f"{name}_{role}.npy"
            assert (Path(cfg["artifact_dir"]) / filename).samefile(
                Path(parts[index]["artifact_dir"]) / filename
            )
    assert join.combine(cfg, parts)["complete"]


@pytest.mark.parametrize("corruption", ["array", "protocol", "prompt", "journal", "incomplete"])
def test_join_rejects_bad_parts(tmp_path, corruption):
    """A corrupted, incomplete or incompatible part cannot publish combined metadata."""
    cfg, parts, _ = artifacts(tmp_path)
    root = Path(parts[1]["artifact_dir"])
    if corruption == "array":
        np.save(root / "csrv2_query.npy", np.zeros((1, 3), dtype=np.float32))
    elif corruption == "protocol":
        (root / "encoding_state.json").write_text(json.dumps(dict(protocol={"batch": 16})))
    elif corruption == "prompt":
        parts[1]["query_prompt"] = "different"
    elif corruption == "journal":
        (root / "batches.jsonl").write_text("")
    else:
        path = root / "metadata.json"
        meta = json.loads(path.read_text())
        meta["complete"] = False
        path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        join.combine(cfg, parts)
    assert not (Path(cfg["artifact_dir"]) / "metadata.json").exists()
