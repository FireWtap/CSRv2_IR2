"""Validate two independent encoding artifacts and link them for existing search configs."""

import argparse
import json
import os
from pathlib import Path

from csrv2_repro.performance import data
from csrv2_repro.performance.measurement import save


def link_checked(source: Path, target: Path) -> None:
    """Hard-link immutable files without copying vectors or replacing existing files."""
    if target.exists():
        if not target.samefile(source):
            raise ValueError(f"Refusing to replace existing artifact: {target}")
    else:
        os.link(source, target)


def combine(cfg: dict, parts: list[dict]) -> dict:
    """Publish combined metadata only after both inputs pass identity and checksum checks."""
    if [part["encoding_models"] for part in parts] != [["dense"], ["csrv2"]]:
        raise ValueError("Expected dense-only then csrv2-only configurations")
    rows = data.load_rows(cfg)
    root = data.path_value(cfg["artifact_dir"])
    root.mkdir(parents=True, exist_ok=True)
    sources = [data.path_value(part["artifact_dir"]) for part in parts]
    if root in sources or sources[0] == sources[1]:
        raise ValueError("Each writer must have its own artifact directory")
    if (root / "metadata.json").exists():
        data.load_vectors(cfg, rows)
        return json.loads((root / "metadata.json").read_text())
    expected = data.artifact_settings(cfg, rows)
    metadata, protocols = [], []
    for part, source in zip(parts, sources, strict=True):
        name = part["encoding_models"][0]
        identity = data.artifact_settings({**cfg, "encoding_models": [name]}, rows)
        if data.artifact_settings(part, rows) != identity:
            raise ValueError(f"Encoding part differs from combined input/protocol: {name}")
        # Validates completion, actual manifests, array checksums, FP32 and [rows, D] shapes.
        data.load_vectors(part, rows, (name,))
        meta = json.loads((source / "metadata.json").read_text())
        if meta["settings"] != identity:
            raise ValueError(f"Unexpected source identity: {name}")
        state = json.loads((source / "encoding_state.json").read_text())
        protocols.append(state["protocol"])
        metadata.append(meta)
    if protocols[0] != protocols[1]:
        raise ValueError("Models used different encoding/timing protocols")
    if metadata[0]["manifest_sha256"] != metadata[1]["manifest_sha256"]:
        raise ValueError("Models used different row orders")

    arrays = {}
    journal = root / "batches.jsonl"
    temporary = journal.with_suffix(".tmp")
    with temporary.open("w") as output:
        for part, source, meta in zip(parts, sources, metadata, strict=True):
            name = part["encoding_models"][0]
            for role in data.ROLES:
                entry = meta["arrays"][f"{name}/{role}"]
                link_checked(source / entry["file"], root / entry["file"])
                arrays[f"{name}/{role}"] = entry
            progress = {}
            counts = dict.fromkeys(data.ROLES, 0)
            with (source / "batches.jsonl").open() as stream:
                for line in stream:
                    record = json.loads(line)
                    model, role, _task = record["key"].split("/", 2)
                    if model != name or record["offset"] != progress.get(record["key"], 0):
                        raise ValueError("Source journal has wrong model or noncontiguous batches")
                    if record["stop"] - record["offset"] != record["texts"]:
                        raise ValueError("Source journal has inconsistent batch counts")
                    progress[record["key"]] = record["stop"]
                    counts[role] += record["texts"]
                    output.write(line)
            if counts != {role: sum(row["role"] == role for row in rows) for role in data.ROLES}:
                raise ValueError("Source journal is incomplete")
    temporary.replace(journal)
    link_checked(sources[0] / "manifest.jsonl", root / "manifest.jsonl")
    result = dict(
        schema_version=2,
        complete=True,
        settings=expected,
        arrays=arrays,
        manifest_sha256=metadata[0]["manifest_sha256"],
        journal=str(journal),
        provenance=data.provenance(cfg),
        source_artifacts={
            part["encoding_models"][0]: str(path) for part, path in zip(parts, sources)
        },
        source_provenance={
            part["encoding_models"][0]: meta["provenance"] for part, meta in zip(parts, metadata)
        },
        pipeline_timing_by_model={
            part["encoding_models"][0]: meta.get("pipeline_timing")
            for part, meta in zip(parts, metadata)
        },
    )
    for field in ("measurements", "calibration", "model_preparation", "profile_samples"):
        result[field] = {
            key: value for meta in metadata for key, value in meta.get(field, {}).items()
        }
    save(root / "metadata.json", result)
    return result


def main() -> None:
    """Combine completed model jobs on CPU, preserving all raw timing records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--parts", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    cfg = data.load_config(args.config)
    result = combine(cfg, [data.load_config(path) for path in args.parts])
    save(data.RESULTS / "E7" / cfg["run_name"] / "encoding.json", result)
    print("Both encoding artifacts verified and combined; no re-encoding", flush=True)


if __name__ == "__main__":
    main()
