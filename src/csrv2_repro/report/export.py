"""Select numeric inputs from the experiment archive. Run once per release."""

from __future__ import annotations

import csv
import json
from itertools import islice
from pathlib import Path

import numpy as np

from . import cpu
from .archive import BUDGETS, FAMILIES, HEADS, SOURCES, SPARSE, digest, write


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def benchmarks(root: Path):
    """Keep task scores and the split distinction for every adapter."""
    families = {}
    for name, run, stem in (
        ("Qwen", "E1/qwen3_4b_dense_prompt_both_fp32", "qwen3_4b_dense"),
        ("Native MRL", "E2/qwen3_4b_mrl_prompt_both_fp32", "qwen3_4b_mrl"),
        ("CSRv2", "E6b/released_ckpt_fp32", "csrv2_released"),
    ):
        families[name] = {}
        for family in FAMILIES:
            directory = run if family == "retrieval" else f"E9/{stem}_fp32_{family}"
            summary = read(root / directory / "summary.json")
            scores = {"2560": summary} if name == "Qwen" else summary["per_k"]
            families[name][family] = {k: rec["per_task"] for k, rec in scores.items()}
    for family in FAMILIES[1:]:
        data = read(root / "E13" / family / "csrv2_linear.json")
        families.setdefault("CSRv2-linear", {})[family] = {
            k: {task: r["scores"][k] for task, r in data["tasks"].items()} for k in data["means"]
        }
    adapters = {}
    for exp, model in zip(("E10", "E5", "E11"), HEADS.values(), strict=True):
        data = read(root / exp / "expanded_k/summary.json")
        adapters[model] = {
            k: {
                split: {
                    task: r["per_k"][k][split]["ndcg_at_10_x100"]
                    for task, r in data["per_task"].items()
                }
                for split in ("full_test", "heldout")
            }
            for k in data["per_k"]
        }
    families["CSRv2-linear"]["retrieval"] = {
        k: r["full_test"] for k, r in adapters["CSRv2-linear"].items()
    }
    return dict(families=families, adapters=adapters)


def query_scores(path, qids, labels, meta):
    """Compute nDCG contributions in manifest order without copying any query text."""
    if digest(path) != meta["rankings_sha256"]:
        raise ValueError(f"Ranking checksum mismatch: {path}")
    with path.open() as stream:
        docs = {r["query_id"]: r["document_ids"] for r in map(json.loads, stream)}
    discount = 1 / np.log2(np.arange(2, 12))
    values = [
        100
        * sum(w for p, w in zip(docs[q], discount, strict=True) if p in labels[q])
        / sum(discount[: len(labels[q])])
        for q in qids
    ]
    np.testing.assert_allclose(np.mean(values), 100 * meta["metrics"]["ndcg_at_10"], atol=1e-8)
    return values


def quality(root):
    """Preserve FP32 references separately from FlashRetrieve's returned rankings."""
    base = root / "E7"
    folder = base / "artifacts/msmarco_1m_inputs"
    labels = read(folder / "qrels.json")
    with (folder / "manifest.jsonl").open() as stream:
        qids = [json.loads(line)["id"] for line in islice(stream, 6980)]
    if (
        len(set(qids)) != 6980
        or set(qids) != set(labels)
        or any(v != 1 for r in labels.values() for v in r.values())
    ):
        raise ValueError("Expected 6,980 queries with binary judgments")
    ref = read(base / "msmarco_1m_scoring/summary.json")
    identity = ref["protocol"]["manifest_sha256"]
    scores = {name: item["metrics"] for name, item in ref["quality"].items()}
    per_query = {}
    checkpoints = {}
    for domain, prefix in SOURCES.items():
        extra = "linear_splade_matched" if domain == "MTEB" else "native_mrl"
        for code in (*HEADS, extra):
            directory = base / f"{prefix}_{code}_quality"
            report = read(directory / "summary.json")
            cfg = report["protocol"]
            if (
                cfg["manifest_sha256"] != identity
                or cfg["qrels_sha256"] != digest(folder / "qrels.json")
                or cfg["dtype"] != "float32"
            ):
                raise ValueError(f"Inconsistent benchmark: {directory}")
            tag = f"{prefix}_{code}"
            if code != "native_mrl":
                checkpoints[tag] = {key: cfg["linear"][key] for key in ("epoch", "sha256")}
            for k in BUDGETS:
                name = f"{code.removesuffix('_matched')}_k{k}"
                item = report["quality"][name]
                key = f"{tag}_k{k}"
                scores[key] = item["metrics"]
                if code == "csrv2_linear" or (code == "native_mrl" and k == 16):
                    per_query[key] = query_scores(
                        directory / "rankings" / f"{name}.jsonl", qids, labels, item
                    )
    return dict(quality=scores, per_query=per_query, checkpoints=checkpoints, manifest=identity)


def samples(row, fields):
    batch = row["samples"]
    if len(batch) != 2000 or row["query_batch_size"] != 512 or row["documents"] != 1000000:
        raise ValueError("Expected 2,000 batches of 512 over one million documents")
    return {key: [s[key] for s in batch] for key in fields if all(key in s for s in batch)}


def timings(root, meta):
    """Retain the sample clocks needed for the paper and keep GPU types separate."""
    scoring = {}
    for run in ("paper_1m_reproduce", "paper_1m_native_scoring", "msmarco_1m_scoring"):
        folder = root / "E7" / run
        group = "mixed" if run.startswith("paper") else "msmarco"
        for case in read(folder / "summary.json")["cases"]:
            method, k = case["case"]["method"], case["case"]["k"]
            if k is None or case["status"] != "complete":
                continue
            # Only aggregate clocks survive for the MS MARCO scoring control.
            if group == "msmarco":
                if "A100" not in case["provenance"]["gpu"]:
                    raise ValueError(f"Wrong GPU for scoring in {folder}")
                scoring[f"{group}_{method}_{k}"] = {
                    name: [clock["mean"]] for name, clock in case["statistics_ms"].items()
                }
                continue
            row = read(folder / case["file"])
            if "A100" not in row["provenance"]["gpu"]:
                raise ValueError(f"Wrong GPU for scoring in {folder}")
            scoring[f"{group}_{method}_{k}"] = samples(
                row, ("backend_ms", "operator_gpu_ms", "score_gpu_ms", "prepare_gpu_ms")
            )
    gpu = []
    for prefix in SOURCES.values():
        for code in (*HEADS, "qwen", "spladev3"):
            if code in ("qwen", "spladev3") and prefix != "rq2_das6":
                continue
            backends = {"qwen": ["gemm"], "linear_mrl": ["gemm"], "spladev3": ["flash"]}.get(
                code, ["spgemm", "gpusparse", "flash"]
            )
            budgets = {"qwen": [2560], "spladev3": [2, 64]}.get(code, BUDGETS)
            for backend in backends:
                flash = backend == "flash"
                for i, k in enumerate(budgets):
                    suffix = "_k2" if code == "spladev3" and k == 2 else ""
                    folder = (
                        root
                        / ("E10" if flash else "E7")
                        / f"{prefix}_{code}_{backend}{suffix}_b512"
                    )
                    row = read(folder / (f"case_k{k}.json" if flash else f"case_{i:03d}.json"))
                    cfg = row["provenance"]["config"]
                    if (
                        "A6000" not in row["provenance"]["gpu"]
                        or cfg["manifest_sha256"] != meta["manifest"]
                    ):
                        raise ValueError(f"Wrong GPU or collection in {folder}")
                    if (
                        code in HEADS
                        and cfg["linear"]["sha256"]
                        != meta["checkpoints"][f"{prefix}_{code}"]["sha256"]
                    ):
                        raise ValueError(f"Wrong checkpoint in {folder}")
                    if (row["k"] if flash else row["case"]["k"]) != (None if code == "qwen" else k):
                        raise ValueError(f"Unexpected budget in {folder}")
                    clocks = samples(
                        row,
                        (
                            "wall_ms",
                            "device_search_wall_ms",
                            "total_ms",
                            "backend_ms",
                            "selection_ms",
                        ),
                    )
                    returned = None
                    if flash:
                        actual = read(folder / "quality.json")["quality"][str(k)]
                        if actual["rankings_sha256"] != row["rankings"]["sha256"]:
                            raise ValueError(f"Wrong rankings in {folder}")
                        returned = actual["metrics"]["mrr_at_10"]
                    gpu.append(
                        dict(
                            prefix=prefix,
                            code=code,
                            k=k,
                            backend=backend,
                            returned=returned,
                            clocks=clocks,
                        )
                    )
    enc = read(root / "E7/paper_1m_encoding/encoding.json")["measurements"]
    return dict(
        scoring=scoring, gpu=gpu, encoding={key: r["document"]["seconds"] for key, r in enc.items()}
    )


def features(root):
    e12 = root / "E12"
    stats = {}
    terms = []
    for code in SPARSE:
        report = read(e12 / f"interpretability_{code}.json")
        coh = report["forward_panel_monosemanticity"]["2"]
        # Keep aggregate, within-task term counts only. The original profiles
        # also include document snippets which are unnecessary for this check.
        if code == "csrv2_released":
            for profile in coh["qualitative_profiles"]:
                if profile["neuron"] in (7719, 3983):
                    terms.extend(
                        dict(
                            feature=profile["neuron"],
                            task=profile["modal_task"],
                            purity=profile["task_purity_raw"],
                            **term,
                        )
                        for term in profile["distinctive_terms_within_modal_task"]
                    )
        pairs = report["forward_query_positive_alignment"]["2"]
        dead = read(e12 / f"dead_hub_{code}.json")["per_k"]
        stats[code] = dict(
            coherence=coh["overall_mean_coherence_lift"],
            pairs=pairs["total_positive_pairs"],
            positive=pairs["mean_shared_active_neurons_pos"],
            random=pairs["mean_shared_active_neurons_rand_same_task"],
            inactive={k: [r["doc_dead_count"], r["hidden_dim"]] for k, r in dead.items()},
        )
    workload = {}
    for key, run in read(root / "E11/transfer18_features/summary.json")["runs"].items():
        workload[key] = {
            pt["k"]: {
                k: pt[k]
                for k in (
                    "mean_posting_visits",
                    "query_features_used",
                    "document_features_used",
                    "fraction_sharing_feature",
                )
            }
            | {role: pt[role]["mean_active"] for role in ("query", "document")}
            for pt in run["points"]
        }
    return dict(
        features=stats,
        feature_terms=terms,
        transfer=rows(e12 / "transfer/transfer.csv"),
        intervention=rows(e12 / "transfer/retrieval.csv"),
        workload=workload,
    )


def export(root: Path, path: Path, tables: Path | None = None):
    """Build the portable archive from primary records, including CPU rank replay."""
    from .lexical import frequencies

    data = benchmarks(root) | quality(root) | features(root)
    data.update(timings(root, data))
    data["cpu"] = cpu.collect(root).to_dict("records")
    data["lexical"] = frequencies(root)
    if tables is not None:
        from .validation import transcribe

        data["targets"] = transcribe(tables)
    return write(path, data)
