"""Bounded correctness/latency pilot only; never launches the production sweep."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from .. import checks, data, measurement, selection
from ..benchmark import query_batch, verify_search
from . import build_index, load_index, prepare_queries, save_index, score


def fixtures(device: torch.device, scorer=score) -> list[dict]:
    """Test long/empty postings, partial tiles, changed/zero queries, signed values and ties."""
    results = []
    generator = torch.Generator(device=device).manual_seed(31)
    for k in (2, 4, 8, 16, 32, 64):
        docs = torch.zeros((259, 131), device=device)
        queries = torch.zeros((37, 131), device=device)
        for matrix in (docs, queries):
            ids = torch.rand(matrix.shape, device=device, generator=generator).argsort(1)[:, :k]
            matrix.scatter_(1, ids, torch.rand(ids.shape, device=device, generator=generator))
            matrix[:, 0] = 0.2  # Posting longer than the 128-entry kernel tile.
        docs[0] = 0
        docs[1] = docs[2]
        queries[0] = 0
        queries[1] = 0
        queries[1, 0] = 1
        index = build_index(docs.to_sparse_csr())
        for variant, q in (
            ("initial", queries),
            ("changed", queries.roll(1, 1)),
            ("zeros", queries * 0),
            ("signed", queries.neg()),
        ):
            actual = scorer(index, prepare_queries(q))
            expected = q @ docs.T
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            best, ids = actual.topk(10, dim=1)
            torch.testing.assert_close(best, expected.topk(10, dim=1).values, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(expected.gather(1, ids), best, atol=2e-5, rtol=2e-5)
            results.append(dict(k=k, variant=variant, passed=True))
    empty = build_index(torch.zeros((17, 11), device=device).to_sparse_csr())
    actual = scorer(empty, prepare_queries(torch.ones((3, 11), device=device)))
    torch.testing.assert_close(actual, torch.zeros_like(actual))
    return results + [dict(variant="empty_index", passed=True)]


@torch.inference_mode()
def run(cfg: dict) -> dict:
    """Read cached CSRv2 once; verify and time the new backend on a fixed real subset."""
    device = torch.device("cuda")
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Pilot requires an allocated A100")
    torch.set_float32_matmul_precision("highest")
    root = data.RESULTS / "E10" / cfg["run_name"]
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    artifact = data.path_value(cfg["index_dir"])
    artifact.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent
    result = dict(
        status="initializing",
        provenance=data.provenance(cfg),
        cases=[],
        scope="Pilot, not production timing or relevance evaluation",
        source_sha256={
            p.name: data.digest(p) for p in source.iterdir() if p.suffix in (".py", ".json")
        },
    )
    start = time.perf_counter()
    try:
        result["fixtures"] = fixtures(device)
        rows = data.load_rows(cfg)
        vectors, paths = data.load_vectors(cfg, rows, ("csrv2",))
        count = len(vectors["csrv2", "document"])
        indices = np.sort(
            np.random.default_rng(42).choice(count, cfg["pilot_documents"], replace=False)
        )
        np.save(artifact / "corpus_rows.npy", indices)
        result.update(
            input_files=paths,
            documents=len(indices),
            original_documents=count,
            queries=len(vectors["csrv2", "query"]),
            query_batch_size=cfg["query_batch_size"],
            corpus_rows_sha256=data.digest(artifact / "corpus_rows.npy"),
        )
        sae = (
            SparseAutoEncoder.load(
                cfg["csrv2"]["model"],
                subfolder="3_SparseAutoEncoder",
                revision=cfg["csrv2"]["revision"],
            )
            .to(device)
            .eval()
        )
        for k in cfg["ks"]:
            print(f"Pilot k={k}: projecting cached vectors", flush=True)
            queries, documents = data.representation(
                vectors, "csrv2", k, sae, len(indices), device, indices, cfg["prepare_batch_size"]
            )
            before = time.perf_counter()
            index = build_index(documents[0])
            measurement.sync(device)
            build_seconds = time.perf_counter() - before
            identity = dict(
                manifest=cfg["manifest_sha256"],
                model=cfg["csrv2"],
                k=k,
                corpus_rows_sha256=result["corpus_rows_sha256"],
                normalization="L2",
            )
            index_path = artifact / f"k{k}"
            save_index(index, index_path, identity)
            restored = load_index(index_path, identity, device)
            for left, right in zip(
                (index.offsets, index.ids, index.weights),
                (restored.offsets, restored.ids, restored.weights),
            ):
                torch.testing.assert_close(left, right, atol=0, rtol=0)
            del index
            index = restored
            first = query_batch(queries, 0, cfg["query_batch_size"])
            output = score(index, prepare_queries(first))
            case = dict(
                k=k,
                documents=len(indices),
                corpus_blocks=1,
                build_seconds=build_seconds,
                index_bytes=index.storage_bytes(),
                index_file_sha256=data.digest(index_path / "index.npz"),
                score_check=checks.check_scores(output.T, documents[0], first),
            )
            actual = selection.select(output, 10, "dense_topk")
            case["ranking_check"] = verify_search(documents, first, actual, 10)
            del output, actual
            markers = measurement.Markers(device, 1)
            for scope in ("scoring", "search"):
                samples = []
                for i in range(cfg["search_warmup"] + cfg["search_rounds"]):
                    batch = query_batch(
                        queries, i * cfg["query_batch_size"], cfg["query_batch_size"]
                    )
                    # Match existing scoring scope: pack input operands before its timer.
                    if scope == "scoring":
                        batch = prepare_queries(batch)
                    output, sample = measurement.measure(
                        lambda index=index,
                        batch=batch,
                        scope=scope,
                        markers=markers: measurement.execute(
                            [index], batch, "gpu_inverted", "dense_topk", 10, scope, markers
                        ),
                        device,
                        markers,
                    )
                    del output
                    if i >= cfg["search_warmup"]:
                        samples.append(dict(round=i - cfg["search_warmup"], **sample))
                case[f"{scope}_samples"] = samples
                case[f"{scope}_statistics_ms"] = measurement.summarize(samples)
            batch = query_batch(queries, 0, cfg["query_batch_size"])
            case["marker_calibration"] = measurement.calibrate(
                lambda marks, index=index, batch=batch: measurement.execute(
                    [index], batch, "gpu_inverted", "dense_topk", 10, "search", marks
                ),
                device,
                markers,
                5,
                0.02,
            )
            case["status"] = "passed"
            result["cases"].append(case)
            measurement.save(root / f"k{k}.json", case)
            measurement.save(root / "summary.json", result)
            print(f"Pilot k={k}: correctness, persistence and timing passed", flush=True)
            del index, restored, documents, queries, first, batch, markers
            gc.collect()
            torch.cuda.empty_cache()
        result.update(status="passed", invocation_wall_seconds=time.perf_counter() - start)
        return result
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        measurement.save(root / "summary.json", result)


def main() -> None:
    """Run only the explicitly configured pilot; production remains a separate decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--baselines-only",
        action="store_true",
        help="Only native SpMM/MRL on the previous pilot subset; do not rerun inverted search",
    )
    modes.add_argument(
        "--partitioned-comparison",
        action="store_true",
        help="Paired scoring-only comparison of current and partitioned kernels",
    )
    modes.add_argument(
        "--gather-comparison",
        action="store_true",
        help="Compare document-owned accumulation, partitioned postings and native SpMM",
    )
    args = parser.parse_args()
    if args.gather_comparison:
        from .gather_comparison import run as run_gather

        run_gather(data.load_config(args.config))
    elif args.partitioned_comparison:
        from .paired import run as run_paired

        run_paired(data.load_config(args.config))
    elif args.baselines_only:
        from .baselines import run as run_baselines

        run_baselines(data.load_config(args.config))
    else:
        run(data.load_config(args.config))


if __name__ == "__main__":
    main()
