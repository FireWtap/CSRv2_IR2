"""Isolate published evaluator operations on the E7 cached MRL workload."""

import argparse
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from csrv2_repro import e7_profiling as e7


def operations(
    corpus: torch.Tensor,
    raw_corpus: torch.Tensor,
    raw_queries: torch.Tensor,
    top_n: int,
) -> Iterator[tuple[str, Callable[[], object]]]:
    """Yield fixed operations for one outer batch, with the same prepared vectors."""
    queries = F.normalize(raw_queries, dim=1)
    yield "e7_top10", lambda: e7.search_topk([corpus], queries, top_n)
    yield "query_major_top10", lambda: (queries @ corpus.T).topk(top_n, dim=1)
    yield "query_major_top10_with_corpus_normalize", lambda: (
        queries @ F.normalize(raw_corpus, dim=1).T
    ).topk(top_n, dim=1)
    yield "full_sort", lambda: (queries @ corpus.T).argsort(dim=1, descending=True)
    yield "full_sort_cpu", lambda: (queries @ corpus.T).argsort(dim=1, descending=True).cpu()

    def grouped_top10(size: int, normalize: bool = False) -> None:
        """Process all queries in order with the specified per-call work."""
        for group in queries.split(size):
            docs = F.normalize(raw_corpus, dim=1) if normalize else corpus
            (group @ docs.T).topk(top_n, dim=1)

    def csr_v1_style() -> None:
        """Replay the original dense search helper on one raw query at a time."""
        for query in raw_queries.split(1):
            query = F.normalize(query, dim=1)
            docs = F.normalize(raw_corpus, dim=1)
            scores = (docs @ query.T).squeeze(1)
            scores.topk(top_n).indices.cpu().numpy()

    yield "groups_of_64", lambda: grouped_top10(64)
    yield "one_query_at_a_time", lambda: grouped_top10(1)
    yield "one_query_normalize", lambda: grouped_top10(1, normalize=True)
    yield "csr_v1_style", csr_v1_style


def measure(operation: Callable[[], object], device: torch.device) -> float:
    """Time one synchronized operation in milliseconds."""
    e7.sync(device)
    start = time.perf_counter()
    output = operation()
    e7.sync(device)
    elapsed = (time.perf_counter() - start) * 1000
    del output
    return elapsed


def measure_selection_layout(
    corpus: torch.Tensor, queries: torch.Tensor, top_n: int
) -> dict[str, list[float]]:
    """Time top-k on identical scores laid out by document or query."""
    by_document = corpus @ queries.T  # [documents, queries]
    by_query = by_document.T.contiguous()  # [queries, documents]
    expected = by_document.topk(top_n, dim=0).values
    torch.testing.assert_close(by_query.topk(top_n, dim=1).values.T, expected)
    cases = [
        ("selection_document_major", lambda: by_document.topk(top_n, dim=0)),
        ("selection_query_major", lambda: by_query.topk(top_n, dim=1)),
    ]
    timings: dict[str, list[float]] = {name: [] for name, _ in cases}
    for round_index in range(5):
        order = cases if round_index % 2 == 0 else reversed(cases)
        for name, operation in order:
            timings[name].append(measure(operation, corpus.device))
    return timings


@torch.inference_mode()
def main() -> None:
    """Run the paired diagnostic at widths 2 and 64 and save every case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = e7.load_config(args.config)
    cfg["run_name"] = "retrieval8_1m_mrl_timing_audit"
    logging.basicConfig(level=logging.INFO)
    if not torch.cuda.is_available():
        parser.error("The 1M timing diagnostic requires CUDA")
    device = torch.device("cuda")
    rows = e7.load_rows(cfg)
    vectors, _ = e7.load_cached(cfg, rows, e7.upstream_prompts(), Path(cfg["cache_root"]))
    _, indices, _ = next(e7.search_corpora(cfg, rows))
    batch_size = cfg["query_batch_size"]
    top_n = cfg["top_n"]
    if indices is None or len(indices) != 1_000_000 or batch_size != 512:
        raise ValueError("Expected the E7 workload of 1M repeated rows and 512 queries per batch")

    result_path = e7.RESULTS / "E7" / cfg["run_name"] / "timing_audit.json"
    result = dict(provenance=e7.provenance(cfg), documents=len(indices), query_batch_size=batch_size,
                  widths=[2, 64],
                  warmups_per_case=1, measured_batches_per_case=5, measurements=[])
    for width in (2, 64):
        raw = torch.from_numpy(vectors["dense", "document"][:, :width][indices]).to(device)
        corpus = F.normalize(raw, dim=1)
        raw_queries = torch.from_numpy(
            np.ascontiguousarray(vectors["dense", "query"][:, :width])
        ).to(device)
        batches = e7.query_batches(raw_queries, batch_size)
        warmup = dict(operations(corpus, raw, next(batches), top_n))
        for operation in warmup.values():
            measure(operation, device)
        samples = {name: [] for name in warmup}
        for round_index in range(5):
            cases = list(operations(corpus, raw, next(batches), top_n))
            offset = round_index % len(cases)
            for name, operation in cases[offset:] + cases[:offset]:
                samples[name].append(measure(operation, device))
        samples.update(measure_selection_layout(corpus, F.normalize(next(batches), dim=1), top_n))
        for name, times in samples.items():
            mean = float(np.mean(times))
            result["measurements"].append(dict(width=width, case=name, samples_ms_per_batch=times,
                                               ms_per_batch_mean=mean, ms_per_query=mean / batch_size))
            print(f"{width=} {name}: {mean:.3f} ms/batch", flush=True)
        e7.write_json(result_path, result)


if __name__ == "__main__":
    main()
