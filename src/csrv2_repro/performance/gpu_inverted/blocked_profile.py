"""One separately profiled k62 batch; never use profiler replay as latency data."""

import argparse
from pathlib import Path

import torch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from .. import checks, data, measurement
from ..benchmark import query_batch
from . import blocked, prepare_queries


@torch.inference_mode()
def run(config: Path) -> None:
    """Rebuild only document metadata; warm/check before capturing one scoring kernel."""
    cfg = data.load_config(config)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    rows = data.load_rows(cfg)
    vectors, paths = data.load_vectors(cfg, rows, ("csrv2",))
    k = cfg["ks"][-1]
    sae = (
        SparseAutoEncoder.load(
            cfg["csrv2"]["model"],
            subfolder="3_SparseAutoEncoder",
            revision=cfg["csrv2"]["revision"],
        )
        .to(device)
        .eval()
    )
    queries, docs = data.representation(
        vectors, "csrv2", k, sae, 1_000_000, device, None, cfg["prepare_batch_size"]
    )
    index = blocked.prepare_documents(docs[0])
    first = query_batch(queries, 0, cfg["query_batch_size"])
    operand = prepare_queries(first)
    output = blocked.score(index, operand)
    check = checks.check_scores(output.T, docs[0], first)
    del output, docs, vectors, sae, rows
    for _ in range(10):
        output = blocked.score(index, operand)
        del output
    measurement.sync(device)
    # Nsight starts with capture disabled, so setup and reference operations are excluded.
    torch.cuda.cudart().cudaProfilerStart()
    output = blocked.score(index, operand)
    measurement.sync(device)
    torch.cuda.cudart().cudaProfilerStop()
    measurement.save(
        data.RESULTS / "E7" / cfg["run_name"] / "profile_batch.json",
        dict(
            k=k,
            score_check=check,
            output_shape=list(output.shape),
            input_files=paths,
            scope="One scoring kernel; profiling overhead excluded from benchmark samples",
        ),
    )


def main() -> None:
    """Accept only the pilot config, with no benchmark or baseline rerun modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    run(parser.parse_args().config)


if __name__ == "__main__":
    main()
