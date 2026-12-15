"""CPU-only full-data/schedule/numeric/validation preflight; no optimizer updates."""

import argparse
from pathlib import Path

import numpy as np
import torch

from csrv2_repro.common import load_config, provenance, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.sae_pilot import _loss, _model
from csrv2_repro.sae_sampling import RowFrequencySampler
from csrv2_repro.sae_train import prepare_schedule
from csrv2_repro.training_data import RetrievalTrainingDataset, collate_training_items
from csrv2_repro.training_monitor import TrainingMonitor


class EagerDataset(RetrievalTrainingDataset):
    def _open_shard(self, spec):
        super()._open_shard(spec)
        if isinstance(self._arrays[spec["path"]], np.memmap):
            self._arrays[spec["path"]] = np.load(spec["path"], allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--monitor-output", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(4)
    dataset = EagerDataset(cfg["dataset"])
    sampler = RowFrequencySampler(dataset, cfg["batch_size"], cfg["seed"])
    schedule = prepare_schedule(sampler, cfg["epochs"])
    torch.manual_seed(cfg["seed"])
    model = _model(cfg, cfg["target_k"], "cpu")
    monitor = TrainingMonitor(dataset, cfg, args.monitor_output)
    initial_quality = monitor(model, 0, 0, sum(s["batch_count"] for s in schedule))
    batch = collate_training_items([dataset[i] for i in next(sampler.batches()).indices])
    losses = _loss(model, batch, cfg["initial_k"], cfg)
    losses["total"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(torch.isfinite(p).all() for p in model.parameters())
    source_files = [Path(__file__), *[Path("src/csrv2_repro") / n for n in (
        "author_sae.py", "sae_pilot.py", "sae_train.py", "sae_sampling.py", "training_monitor.py",
    )]]
    result = dict(
        provenance=provenance(cfg), script_sha256=file_sha256(Path(__file__)),
        source_sha256={str(p): file_sha256(p) for p in source_files},
        dataset_sha256=dataset.dataset_sha256, manifest_sha256=dataset.manifest_sha256,
        all_shards_verified=True, optimizer_steps=0, separate_gpu_job=False,
        schedule=schedule, total_optimizer_steps=sum(s["batch_count"] for s in schedule),
        total_row_appearances=sum(s["row_appearances"] for s in schedule),
        first_batch_rows=len(batch["keys"]), first_batch_unique_items=len(set(batch["keys"])),
        first_batch_positive_edges=int(batch["positive_mask"].sum()),
        initial_loss={k: v.item() for k, v in losses.items()},
        finite_gradients=True, initial_validation=initial_quality,
    )
    write_json(Path(args.output), result)
    print({k: result[k] for k in ("total_optimizer_steps", "total_row_appearances", "initial_loss")})


if __name__ == "__main__":
    main()
