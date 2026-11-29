"""CPU-only identity, schedule and finite-gradient audit for E11; no GPU job."""

import json
from pathlib import Path

import torch

from csrv2_repro.common import load_config, provenance, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.linear_mrl import batch_vectors, epoch_batches, training_queries
from csrv2_repro.linear_mrl_run import Validation
from csrv2_repro.splade_adapter import SpladeAdapter, sparse_loss
from csrv2_repro.splits import digest
from csrv2_repro.training_data import RetrievalTrainingDataset


def main():
    torch.set_num_threads(4)
    cfg = load_config("configs/E11_splade_adapter.toml")
    reference = json.loads(Path("results/E10/targeted/preflight.json").read_text())
    data = RetrievalTrainingDataset(cfg["dataset"])
    pool = training_queries(data)
    assert data.dataset_sha256 == reference["dataset_sha256"]
    assert data.manifest_sha256 == reference["manifest_sha256"]
    validation = Validation(data, cfg)
    assert {t: len(v["qids"]) for t, v in validation.tasks.items()} == {
        "NFCorpus": 324,
        "FiQA2018": 500,
    }
    index = json.loads(Path(cfg["evaluation_index"]).read_text())
    assert (
        index["sha256"]
        == reference["evaluation_index_sha256"]
        == digest({k: v for k, v in index.items() if k != "sha256"})
    )
    assert index["training_dataset_sha256"] == data.dataset_sha256
    assert index["manifest_sha256"] == data.manifest_sha256
    checked = {}
    for name, task in index["tasks"].items():
        assert not set(task["heldout_ids"]) & set(data.query_ids(name))
        assert not set(task["heldout_ids"]) & set(task["training_overlap_ids"])
        for shard in task["shards"]:
            path = shard["path"]
            if path not in checked:
                checked[path] = file_sha256(Path(path))
            assert checked[path] == shard["sha256"]
    hashes = []
    for epoch in range(cfg["epochs"]):
        plan = epoch_batches(pool, cfg["batch_queries"], cfg["seed"], epoch)
        assert len(plan) == 111 and sum(len(q) for _, q, _ in plan) == 13751
        hashes.append(digest(plan))
    assert digest(hashes) == reference["original_sampling_sha256"]
    assert 111 * cfg["epochs"] == reference["optimizer_steps"] == 14208
    assert cfg["regularization_warmup_steps"] == 14208 // 3
    task, qs, ds = epoch_batches(pool, cfg["batch_queries"], cfg["seed"], 0)[0]
    q, d, mask = batch_vectors(data, task, qs, ds, "cpu")
    records, initial_digest = [], None
    for lam in cfg["lambdas"]:
        torch.manual_seed(cfg["seed"])
        model = SpladeAdapter(cfg["embedding_dim"], cfg["output_dim"])
        import hashlib

        checksum = hashlib.sha256(model.projection.weight.detach().numpy().tobytes()).hexdigest()
        if initial_digest is None:
            initial_digest = checksum
        assert initial_digest == checksum
        qz, dz = model(q), model(d)
        loss, parts = sparse_loss(qz, dz, mask, lam, lam)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for p in model.parameters()
        )
        records.append(
            dict(
                lambda_q=lam,
                lambda_d=lam,
                first_batch_task=task,
                query_count=len(qs),
                unique_documents=len(ds),
                loss=float(loss.detach()),
                contrastive_loss=parts[0].item(),
                query_flops=parts[1].item(),
                document_flops=parts[2].item(),
                query_mean_nnz=qz.count_nonzero(1).float().mean().item(),
                document_mean_nnz=dz.count_nonzero(1).float().mean().item(),
                finite_nonzero_gradients=True,
            )
        )
    files = [
        "src/csrv2_repro/splade_adapter.py",
        "src/csrv2_repro/splade_adapter_run.py",
        "src/csrv2_repro/linear_mrl.py",
        "src/csrv2_repro/linear_mrl_run.py",
        "src/csrv2_repro/e5_evaluate.py",
        "src/csrv2_repro/training_data.py",
        "src/csrv2_repro/staged_training_data.py",
        "configs/E11_splade_adapter.toml",
        "jobs/snellius/E11_splade_adapter.job",
        "tests/test_splade_adapter.py",
        "scripts/preflight_e11.py",
        "uv.lock",
    ]
    write_json(
        Path("results/E11/preflight.json"),
        dict(
            decision="D-034",
            provenance=provenance(cfg),
            dataset_sha256=data.dataset_sha256,
            manifest_sha256=data.manifest_sha256,
            evaluation_index_sha256=index["sha256"],
            evaluation_shards_verified=len(checked),
            sampling_sha256=digest(hashes),
            sampling_matches_E10=True,
            optimizer_steps=14208,
            train_queries={t: len(q) for t, q in pool.items()},
            validation_queries={t: len(v["qids"]) for t, v in validation.tasks.items()},
            initialization_sha256=initial_digest,
            projection_parameters=2560 * 10240 + 10240,
            validation_overrides_sha256=file_sha256(Path(cfg["validation_overrides"])),
            source_sha256={p: file_sha256(Path(p)) for p in files},
            trials=records,
            optimizer_updates=0,
            time_limits={"trial": "00:55:00", "evaluation": "00:40:00"},
        ),
    )
    print(
        "E11 preflight passed: identical128 sampling plans, intact splits/caches, both validation tasks, finite gradients.",
        flush=True,
    )


if __name__ == "__main__":
    main()
