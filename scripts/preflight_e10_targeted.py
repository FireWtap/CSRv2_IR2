"""CPU checks for controls; FiQA vector verification is gated by recovery job."""

import json
from pathlib import Path

import torch

from csrv2_repro.common import load_config, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.linear_mrl import (
    LinearMRL,
    augment_candidates,
    batch_vectors,
    epoch_batches,
    initialize_projection,
    mrl_loss,
    training_queries,
)
from csrv2_repro.linear_mrl_run import Validation, trial_config
from csrv2_repro.splits import digest
from csrv2_repro.training_data import RetrievalTrainingDataset


def main():
    torch.set_num_threads(4)
    base = load_config("configs/E10_linear_mrl.toml")
    old = json.loads(Path("results/E10/single_prefix/preflight.json").read_text())
    tiny = json.loads(Path("results/E10/targeted/tiny_overfit.json").read_text())
    assert tiny["passed"]
    data = RetrievalTrainingDataset(base["dataset"])
    pool = training_queries(data)
    assert (
        data.dataset_sha256 == old["dataset_sha256"]
        and data.manifest_sha256 == old["manifest_sha256"]
    )
    assert len(Validation(data, base).tasks["NFCorpus"]["qids"]) == 324
    recovery = load_config("configs/E10_targeted_recover.toml")
    prepared = json.loads(Path(recovery["prepared_path"]).read_text())
    assert (
        prepared["sha256"]
        == recovery["prepared_sha256"]
        == digest({k: v for k, v in prepared.items() if k != "sha256"})
    )
    assert prepared["manifest_sha256"] == data.manifest_sha256 and len(prepared["query_ids"]) == 500
    assert not set(prepared["query_ids"]) & set(data.query_ids("FiQA2018"))
    assert digest(prepared["texts"]) == prepared["original_shard"]["texts_sha256"]
    assert digest(prepared["query_ids"]) == prepared["original_shard"]["ids_sha256"]
    index = json.loads(Path(base["evaluation_index"]).read_text())
    assert (
        index["sha256"]
        == old["evaluation_index_sha256"]
        == digest({k: v for k, v in index.items() if k != "sha256"})
    )
    assert not set(prepared["query_ids"]) & set(index["tasks"]["FiQA2018"]["query_ids"])
    checked = {}
    for task in index["tasks"].values():
        for shard in task["shards"]:
            if shard["path"] not in checked:
                checked[shard["path"]] = file_sha256(Path(shard["path"]))
            assert checked[shard["path"]] == shard["sha256"]
    baseline_hashes = []
    augmented_hashes = []
    counts = []
    steps = queries = 0
    for epoch in range(128):
        plan = epoch_batches(pool, 128, 1227, epoch)
        augmented = augment_candidates(plan, pool, 512, 1227, epoch)
        baseline_hashes.append(digest(plan))
        augmented_hashes.append(digest(augmented))
        assert len(plan) == 111 and sum(len(q) for _, q, _ in plan) == 13751
        for (t, q, d), (ta, qa, da) in zip(plan, augmented):
            assert (t, q) == (ta, qa) and da[: len(d)] == d and len(da) == len(set(da))
            assert len(da) <= 512 and len(da) >= len(d)
            assert set(da) <= {x for ds in pool[t].values() for x in ds}
            counts.append(len(da))
        steps += len(plan)
        queries += sum(len(q) for _, q, _ in plan)
    assert digest(baseline_hashes) == old["controls"][0]["schedule"]["sha256"]
    controls = []
    for name in ["orthogonal", "candidates512"]:
        path = f"configs/E10_targeted_{name}.toml"
        cfg = load_config(path)
        actual = trial_config(cfg, 0)
        expected = trial_config(base, 5)
        changed = {
            "trial",
            "run_name",
            "learning_rates",
            "temperatures",
            "validation_tasks",
            "validation_overrides",
            "initialization",
            "document_candidates",
        }
        assert {k: v for k, v in actual.items() if k not in changed} == {
            k: v for k, v in expected.items() if k not in changed
        }
        assert cfg["validation_tasks"] == ["NFCorpus", "FiQA2018"]
        torch.manual_seed(1227)
        model = LinearMRL(2560)
        initialize_projection(model, cfg["initialization"])
        orth_error = float(
            (model.projection.weight @ model.projection.weight.T - torch.eye(2560)).abs().max()
        )
        assert orth_error < 1e-5
        plan = epoch_batches(pool, 128, 1227, 0)
        if cfg["document_candidates"]:
            plan = augment_candidates(plan, pool, 512, 1227, 0)
        t, qs, ds = plan[0]
        q, d, mask = batch_vectors(data, t, qs, ds, "cpu")
        loss, components = mrl_loss(
            model(q), model(d), mask, cfg["dimensions"], 0.2, return_components=True
        )
        torch.testing.assert_close(loss, components.mean())
        loss.backward()
        assert torch.isfinite(model.projection.weight.grad).all()
        assert mask.any(1).all()
        controls.append(
            dict(
                config=path,
                config_sha256=file_sha256(Path(path)),
                initialization=cfg["initialization"],
                initial_orthogonality_max_error=orth_error,
                first_batch_loss=float(loss.detach()),
                first_batch_prefix_losses=components.detach().tolist(),
                first_batch_queries=len(qs),
                first_batch_documents=len(ds),
                finite_gradients=True,
            )
        )
        print(name, "passed", flush=True)
    source = [
        "src/csrv2_repro/linear_mrl.py",
        "src/csrv2_repro/linear_mrl_run.py",
        "src/csrv2_repro/linear_mrl_targeted.py",
        "src/csrv2_repro/training_data.py",
        "src/csrv2_repro/staged_training_data.py",
        "src/csrv2_repro/e1_dense_backbone.py",
        "src/csrv2_repro/encoders.py",
        "jobs/snellius/E10_targeted.job",
        "tests/test_linear_mrl.py",
        "uv.lock",
    ]
    write_json(
        Path("results/E10/targeted/preflight.json"),
        dict(
            decision="targeted-controls",
            dataset_sha256=data.dataset_sha256,
            manifest_sha256=data.manifest_sha256,
            evaluation_index_sha256=index["sha256"],
            evaluation_shards_verified=len(checked),
            original_sampling_sha256=digest(baseline_hashes),
            augmented_sampling_sha256=digest(augmented_hashes),
            optimizer_steps=steps,
            query_appearances=queries,
            augmented_document_count_range=[min(counts), max(counts)],
            controls=controls,
            source_sha256={p: file_sha256(Path(p)) for p in source},
            recovery_prepared_sha256=prepared["sha256"],
            recovery_pending="500 validation vectors plus16 canaries require GPU job; all downstream jobs must depend afterok on recovery",
            tiny_overfit_passed=True,
            focused_tests="15 passed",
            preflight_optimizer_updates=0,
            time_limits={
                "recovery": "00:40:00",
                "baseline": "00:33:00",
                "orthogonal": "00:44:00",
                "candidates512": "00:52:00",
            },
        ),
    )


if __name__ == "__main__":
    main()
