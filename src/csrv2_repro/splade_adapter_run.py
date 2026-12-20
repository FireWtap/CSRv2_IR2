"""E11: validation-only sparsity search, followed by frozen-checkpoint dual evaluation."""

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import pytrec_eval
import torch

from .common import REPO_ROOT, load_config, provenance, write_json
from .e3_missing_queries import file_sha256
from .e5_evaluate import IndexedHeadEncoder, score_protocols
from .linear_mrl import batch_vectors, epoch_batches, training_queries
from .linear_mrl_run import Validation, read, save_checkpoint
from .splade_adapter import SpladeAdapter, dot_similarity, prune, regularization_scale, sparse_loss
from .splits import digest
from .staged_training_data import StagedRetrievalTrainingDataset


class DotEncoder(IndexedHeadEncoder):
    similarity = staticmethod(dot_similarity)

    def encode(self, sentences, *, prompt_type, **kwargs):
        z = super().encode(sentences, prompt_type=prompt_type, **kwargs)
        key = str(self.k) if self.k is not None else "natural"
        entry = self.sparsity.setdefault(key, {}).setdefault(
            prompt_type.value, dict(rows=0, total_nnz=0, zero_vectors=0)
        )
        counts = z.count_nonzero(dim=1)
        entry["rows"] += len(z)
        entry["total_nnz"] += int(counts.sum())
        entry["zero_vectors"] += int((counts == 0).sum())
        entry["mean_nnz"] = entry["total_nnz"] / entry["rows"]
        return z

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sparsity = {}


def trial_config(cfg, trial):
    if not 0 <= trial < len(cfg["lambdas"]):
        raise ValueError("invalid trial")
    return {
        **cfg,
        "trial": trial,
        "lambda_q": cfg["lambdas"][trial],
        "lambda_d": cfg["lambdas"][trial],
    }


def budgets(cfg):
    return [("natural", None)] + [(str(k), k) for k in cfg["ks"]]


def health(z):
    counts = z.count_nonzero(dim=1)
    return dict(
        rows=len(z), mean_nnz=counts.float().mean().item(), zero_vectors=int((counts == 0).sum())
    )


class SparseValidation(Validation):
    """Reuse audited native-validation inputs; replace prefix/cosine by TopK/dot."""

    @torch.inference_mode()
    def score(self, model, cfg):
        device = next(model.parameters()).device
        scores, sparsity = {}, {}
        was_training = model.training
        model.eval()
        for task, data in self.tasks.items():
            qz = model(data["queries"].to(device))
            dz = torch.cat([model(x.to(device)) for x in data["docs"].split(1024)])
            if not torch.isfinite(qz).all() or not torch.isfinite(dz).all():
                raise FloatingPointError("nonfinite validation representations")
            scores[task], sparsity[task] = {}, {}
            doc_rows = {d: i for i, d in enumerate(data["dids"])}
            evaluator = pytrec_eval.RelevanceEvaluator(data["qrels"], {"ndcg_cut.10"})
            for label, k in budgets(cfg):
                q, d = prune(qz, k), prune(dz, k)
                sparsity[task][label] = dict(query=health(q), document=health(d))
                rankings = {}
                for start in range(0, len(q), 64):
                    similarities = dot_similarity(q[start : start + 64], d)
                    if not torch.isfinite(similarities).all():
                        raise FloatingPointError("nonfinite validation scores")
                    if data["ignore_identical_ids"]:
                        for row, qid in enumerate(data["qids"][start : start + 64]):
                            if qid in doc_rows:
                                similarities[row, doc_rows[qid]] = -torch.inf
                    values, indices = similarities.topk(min(100, len(d)), dim=1)
                    for qid, vs, ix in zip(
                        data["qids"][start : start + 64], values.tolist(), indices.tolist()
                    ):
                        rankings[qid] = {
                            data["dids"][j]: v for j, v in zip(ix, vs) if math.isfinite(v)
                        }
                per_query = evaluator.evaluate(rankings)
                if set(per_query) != set(data["qids"]):
                    raise ValueError("missing validation scores")
                scores[task][label] = float(
                    100 * np.mean([v["ndcg_cut_10"] for v in per_query.values()])
                )
                del q, d
            del qz, dz
        # Natural sparsity is a diagnostic, not an extra selection dimension.
        macro = float(np.mean([v[str(k)] for v in scores.values() for k in cfg["ks"]]))
        model.train(was_training)
        return dict(selection_score=macro, per_task=scores, sparsity=sparsity)


def train(cfg, output, stage, config_path):
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    data = StagedRetrievalTrainingDataset(cfg["dataset"], stage)
    pool = training_queries(data)
    validation = SparseValidation(data, cfg)
    model = SpladeAdapter(cfg["embedding_dim"], cfg["output_dim"]).cuda()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    source = provenance(cfg)
    source["reviewed_source_commit"] = os.environ.get("TRAIN_COMMIT")
    source["source_sha256"] = {
        p: file_sha256(REPO_ROOT / p)
        for p in [
            "src/csrv2_repro/splade_adapter.py",
            "src/csrv2_repro/splade_adapter_run.py",
            "src/csrv2_repro/linear_mrl.py",
            "src/csrv2_repro/linear_mrl_run.py",
            "src/csrv2_repro/training_data.py",
            "src/csrv2_repro/staged_training_data.py",
            "src/csrv2_repro/e5_evaluate.py",
            str(config_path),
            "uv.lock",
        ]
    }
    source["validation_overrides_sha256"] = (
        file_sha256(Path(cfg["validation_overrides"])) if cfg.get("validation_overrides") else None
    )
    identity = dict(dataset_sha256=data.dataset_sha256, manifest_sha256=data.manifest_sha256)
    history, global_step, best, best_epoch = [], 0, -math.inf, None

    def checkpoint(**extra):
        return dict(
            state_dict=model.state_dict(),
            config=cfg,
            provenance=source,
            identity=identity,
            global_step=global_step,
            **extra,
        )

    save_checkpoint(output / "initial.pth", checkpoint(epoch=0))

    def validate(epoch):
        nonlocal best, best_epoch
        result = dict(epoch=epoch, global_step=global_step, **validation.score(model, cfg))
        write_json(output / "validation" / f"epoch-{epoch:03d}.json", result)
        if result["selection_score"] > best:
            best, best_epoch = result["selection_score"], epoch
            save_checkpoint(output / "best.pth", checkpoint(epoch=epoch, validation=result))
        print(
            f"Validation epoch {epoch}: {result['selection_score']:.6f}; best={best:.6f} at {best_epoch}",
            flush=True,
        )

    validate(0)
    max_steps = cfg.get("max_steps")
    for epoch in range(cfg["epochs"]):
        plan = epoch_batches(pool, cfg["batch_queries"], cfg["seed"], epoch)
        if not plan:
            raise ValueError("no usable batches")
        totals = np.zeros(4)
        query_count = doc_count = q_nonzero = d_nonzero = q_zero = d_zero = epoch_steps = 0
        for task, qids, dids in plan:
            if max_steps is not None and global_step >= max_steps:
                break
            q, d, positives = batch_vectors(data, task, qids, dids, "cuda")
            optimizer.zero_grad(set_to_none=True)
            qz, dz = model(q), model(d)
            scale = regularization_scale(global_step + 1, cfg["regularization_warmup_steps"])
            loss, parts = sparse_loss(
                qz, dz, positives, cfg["lambda_q"] * scale, cfg["lambda_d"] * scale
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("nonfinite/missing gradient")
            optimizer.step()
            totals += np.array([x.item() for x in (loss, *parts)]) * len(qids)
            qn, dn = qz.detach().count_nonzero(1), dz.detach().count_nonzero(1)
            q_nonzero += int(qn.sum())
            d_nonzero += int(dn.sum())
            q_zero += int((qn == 0).sum())
            d_zero += int((dn == 0).sum())
            query_count += len(qids)
            doc_count += len(dids)
            epoch_steps += 1
            global_step += 1
        reached_max = max_steps is not None and global_step >= max_steps
        entry = dict(
            epoch=epoch + 1,
            steps=epoch_steps,
            queries=query_count,
            **dict(
                zip(
                    ["loss", "contrastive_loss", "query_flops", "document_flops"],
                    (totals / query_count).tolist(),
                )
            ),
            query_mean_nnz=q_nonzero / query_count,
            document_mean_nnz=d_nonzero / doc_count,
            query_zero_fraction=q_zero / query_count,
            document_zero_fraction=d_zero / doc_count,
            regularization_scale=scale,
        )
        history.append(entry)
        print(f"Epoch {epoch + 1}: {entry}", flush=True)
        is_final = reached_max or epoch + 1 == cfg["epochs"]
        if (epoch + 1) % cfg["validate_every"] == 0 or is_final:
            validate(epoch + 1)
            save_checkpoint(
                output / "last.pth", checkpoint(epoch=epoch + 1, optimizer=optimizer.state_dict())
            )
        write_json(
            output / "progress.json",
            dict(
                completed_epochs=epoch + 1,
                global_step=global_step,
                best_epoch=best_epoch,
                best_validation_score=best,
                history=history,
                elapsed_seconds=time.monotonic() - started,
            ),
        )
        if reached_max:
            break
    write_json(
        output / "summary.json",
        dict(
            status="completed",
            config=cfg,
            provenance=source,
            identity=identity,
            completed_epochs=len(history),
            global_step=global_step,
            best_epoch=best_epoch,
            best_validation_score=best,
            checkpoint_sha256={
                name: file_sha256(output / f"{name}.pth") for name in ["initial", "best", "last"]
            },
            history=history,
            train_queries={t: len(qs) for t, qs in pool.items()},
            validation_queries={t: len(v["qids"]) for t, v in validation.tasks.items()},
            elapsed_seconds=time.monotonic() - started,
        ),
    )


def select(cfg, root):
    """Fail closed unless every prespecified trial finished with identical source/data."""
    trials = []
    for trial in range(len(cfg["lambdas"])):
        directory = root / f"trial-{trial}"
        summary = read(directory / "summary.json")
        budget_ok = (
            summary["global_step"] == cfg["max_steps"]
            if cfg.get("max_steps") is not None
            else summary["completed_epochs"] == cfg["epochs"]
        )
        if (
            summary["status"] != "completed"
            or summary["config"] != trial_config(cfg, trial)
            or not budget_ok
            or not math.isfinite(summary["best_validation_score"])
        ):
            raise ValueError("invalid or incomplete trial")
        for choice in ["best", "last"]:
            if file_sha256(directory / f"{choice}.pth") != summary["checkpoint_sha256"][choice]:
                raise ValueError("checkpoint checksum mismatch")
        trials.append(summary)
    for key in ["identity", "global_step", "train_queries", "validation_queries"]:
        if len({digest(t[key]) for t in trials}) != 1:
            raise ValueError(f"trial {key} mismatch")
    if len({digest(t["provenance"]["source_sha256"]) for t in trials}) != 1:
        raise ValueError("trial source mismatch")
    if len({t["provenance"]["validation_overrides_sha256"] for t in trials}) != 1:
        raise ValueError("trial validation mismatch")
    winner = max(range(len(trials)), key=lambda i: trials[i]["best_validation_score"])
    return dict(
        selection=cfg["selection"],
        winner=winner,
        trials=[
            {
                k: t[k]
                for k in [
                    "config",
                    "best_epoch",
                    "completed_epochs",
                    "best_validation_score",
                    "checkpoint_sha256",
                    "provenance",
                    "identity",
                    "global_step",
                ]
            }
            for t in trials
        ],
    )


def evaluate(cfg, root, stage):
    from mteb.evaluation.evaluators.RetrievalEvaluator import DenseRetrievalExactSearch

    record = select(cfg, root)
    output = root / "evaluation"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", record)  # Before reading test labels or rankings.
    index = read(cfg["evaluation_index"])
    if index["sha256"] != digest({k: v for k, v in index.items() if k != "sha256"}):
        raise ValueError("evaluation index corrupted")
    trial = record["trials"][record["winner"]]
    for choice in ["best", "last"]:
        checkpoint_path = root / f"trial-{record['winner']}" / f"{choice}.pth"
        saved = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        expected_epoch = trial["best_epoch"] if choice == "best" else trial["completed_epochs"]
        if (
            saved["config"] != trial["config"]
            or saved["epoch"] != expected_epoch
            or saved["provenance"] != trial["provenance"]
            or saved["identity"] != trial["identity"]
            or (choice == "last" and saved["global_step"] != trial["global_step"])
        ):
            raise ValueError("checkpoint metadata mismatch")
        if (
            saved["identity"]["dataset_sha256"] != index["training_dataset_sha256"]
            or saved["identity"]["manifest_sha256"] != index["manifest_sha256"]
        ):
            raise ValueError("training/evaluation split mismatch")
        model = SpladeAdapter(cfg["embedding_dim"], cfg["output_dim"]).cuda().eval()
        model.load_state_dict(saved["state_dict"], strict=True)
        summary = dict(
            status="running",
            provenance=provenance(cfg),
            training_provenance=saved["provenance"],
            checkpoint_sha256=file_sha256(checkpoint_path),
            checkpoint_choice=choice,
            epoch=saved["epoch"],
            selected_trial=record["winner"],
            index_sha256=index["sha256"],
            manifest_sha256=index["manifest_sha256"],
            metric="graded nDCG@10 x100; eight-task macro",
            similarity="unnormalized dot product",
            pruning="at most k positive coordinates, no renormalization; natural = no pruning",
            protocol_notes={
                "full_test": "Training overlap in five fallback tasks; paper reference only.",
                "heldout": "Protected queries; never used for selection.",
            },
            per_task={},
            per_k={},
        )
        for name, task in index["tasks"].items():
            if set(task["heldout_ids"]) & set(task["training_overlap_ids"]):
                raise ValueError("heldout leakage")
            encoder = DotEncoder(task, model, stage, 1024)
            summary["per_task"][name] = dict(per_k={})
            for label, k in budgets(cfg):
                encoder.k = k
                search = DenseRetrievalExactSearch(
                    encoder,
                    encode_kwargs={},
                    corpus_chunk_size=index["config"]["corpus_chunk_size"],
                )
                rankings = search.search(
                    {d: d for d in task["corpus_ids"]}, {q: q for q in task["query_ids"]}, 100, name
                )
                scores, per_query = score_protocols(task, rankings)
                summary["per_task"][name]["per_k"][label] = scores
                write_json(output / choice / "predictions" / f"{name}-k{label}.json", rankings)
                write_json(output / choice / "per_query" / f"{name}-k{label}.json", per_query)
                print(f"{choice} {name} {label}: {scores}", flush=True)
            summary["per_task"][name]["sparsity"] = encoder.sparsity
            del encoder
        for label, _ in budgets(cfg):
            summary["per_k"][label] = {
                p: float(
                    np.mean(
                        [
                            t["per_k"][label][p]["ndcg_at_10_x100"]
                            for t in summary["per_task"].values()
                        ]
                    )
                )
                for p in ["full_test", "heldout"]
            }
        summary["status"] = "completed"
        write_json(output / choice / "summary.json", summary)
        del model, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trial", type=int)
    group.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(8)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("requires a GPU allocation")
    if args.evaluate:
        evaluate(cfg, args.root, args.stage)
    else:
        train(
            trial_config(cfg, args.trial),
            args.root / f"trial-{args.trial}",
            args.stage,
            args.config,
        )


if __name__ == "__main__":
    main()
