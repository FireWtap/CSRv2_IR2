"""Train one E13 head from scratch using only its family's frozen training view."""

from __future__ import annotations

import math
import os
import time
from collections import defaultdict

import numpy as np
import torch

from .author_sae import AuthorCSR, author_loss
from .e13_data import METHODS, digest, fingerprint, write
from .e13_encode import cached, provenance, runtime
from .linear_mrl import LinearMRL, mrl_loss
from .splade_adapter import SpladeAdapter, regularization_scale, sparse_loss
from .upstream_sae import annealed_k, make_optimizer


class Supervision:
    """IDs refer to task-local deduplicated vectors, offset within one family."""

    def __init__(self):
        self.appearances = []
        self.members = defaultdict(set)
        self.groups = {}
        self.pools = {}
        self.targets = defaultdict(set)

    def add(self, name, family, rows, offset, threshold):
        labeled = family in ("classification", "clustering")
        classes = defaultdict(set)
        anchors = set()

        def group(ids):
            g = len(self.groups)
            self.groups[g] = tuple(sorted(set(ids)))
            for i in self.groups[g]:
                self.members[i].add(g)

        for row in rows:
            a = row[0] + offset
            self.appearances.append(a)
            if labeled:
                label = tuple(row[1]) if isinstance(row[1], list) else row[1]
                classes[label].add(a)
            elif family == "reranking":
                pos = [offset + i for i in row[1]]
                self.appearances.extend(pos)
                self.appearances.extend(offset + i for i in row[2])
                group([a, *pos])
                self.targets[a].update(pos)
                anchors.add(a)
            else:
                b = row[1] + offset
                self.appearances.append(b)
                if row[2] >= (threshold if family == "sts" else 1) and a != b:
                    group([a, b])
                    # Both directions are supervised for symmetric pairs.
                    self.targets[a].add(b)
                    self.targets[b].add(a)
                    anchors.update((a, b))
        for ids in classes.values():
            group(ids)
            if len(ids) > 1:
                anchors.update(ids)
        if len(anchors) < 2:
            raise ValueError(f"{name} has no usable positive batches")
        self.pools[name] = np.array(sorted(anchors), dtype=np.int64)

    def sample(self, q, rng):
        if q in self.targets:
            candidates = sorted(self.targets[q])
            return candidates[int(rng.integers(len(candidates)))]
        valid = [g for g in sorted(self.members[q]) if len(self.groups[g]) > 1]
        group = self.groups[valid[int(rng.integers(len(valid)))]]
        d = group[int(rng.integers(len(group)))]
        while d == q:
            d = group[int(rng.integers(len(group)))]
        return d

    def mask(self, queries, docs, csr=False):
        result = np.zeros((len(queries), len(docs)), dtype=bool)
        positions = defaultdict(list)
        for j, d in enumerate(docs):
            if not csr:
                positions[("id", d)].append(j)
            for g in self.members.get(d, ()):
                positions[g].append(j)
        for i, q in enumerate(queries):
            if not csr and q in self.targets:
                for d in self.targets[q]:
                    if ("id", d) in positions:
                        result[i, positions["id", d]] = True
            else:
                for g in self.members.get(q, ()):
                    if g in positions:
                        result[i, positions[g]] = True
        return result

    def batches(self, csr, cfg, epoch):
        rng = np.random.default_rng([cfg["seed"], epoch])
        if csr:
            items = rng.permutation(self.appearances)
            for start in range(0, len(items), cfg["csr_batch"]):
                yield items[start : start + cfg["csr_batch"]], None
        else:
            batches = []
            for ids in self.pools.values():
                order = rng.permutation(ids)
                size = cfg["pair_batch"]
                chunks = [order[i : i + size] for i in range(0, len(ids), size)]
                if len(chunks) > 1 and len(chunks[-1]) == 1:
                    chunks[-2] = np.concatenate(chunks[-2:])
                    chunks.pop()
                batches.extend(chunks)
            rng.shuffle(batches)
            for qs in batches:
                docs = list(dict.fromkeys(self.sample(q, rng) for q in qs))
                if len(docs) < 2:
                    # Resolve collisions in tiny tails using a second known positive.
                    for q in qs:
                        options = (
                            self.targets[q]
                            if q in self.targets
                            else {d for g in self.members[q] for d in self.groups[g] if d != q}
                        )
                        other = sorted(options - set(docs))
                        if other:
                            docs.append(other[0])
                            break
                if len(docs) < 2:
                    raise ValueError("no second candidate")
                yield qs, np.array(docs, dtype=np.int64)

    def steps(self, csr, cfg):
        if csr:
            return math.ceil(len(self.appearances) / cfg["csr_batch"])
        b = cfg["pair_batch"]
        return sum(math.ceil(len(ids) / b) - int(len(ids) % b == 1) for ids in self.pools.values())


def make_model(cfg, method):
    if method == "csrv2_linear":
        return AuthorCSR(
            n_inputs=cfg["width"],
            n_latents=cfg["latent"],
            topk=cfg["csr_target_k"],
            auxk=cfg["csr_aux_k"],
        )
    if method == "linear_mrl":
        return LinearMRL(cfg["width"])
    if method == "linear_splade":
        return SpladeAdapter(cfg["width"], cfg["latent"])
    raise ValueError(method)


def objective(model, method, cfg, pool, vectors, batch, step, total):
    q, d = batch
    device = vectors.device
    x = vectors[torch.as_tensor(q, device=device)]
    if method == "csrv2_linear":
        k = annealed_k(
            step,
            cfg["csr_initial_k"],
            cfg["csr_target_k"],
            total,
            cfg["latent"],
            cfg["anneal_fraction"],
        )
        view = {
            "embeddings": x,
            "keys": [(int(i),) for i in q],
            "positive_mask": torch.as_tensor(pool.mask(q, q, csr=True), device=device),
        }
        return author_loss(
            model, view, k, aux_coefficient=cfg["csr_beta"], cl_coefficient=cfg["csr_gamma"]
        )
    y = vectors[torch.as_tensor(d, device=device)]
    mask = torch.as_tensor(pool.mask(q, d), device=device)
    a, b = model(x), model(y)
    if method == "linear_mrl":
        loss, parts = mrl_loss(
            a, b, mask, cfg["budgets"], cfg["temperature"], return_components=True
        )
        return {"total": loss, **{f"k{k}": v for k, v in zip(cfg["budgets"], parts, strict=True)}}
    scale = cfg["flops_lambda"] * regularization_scale(step + 1, total // 3)
    loss, (rank, fq, fd) = sparse_loss(a, b, mask, scale, scale)
    return dict(total=loss, rank=rank, flops_query=fq, flops_document=fd)


def train_input(root, manifest, cfg):
    pool = Supervision()
    parts, hashes = [], {}
    offset = 0
    for name in manifest["tasks"]:
        rows, arr, meta = cached(root, manifest, name, "train", cfg)
        if not rows:
            continue
        pool.add(name, manifest["family"], rows, offset, cfg["sts_threshold"])
        parts.append(torch.from_numpy(arr).cuda())
        hashes[name] = meta["vectors_sha256"]
        offset += len(arr)
    return pool, torch.cat(parts), hashes


def training(root, cfg, manifest, method, output):
    if method not in METHODS:
        raise ValueError(method)
    torch.manual_seed(cfg["seed"])
    pool, vectors, hashes = train_input(root, manifest, cfg)
    csr = method == "csrv2_linear"
    model = make_model(cfg, method).cuda()
    optimizer = (
        make_optimizer(model, lr=cfg["csr_learning_rate"], weight_decay=cfg["weight_decay"])
        if csr
        else torch.optim.Adam(
            model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
    )
    steps = pool.steps(csr, cfg)
    total = cfg["epochs"] * steps
    info = dict(
        provenance(cfg, manifest),
        method=method,
        family=manifest["family"],
        train_sha256=hashes,
        steps_per_epoch=steps,
        rows=len(pool.appearances),
        anchors={k: len(v) for k, v in pool.pools.items()},
    )
    history = []
    checkpoint = output / "resume.pth"
    if checkpoint.exists():
        prev = torch.load(checkpoint, map_location="cuda", weights_only=True)
        for key, value in info.items():
            if key not in {"slurm_job_id", "gpu"} and prev["info"][key] != value:
                raise ValueError(f"changed resume identity: {key}")
        model.load_state_dict(prev["model"])
        optimizer.load_state_dict(prev["optimizer"])
        history = prev["history"]
    step = steps * len(history)
    for epoch in range(len(history), cfg["epochs"]):
        start = time.monotonic()
        sums = defaultdict(float)
        for batch in pool.batches(csr, cfg, epoch):
            optimizer.zero_grad(set_to_none=True)
            losses = objective(model, method, cfg, pool, vectors, batch, step, total)
            losses["total"].backward()
            if not all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
            ):
                raise FloatingPointError(f"invalid gradients at {step}")
            optimizer.step()
            for key, loss in losses.items():
                sums[key] += loss.detach()
            step += 1
        values = {k: v.item() / steps for k, v in sums.items()}
        if (
            step != steps * (epoch + 1)
            or not all(math.isfinite(x) for x in values.values())
            or not all(torch.isfinite(p).all() for p in model.parameters())
        ):
            raise FloatingPointError("training did not meet expected finite step budget")
        history.append(
            dict(epoch=epoch + 1, steps=step, losses=values, seconds=time.monotonic() - start)
        )
        print(method, epoch + 1, step, total, values, flush=True)
        if (epoch + 1) % 8 == 0:
            tmp = output / "pending.pth"
            torch.save(
                dict(
                    info=info,
                    history=history,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                ),
                tmp,
            )
            tmp.replace(checkpoint)
            write(output / "progress.json", dict(info, history=history))
    if step != total:
        raise ValueError("incomplete")
    torch.save(dict(info=info, steps=step, model=model.state_dict()), output / "final.pth")
    write(
        output / "training.json",
        dict(info, history=history, steps=step, checkpoint_sha256=digest(output / "final.pth")),
    )


def run_dir(root, manifest, method):
    return root / "runs" / fingerprint(manifest) / os.environ["TRAIN_COMMIT"] / method


def main():
    root, cfg, manifest, method = runtime()
    output = run_dir(root, manifest, method)
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "training.json").exists():
        training(root, cfg, manifest, method, output)
    # Only the frozen final checkpoint crosses into evaluation.
    torch.cuda.empty_cache()
    from .e13_evaluate import evaluate

    evaluate(root, cfg, manifest, method, output)


if __name__ == "__main__":
    main()
