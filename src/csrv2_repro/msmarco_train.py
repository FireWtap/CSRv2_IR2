"""Fit one frozen-Qwen adapter on the MS MARCO judged training pool.

Use the training validation split for early stopping. The background pool
excludes judged positives. Passage identities can overlap between collections.
CSRv2-linear uses a 32-epoch annealing horizon and starts patience after it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from csrv2_repro.author_sae import AuthorCSR, author_loss
from csrv2_repro.linear_mrl import LinearMRL, mrl_loss
from csrv2_repro.splade_adapter import SpladeAdapter, regularization_scale, sparse_loss
from csrv2_repro.upstream_sae import annealed_k, make_optimizer

EVAL_KS = [2, 4, 16, 64, 2560]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pos_lookup(pos_offsets: np.ndarray, pos_indices: np.ndarray) -> list[tuple[int, ...]]:
    return [
        tuple(int(x) for x in pos_indices[pos_offsets[i] : pos_offsets[i + 1]])
        for i in range(len(pos_offsets) - 1)
    ]


@torch.inference_mode()
def evaluate_val(
    model_kind: str,
    model: torch.nn.Module,
    val_q_emb: torch.Tensor,
    val_d_emb: torch.Tensor,
    val_pos_local: list[set[int]],
    ks: list[int],
    q_chunk: int = 256,
    d_chunk: int = 8192,
) -> dict:
    """Exact GPU top-10 nDCG@10 and MRR@10 over the held-out MS MARCO train-val pool."""
    model.eval()
    device = val_q_emb.device
    nq = len(val_q_emb)
    nd = len(val_d_emb)
    discounts = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))

    per_k = {}
    if model_kind == "linear_mrl":
        # Project once, slice per d
        q_full = torch.cat([model(val_q_emb[i : i + 2048]) for i in range(0, nq, 2048)], dim=0)
        d_full = torch.cat([model(val_d_emb[i : i + 4096]) for i in range(0, nd, 4096)], dim=0)
        for k in ks:
            qn = F.normalize(q_full[:, :k], dim=-1)
            dn = F.normalize(d_full[:, :k], dim=-1)
            top_idx = torch.empty((nq, 10), dtype=torch.long, device="cpu")
            for qs in range(0, nq, q_chunk):
                qe = min(qs + q_chunk, nq)
                scores = qn[qs:qe] @ dn.T
                top_idx[qs:qe] = torch.topk(scores, 10, dim=1).indices.cpu()
            per_k[str(k)] = _metrics_from_top10(top_idx.numpy(), val_pos_local, discounts)
        del q_full, d_full
    else:
        # Even simpler and memory-safe: for each k, encode val queries (5000 x 10240 = 200MB),
        # then stream val docs in chunks of d_chunk maintaining running top-10 per query.
        for k in ks:
            q_codes = []
            for qs in range(0, nq, 1024):
                x = val_q_emb[qs : qs + 1024]
                if model_kind == "csrv2_linear":
                    z = F.normalize(model.encode(x, k), dim=-1)
                else:
                    z = model(x, max_active_dims=k)
                q_codes.append(z)
            q_mat = torch.cat(q_codes, dim=0)  # [nq, 10240]

            best_scores = torch.full((nq, 10), -1e9, dtype=torch.float32, device=device)
            best_ids = torch.full((nq, 10), -1, dtype=torch.long, device=device)

            for ds in range(0, nd, d_chunk):
                de = min(ds + d_chunk, nd)
                x = val_d_emb[ds:de]
                if model_kind == "csrv2_linear":
                    d_mat = F.normalize(model.encode(x, k), dim=-1)
                else:
                    d_mat = model(x, max_active_dims=k)
                # Compute chunk top-10 in query sub-chunks to keep peak VRAM small
                for qs in range(0, nq, q_chunk):
                    qe = min(qs + q_chunk, nq)
                    sc = q_mat[qs:qe] @ d_mat.T
                    c_sc, c_id = torch.topk(sc, min(10, de - ds), dim=1)
                    c_id = c_id + ds
                    comb_sc = torch.cat([best_scores[qs:qe], c_sc], dim=1)
                    comb_id = torch.cat([best_ids[qs:qe], c_id], dim=1)
                    new_sc, pick = torch.topk(comb_sc, 10, dim=1)
                    best_scores[qs:qe] = new_sc
                    best_ids[qs:qe] = torch.gather(comb_id, 1, pick)
            per_k[str(k)] = _metrics_from_top10(best_ids.cpu().numpy(), val_pos_local, discounts)
            del q_mat, best_scores, best_ids

    mean_ndcg = float(np.mean([per_k[str(k)]["ndcg@10"] for k in ks]))
    mean_mrr = float(np.mean([per_k[str(k)]["mrr@10"] for k in ks]))
    return {"mean_ndcg@10": mean_ndcg, "mean_mrr@10": mean_mrr, "per_k": per_k}


def _metrics_from_top10(
    top10: np.ndarray, pos_sets: list[set[int]], discounts: np.ndarray
) -> dict[str, float]:
    ndcg_sum = 0.0
    mrr_sum = 0.0
    n = len(pos_sets)
    for i in range(n):
        rels = pos_sets[i]
        row = top10[i]
        dcg = 0.0
        rr = 0.0
        for rank, did in enumerate(row):
            if int(did) in rels:
                dcg += discounts[rank]
                if rr == 0.0:
                    rr = 1.0 / (rank + 1)
        ideal_k = min(10, len(rels))
        idcg = float(discounts[:ideal_k].sum()) if ideal_k > 0 else 1.0
        ndcg_sum += dcg / idcg
        mrr_sum += rr
    return {"ndcg@10": 100.0 * ndcg_sum / n, "mrr@10": 100.0 * mrr_sum / n}


def export_portable_head(model_kind: str, model: torch.nn.Module, out_dir: Path, meta: dict) -> str:
    sd = model.state_dict()
    if model_kind == "csrv2_linear":
        tensors = {
            "weight": sd["encoder.weight"].detach().cpu().float().contiguous(),
            "pre_bias": sd["pre_bias"].detach().cpu().float().contiguous(),
            "latent_bias": sd["latent_bias"].detach().cpu().float().contiguous(),
        }
    elif model_kind == "linear_splade":
        tensors = {
            "weight": sd["projection.weight"].detach().cpu().float().contiguous(),
            "bias": sd["projection.bias"].detach().cpu().float().contiguous(),
        }
    elif model_kind == "linear_mrl":
        tensors = {
            "weight": sd["projection.weight"].detach().cpu().float().contiguous(),
        }
    else:
        raise ValueError(model_kind)
    head_path = out_dir / "head.safetensors"
    tmp = out_dir / "head.safetensors.tmp"
    save_file(tensors, str(tmp))
    tmp.replace(head_path)
    sha = sha256_file(head_path)
    meta_out = {
        "name": model_kind,
        "inference_sha256": sha,
        "input_dim": 2560,
        "output_dim": 2560 if model_kind == "linear_mrl" else 10240,
        "similarity": "dot_product" if model_kind == "linear_splade" else "cosine",
        **meta,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta_out, indent=2))
    return sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", required=True, choices=["csrv2_linear", "linear_splade", "linear_mrl"]
    )
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--max-epochs", type=int, default=2000)
    ap.add_argument("--anneal-epochs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1227)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")

    base = Path(args.base_dir)
    split_dir = base / "split"
    emb_dir = base / "embeddings"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    split_meta = json.loads((split_dir / "split_meta.json").read_text())
    pos_offsets = np.load(split_dir / "pos_offsets.npy")
    pos_indices = np.load(split_dir / "pos_indices.npy")
    train_q = np.load(split_dir / "train_q.npy")
    val_q = np.load(split_dir / "val_q.npy")
    val_pos_docs = np.load(split_dir / "val_pos_docs.npy")
    val_bg_rows = np.load(split_dir / "val_bg_rows.npy")
    train_bg_rows = np.load(split_dir / "train_bg_rows.npy")
    pos_lookup = build_pos_lookup(pos_offsets, pos_indices)

    print(
        f"Loading embeddings for {args.model} (bs={args.batch_size}, patience={args.patience})...",
        flush=True,
    )
    q_emb_np = np.load(emb_dir / "train_judged_query.npy")
    d_emb_np = np.load(emb_dir / "train_judged_doc.npy")
    bg_mm = np.load(split_meta["bg_source"], mmap_mode="r")

    # Build GPU validation tensors (5k queries x ~55.3k docs -> ~0.6 GB VRAM)
    val_q_emb = torch.from_numpy(np.ascontiguousarray(q_emb_np[val_q])).to(device)
    val_d_pos = np.ascontiguousarray(d_emb_np[val_pos_docs])
    val_d_bg = np.ascontiguousarray(bg_mm[val_bg_rows])
    val_d_emb = torch.from_numpy(np.concatenate([val_d_pos, val_d_bg], axis=0)).to(device)
    del val_d_pos, val_d_bg

    val_doc_to_local = {int(di): idx for idx, di in enumerate(val_pos_docs)}
    val_pos_local = [
        {val_doc_to_local[di] for di in pos_lookup[int(qi)] if di in val_doc_to_local}
        for qi in val_q
    ]
    print(f"Val tensors on GPU: Q={tuple(val_q_emb.shape)}, D={tuple(val_d_emb.shape)}", flush=True)

    # Load train background into RAM for all 3 models (~9.4 GB) so all 3 see identical background negatives
    train_bg_np = np.ascontiguousarray(bg_mm[train_bg_rows], dtype=np.float32)
    print(f"Loaded train background pool in RAM: {train_bg_np.shape}", flush=True)

    # Instantiate exact model & optimizer
    if args.model == "csrv2_linear":
        model = AuthorCSR(n_inputs=2560, n_latents=10240, topk=2, auxk=1024, dead_threshold=30).to(
            device
        )
        optimizer = make_optimizer(model, lr=2e-5, weight_decay=0.0)
        # Exact Snellius E5_control_wd0 row_shuffle over all rows: train queries + positive docs + clean bg docs
        n_q_tr = len(train_q)
        n_d_tr = len(d_emb_np)
        n_bg_tr = len(train_bg_np)
        n_total_rows = n_q_tr + n_d_tr + n_bg_tr
        steps_per_epoch = n_total_rows // args.batch_size
        anneal_steps = args.anneal_epochs * steps_per_epoch
        # Build reverse map doc_idx -> list of train query indices for fast positive_mask lookup
        doc_to_qgroups: dict[int, list[int]] = {}
        for qi in train_q:
            q_int = int(qi)
            for di in pos_lookup[q_int]:
                doc_to_qgroups.setdefault(di, []).append(q_int)
        hp = dict(
            lr=2e-5,
            weight_decay=0.0,
            beta=0.1,
            gamma=1.0,
            auxk=1024,
            dead_threshold=30,
            initial_k=64,
            target_k=2,
            anneal_epochs=args.anneal_epochs,
            batch_size=args.batch_size,
            sampler="row_shuffle",
            total_rows=n_total_rows,
            steps_per_epoch=steps_per_epoch,
        )
    elif args.model == "linear_splade":
        model = SpladeAdapter(input_dim=2560, output_dim=10240).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)
        hp = dict(
            lr=5e-4,
            weight_decay=0.0,
            lambda_q=0.01,
            lambda_d=0.01,
            regularization_warmup_steps=4736,
            batch_size=args.batch_size,
            bg_negatives_per_batch=128,
        )
    else:
        model = LinearMRL(dimension=2560).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)
        hp = dict(
            lr=5e-4,
            weight_decay=0.0,
            temperature=0.2,
            dimensions=EVAL_KS,
            batch_size=args.batch_size,
            bg_negatives_per_batch=128,
        )

    best_score = -1.0
    best_epoch = 0
    best_val = None
    no_improve = 0
    global_step = 0
    t_start = time.perf_counter()
    hist_path = out_dir / "history.jsonl"

    for epoch in range(1, args.max_epochs + 1):
        t_ep = time.perf_counter()
        rng = np.random.default_rng([args.seed, epoch])
        q_order = rng.permutation(train_q)
        model.train()
        loss_sum = 0.0
        steps = 0

        if args.model == "csrv2_linear":
            row_order = rng.permutation(n_total_rows)
            bs = args.batch_size
            n_batches = n_total_rows // bs
            for b in range(n_batches):
                r_idx = row_order[b * bs : (b + 1) * bs]
                x_np = np.empty((bs, 2560), dtype=np.float32)
                keys = []
                # Track positive query groups present in this batch for exact positive_mask
                group_members: dict[int, list[int]] = {}
                for pos_i, r in enumerate(r_idx):
                    r_int = int(r)
                    if r_int < n_q_tr:
                        qi = int(train_q[r_int])
                        x_np[pos_i] = q_emb_np[qi]
                        keys.append(("q", qi))
                        group_members.setdefault(qi, []).append(pos_i)
                    elif r_int < n_q_tr + n_d_tr:
                        di = r_int - n_q_tr
                        x_np[pos_i] = d_emb_np[di]
                        keys.append(("d", di))
                        for qi in doc_to_qgroups.get(di, ()):
                            group_members.setdefault(qi, []).append(pos_i)
                    else:
                        bi = r_int - n_q_tr - n_d_tr
                        x_np[pos_i] = train_bg_np[bi]
                        keys.append(("bg", bi))

                pos_mask = np.zeros((bs, bs), dtype=bool)
                for members in group_members.values():
                    if len(members) > 1:
                        for i_m in members:
                            for j_m in members:
                                if i_m != j_m:
                                    pos_mask[i_m, j_m] = True

                batch_dict = {
                    "embeddings": torch.from_numpy(x_np).to(device, non_blocking=True),
                    "positive_mask": torch.from_numpy(pos_mask).to(device, non_blocking=True),
                    "keys": keys,
                }
                if global_step < anneal_steps:
                    cur_k = annealed_k(global_step, 64, 2, anneal_steps, 10240)
                else:
                    cur_k = 2
                optimizer.zero_grad(set_to_none=True)
                losses = author_loss(
                    model, batch_dict, cur_k, aux_coefficient=0.1, cl_coefficient=1.0
                )
                losses["total"].backward()
                optimizer.step()
                loss_sum += float(losses["total"].item())
                steps += 1
                global_step += 1
        else:
            bs = args.batch_size
            bg_per_batch = 128
            bg_order = rng.permutation(len(train_bg_np))
            bg_cursor = 0
            n_batches = len(q_order) // bs
            for b in range(n_batches):
                q_batch = q_order[b * bs : (b + 1) * bs]
                sampled_d = []
                for qi in q_batch:
                    ps = pos_lookup[int(qi)]
                    sampled_d.append(ps[0] if len(ps) == 1 else ps[int(rng.integers(len(ps)))])
                d_unique = list(dict.fromkeys(sampled_d))
                if len(d_unique) < 2:
                    continue
                if bg_cursor + bg_per_batch > len(bg_order):
                    bg_order = rng.permutation(len(train_bg_np))
                    bg_cursor = 0
                bg_idx = bg_order[bg_cursor : bg_cursor + bg_per_batch]
                bg_cursor += bg_per_batch

                d_to_col = {di: col for col, di in enumerate(d_unique)}
                n_cand = len(d_unique) + bg_per_batch
                pos_mask = np.zeros((len(q_batch), n_cand), dtype=bool)
                for row_i, qi in enumerate(q_batch):
                    for di in pos_lookup[int(qi)]:
                        col = d_to_col.get(di)
                        if col is not None:
                            pos_mask[row_i, col] = True

                d_np = np.concatenate([d_emb_np[d_unique], train_bg_np[bg_idx]], axis=0)
                q_t = torch.from_numpy(np.ascontiguousarray(q_emb_np[q_batch])).to(device)
                d_t = torch.from_numpy(np.ascontiguousarray(d_np)).to(device)
                pm_t = torch.from_numpy(pos_mask).to(device)

                optimizer.zero_grad(set_to_none=True)
                if args.model == "linear_splade":
                    scale = regularization_scale(global_step, 4736)
                    loss, _ = sparse_loss(model(q_t), model(d_t), pm_t, 0.01 * scale, 0.01 * scale)
                else:
                    loss = mrl_loss(model(q_t), model(d_t), pm_t, EVAL_KS, 0.2)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.item())
                steps += 1
                global_step += 1

        train_sec = time.perf_counter() - t_ep
        t_val = time.perf_counter()
        val_res = evaluate_val(args.model, model, val_q_emb, val_d_emb, val_pos_local, EVAL_KS)
        val_sec = time.perf_counter() - t_val
        score = val_res["mean_ndcg@10"]

        # For csrv2_linear, only start patience countdown once k-annealing has reached k=2
        annealing_active = args.model == "csrv2_linear" and global_step < anneal_steps
        improved = False
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val = val_res
            no_improve = 0
            improved = True
            torch.save(
                {
                    "model": args.model,
                    "epoch": epoch,
                    "global_step": global_step,
                    "val": val_res,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "hyperparameters": hp,
                },
                out_dir / "best.pth",
            )
            export_portable_head(
                args.model,
                model,
                out_dir,
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_val_mean_ndcg10": best_score,
                    "best_val": val_res,
                    "hyperparameters": hp,
                    "split_meta": split_meta,
                },
            )
        else:
            if not annealing_active:
                no_improve += 1

        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": loss_sum / max(steps, 1),
            "val_mean_ndcg@10": score,
            "val_mean_mrr@10": val_res["mean_mrr@10"],
            "val_per_k": val_res["per_k"],
            "best_score": best_score,
            "best_epoch": best_epoch,
            "no_improve": no_improve,
            "annealing_active": annealing_active,
            "train_s": round(train_sec, 2),
            "val_s": round(val_sec, 2),
        }
        with hist_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

        k_str = " ".join(f"k{k}={val_res['per_k'][str(k)]['ndcg@10']:.2f}" for k in EVAL_KS)
        print(
            f"[{args.model}] ep={epoch:4d} step={global_step:7d} loss={rec['train_loss']:.4f} "
            f"val_ndcg={score:.3f} (best={best_score:.3f}@{best_epoch}, pat={no_improve}/{args.patience}) "
            f"| {k_str} | {train_sec:.1f}s+{val_sec:.1f}s" + (" *BEST*" if improved else ""),
            flush=True,
        )

        if no_improve >= args.patience:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(no improvement for {args.patience} epochs; best={best_score:.4f} at epoch {best_epoch}).",
                flush=True,
            )
            break

    torch.save(
        {
            "model": args.model,
            "epoch": epoch,
            "global_step": global_step,
            "state_dict": model.state_dict(),
            "hyperparameters": hp,
        },
        out_dir / "last.pth",
    )
    summary = {
        "model": args.model,
        "status": "complete",
        "stopped_epoch": epoch,
        "best_epoch": best_epoch,
        "best_val_mean_ndcg@10": best_score,
        "best_val": best_val,
        "patience": args.patience,
        "global_step": global_step,
        "total_wall_seconds": time.perf_counter() - t_start,
        "hyperparameters": hp,
        "split_meta": split_meta,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"DONE {args.model}: best_val_mean_ndcg@10={best_score:.4f} @ epoch {best_epoch}",
        flush=True,
    )


if __name__ == "__main__":
    main()
