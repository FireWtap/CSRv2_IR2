"""Read-only CPU diagnosis of the completed E5 head; no optimizer steps or test tuning."""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from csrv2_repro.common import provenance, write_json
from csrv2_repro.e3_missing_queries import file_sha256
from csrv2_repro.sae_pilot import _model
from csrv2_repro.training_data import collate_training_items
from csrv2_repro.upstream_sae import linear_loss, supervised_contrastive, upstream_modules


def stats(x):
    x = x.detach().float().reshape(-1)
    return dict(
        min=x.min().item(), median=x.median().item(), mean=x.mean().item(), max=x.max().item()
    )


def sample(bundle_path):
    bundle = json.loads(bundle_path.read_text())
    rng = np.random.default_rng(20261115)
    items = []
    pair_rows = []
    for task, location in bundle["tasks"].items():
        index_path = bundle_path.parent / location["index"]
        assert file_sha256(index_path) == location["sha256"]
        idx = json.loads(index_path.read_text())
        part = idx["partitions"]["train"]
        doc_ids = idx["corpus"]["ids"]
        doc_row = {d: i for i, d in enumerate(doc_ids)}
        query_row = dict(zip(part["query_ids"], part["rows"]))
        memberships = collections.defaultdict(set)
        for q, rels in part["qrels"].items():
            for d, grade in rels.items():
                if grade > 0 and d in doc_row:
                    memberships[d].add((task, q))
        selection = []
        used = set()
        for q in rng.permutation(part["query_ids"]):
            candidates = [
                d for d, g in part["qrels"][q].items() if g > 0 and d in doc_row and d not in used
            ]
            if not candidates:
                continue
            d = candidates[int(rng.integers(len(candidates)))]
            used.add(d)
            pair_rows.append((len(items) + len(selection), len(items) + len(selection) + 1))
            selection.extend([("query", str(q)), ("document", d)])
            if len(selection) == 16:
                break
        extra = [d for d in rng.permutation(doc_ids) if d not in used][:16]
        selection.extend(("document", str(d)) for d in extra)
        vectors = {}
        assert file_sha256(Path(part["shard"]["path"])) == part["shard"]["sha256"]
        query_array = np.load(part["shard"]["path"], allow_pickle=False)
        for kind, key in selection:
            if kind == "query":
                vectors[(kind, key)] = query_array[query_row[key]].copy()
        del query_array
        for spec in idx["corpus"]["shards"]:
            assert file_sha256(Path(spec["path"])) == spec["sha256"]
            array = np.load(spec["path"], allow_pickle=False)
            for kind, key in selection:
                if kind == "document" and spec["start"] <= doc_row[key] < spec["stop"]:
                    vectors[(kind, key)] = array[doc_row[key] - spec["start"]].copy()
            del array
        for kind, key in selection:
            groups = {(task, key)} if kind == "query" else memberships[key]
            items.append(
                dict(
                    key=(task, kind, key),
                    embedding=vectors[(kind, key)],
                    positive_query_groups=tuple(sorted(groups)),
                )
            )
    return collate_training_items(items), pair_rows


def geometry(model, batch, pairs):
    x = batch["embeddings"]
    with torch.inference_mode():
        pre = model.encode_pre_act(x)
        result = dict(
            input_norm=stats(x.norm(dim=1)),
            zero_reconstruction_mse=x.square().mean().item(),
            centered_reconstruction_mse=(x - x.mean(0)).square().mean().item(),
            encoder_row_norm=stats(model.encoder.weight.norm(dim=1)),
            pre_bias_norm=model.pre_bias.norm().item(),
            latent_bias=stats(model.latent_bias),
            positive_preactivations=stats((pre > 0).sum(1)),
            stored_active_last30=int((model.stats_last_nonzero <= 30).sum()),
            encoder_rows_norm_above_1e_minus6=int(
                (model.encoder.weight.double().norm(dim=1) > 1e-6).sum()
            ),
            per_k={},
        )
        for k in [2, 4, 16, 64, 2560]:
            z = model.encode(x, k)
            active = z > 0
            frequency = active.sum(0)
            vals, ids = frequency.topk(10)
            norm = F.normalize(z, dim=1)
            positive = norm[[i for i, j in pairs]] * norm[[j for i, j in pairs]]
            reconstruction = model.decode(z)
            support_counts = collections.Counter(
                tuple(row.nonzero().flatten().tolist()) for row in active
            )
            result["per_k"][str(k)] = dict(
                norm=stats(z.norm(dim=1)),
                nonzeros=stats(active.sum(1)),
                union_active_features=int(active.any(0).sum()),
                distinct_supports=len(support_counts),
                most_common_support_count=support_counts.most_common(1)[0][1],
                busiest_features=[dict(feature=int(i), rows=int(v)) for i, v in zip(ids, vals)],
                reconstruction_mse=F.mse_loss(reconstruction, x).item(),
                largest_coordinate_energy_fraction=stats(
                    z.square().max(dim=1).values / z.square().sum(dim=1)
                ),
                positive_pair_cosine=stats(positive.sum(1)),
                mean_offdiagonal_cosine=((norm @ norm.T).sum() - norm.square().sum()).item()
                / (len(x) * (len(x) - 1)),
            )
        return result


def loss_diagnostics(model, batch):
    model.eval()
    losses = linear_loss(model, batch, 2)
    gradients = {}
    for term, value in losses.items():
        grads = torch.autograd.grad(
            value, tuple(model.parameters()), retain_graph=True, allow_unused=True
        )
        gradients[term] = sum(g.square().sum().item() for g in grads if g is not None) ** 0.5
    z = model.encode(batch["embeddings"], 2)
    eligible = torch.tensor([bool(g) for g in batch["positive_query_groups"]])
    scales = {}
    for scale in [0.5, 1.0, 2.0]:
        raw = supervised_contrastive(z * scale, batch["positive_mask"], eligible=eligible)
        cosine = supervised_contrastive(
            F.normalize(z * scale, dim=1) / (0.2**0.5), batch["positive_mask"], eligible=eligible
        )
        scales[str(scale)] = dict(raw_dot=raw.item(), cosine_temperature_point2=cosine.item())
    x = batch["embeddings"]
    _, _, _, recon, aux = model(x)
    residual = x - recon.detach() + model.pre_bias.detach()
    variance = F.mse_loss(residual, residual.mean(0).expand_as(residual)).item()
    upstream = upstream_modules()[1]
    upstream_aux = upstream.normalized_mse(aux, residual, F.mse_loss)
    # Exact released contrastive function on deterministic pair views. Labels here
    # are a controlled synthetic pairing, not the many-to-many production labels.
    pair_labels = torch.arange(len(z) // 2).repeat_interleave(2)
    upstream_cl = upstream.label_based_cl(z, z, pair_labels)
    return dict(
        components={n: v.item() for n, v in losses.items()},
        gradient_norms=gradients,
        raw_vs_cosine_scale_sensitivity=scales,
        residual_variance=variance,
        upstream_aux_value_same_forward=upstream_aux.item(),
        aux_normalization_multiplier=1 / variance,
        upstream_two_view_cl_controlled_pair_labels=upstream_cl.item(),
        eligible_rows=int(eligible.sum()),
        positive_edges=int(batch["positive_mask"].sum()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    batch, pairs = sample(Path(cfg["dataset"]))
    final = _model(cfg, 2, "cpu").eval()
    final.load_state_dict(saved["state_dict"])
    torch.manual_seed(cfg["seed"])
    initial = _model(cfg, 2, "cpu").eval()
    result = dict(
        provenance=provenance(cfg),
        checkpoint=args.checkpoint,
        checkpoint_sha256=file_sha256(Path(args.checkpoint)),
        checkpoint_global_step=saved["progress"]["global_step"],
        script_sha256=file_sha256(Path(__file__)),
        sample=dict(
            policy="8 positive train pairs and 16 corpus documents per task, seed 20261115",
            keys=batch["keys"],
            rows=len(batch["keys"]),
            pairs=len(pairs),
        ),
        initial=geometry(initial, batch, pairs),
        final=geometry(final, batch, pairs),
        initial_loss=loss_diagnostics(initial, batch),
        final_loss=loss_diagnostics(final, batch),
    )
    from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

    st = SparseAutoEncoder(
        input_dim=cfg["embedding_dim"],
        hidden_dim=cfg["hidden_dim"],
        k=2,
        k_aux=cfg["auxk"],
        normalize=False,
    ).eval()
    st.load_state_dict(saved["state_dict"])
    with torch.inference_mode():
        for k in cfg["evaluation_k"]:
            x = batch["embeddings"]
            torch.testing.assert_close(
                final.encode(x, k),
                st({"sentence_embedding": x}, max_active_dims=k)["sentence_embedding"],
                rtol=0,
                atol=0,
            )
    result["all_five_k_inference_exact_on_256_rows"] = True
    write_json(Path(args.output), result)
    print(
        json.dumps(
            {k: result[k] for k in ["initial", "final", "initial_loss", "final_loss"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
