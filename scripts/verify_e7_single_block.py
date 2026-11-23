"""Check the fast E7 search against the blocked reference on 1M rows."""

import argparse
from pathlib import Path

import torch
from sentence_transformers.sparse_encoder.models import SparseAutoEncoder

from csrv2_repro import e7_profiling as e7


def verify_batch(
    blocks: list[torch.Tensor],
    single_block: torch.Tensor,
    batch: torch.Tensor,
    top_n: int,
) -> dict:
    """Verify scores and distinct corpus row IDs, allowing different IDs at ties."""
    expected, reference_ids = e7.search_topk(blocks, batch, top_n)
    actual, ids = e7.search_topk(
        [single_block], batch.to_sparse_csr(), top_n, selector=e7.padded_row_topk
    )
    assert actual.shape == ids.shape == (top_n, len(batch))
    assert ((ids >= 0) & (ids < single_block.shape[1])).all(), "Out-of-range document ID"
    assert (ids.sort(dim=0).values.diff(dim=0) > 0).all(), "Duplicate document row ID"
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    # Read each returned ID's score from the reference multiplication.
    selected_scores = torch.zeros_like(actual)
    offset = 0
    for block in blocks:
        local = ids - offset
        in_block = (local >= 0) & (local < len(block))
        scores = e7.score_block(block, batch)
        selected_scores = torch.where(
            in_block, scores.gather(0, local.clamp(0, len(block) - 1)), selected_scores
        )
        offset += len(block)
    torch.testing.assert_close(selected_scores, expected, atol=1e-6, rtol=1e-5)
    return {
        "queries": len(batch),
        "max_top10_score_error": (actual - expected).abs().max().item(),
        "max_returned_id_score_error": (selected_scores - expected).abs().max().item(),
        "queries_with_same_top10_id_set": (
            ids.sort(dim=0).values == reference_ids.sort(dim=0).values
        ).all(dim=0).sum().item(),
    }


@torch.inference_mode()
def main() -> None:
    """Load the recorded workload and verify three full query batches on CUDA."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = e7.load_config(args.config)
    assert cfg["ks"] == [2] and cfg["top_n"] == 10
    assert cfg["repeat_corpus_to"] == 1_000_000 and cfg["query_batch_size"] == 512
    device = torch.device("cuda")
    rows = e7.load_rows(cfg)
    prompts = e7.upstream_prompts()
    vectors, _ = e7.load_cached(cfg, rows, prompts, Path(cfg["cache_root"]))
    _, indices, _ = next(e7.search_corpora(cfg, rows))
    spec = cfg["csrv2"]
    sae = SparseAutoEncoder.load(
        spec["model"], subfolder="3_SparseAutoEncoder", revision=spec["revision"]
    ).to(device=device, dtype=torch.float32).eval()
    queries, blocks = e7.representation(
        vectors, "csrv2", 2, sae, cfg["corpus_block_size"], device, indices
    )
    single_block = e7.join_csr_rows(blocks).transpose(0, 1).to_sparse_csr()
    assert len(blocks) == 62 and single_block.shape[1] == 1_000_000
    assert len(queries) == 7_344
    offsets = torch.arange(512, device=device)
    checks = []
    for start in (0, 3072, 7168):
        result = verify_batch(blocks, single_block, queries[(start + offsets) % len(queries)], 10)
        checks.append(dict(query_start=start, **result))
        print(f"PASS {checks[-1]}", flush=True)
    output = e7.RESULTS / "E7" / cfg["run_name"] / "full_corpus_correctness.json"
    e7.write_json(output, dict(passed=True, documents=1_000_000, checks=checks,
                               provenance=e7.provenance(cfg)))
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
