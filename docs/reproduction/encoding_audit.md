# Encoding audit · 2026-11-25

Status (updated 2026-11-27): **encoding GPU preflight passed; full 1M job 29704207 submitted**.
The two confirmed problems below are fixed. Encoding preflight now compares
marked/plain/direct outputs, validates SAE results, and checks a genuine
token-limit batch plus partial query/document batches. A100 job 29702789 passed
in 1m47s: both models matched direct outputs on tested inputs; batch-8 token-limit
probes peaked at 17.25 GiB (dense) and 17.41 GiB (CSRv2). Calibration overhead was
0.160%/0.193%, accepted for both. Completed JSON is in
`results/E7/performance_encoding/encoding_preflight.json`, with a hash-matching
shared copy. This does not establish full-run elapsed time or real-model resume
equivalence. D-037 authorizes the full run, with a real-checkpoint save/resume
guard enforced in the same allocation before full encoding. Closed-invocation
wall timing including loading and writes is now implemented in sessions.jsonl
and completed metadata. Guard output is saved separately in resume_check.json.

## What the current encoder does

`performance/encoding.py` loads pinned snapshots through SentenceTransformers
5.0.0. The released metadata confirms these module chains:

- Dense: Qwen → pooling → L2 normalization → `[B, 2560]`.
- CSRv2: Qwen with LoRA → pooling → L2 normalization → SAE → `[B, 10240]`,
  at most `encoding_k=2` positive features per row after ReLU.

`run()` uses `torch.inference_mode()` and evaluation mode. The SAE decoder and
auxiliary training branches are skipped. Both saved matrices have width 2560:
CSRv2 saves the adapted **pre-SAE** vectors, allowing later k sweeps without
running Qwen again. Its timed SAE output is discarded. Sparse L2 normalization
and CSR/COO packing are not part of this encoding timer; search preparation
normalizes the search vectors separately.

Current config: FP32, left padding, maximum 512 tokens, batch size 8, two warm-up
batches per model/role/task, query instruction only. It encodes both queries and
documents separately for both models; it does not reuse base-Qwen vectors for
the LoRA-adapted model.

## Timer boundaries

| Field | Start → end | Includes / excludes |
|---|---|---|
| `wall_ms` | After initial CUDA sync → after final CUDA sync | One ST.encode call: prompt handling, within-batch sorting, tokenization, H2D, Transformer/LoRA, pooling, dense normalization, output reordering/stacking; plus SAE for CSRv2 |
| `tokenization_wall_ms` | Immediately around backbone.tokenize | CPU tokenizer only; token-count bookkeeping occurs afterwards and remains inside wall_ms |
| `model_forward_stream_ms` | First module pre-hook → last module post-hook | CUDA stream interval for Transformer/LoRA, pooling and Normalize; excludes H2D and final ST output stacking |
| `sae_stream_ms` | Immediately before → immediately after SAE call | Projection, feature top-k, ReLU and SAE inference bookkeeping; excludes sparse normalization/packing |
| `resident_bytes`, `peak_allocated_bytes` | PyTorch allocator counters, reset before batch | Live tensor baseline/peak, including model; not total driver-visible GPU memory |
| `measurements[model][role].seconds` | Sum of committed batch wall_ms | Compute-throughput total, **not elapsed time until artifact completion** |

Outside wall_ms: checkpoint loading, warm-ups, calibration, initial CUDA sync,
event/hook setup, output validity checks, GPU→CPU copy, NumPy write, memmap flush,
checksum, journal fsync, final whole-file hashes and metadata publication.
There is no whole-run or per-model artifact-completion wall timer, and no
separate transfer or disk-I/O timer. Do not add CPU and CUDA intervals to infer
an exhaustive breakdown: they measure different clocks and can overlap. CUDA
stream elapsed time also includes launch gaps; it is not a sum of kernel times.

## When markers run

Calibration alternates ten marked/unmarked pairs once **per model**, using its
first query batch. If median measured overhead is at most 2%, every subsequent
production batch for that model is marked. Otherwise headline batches retain
wall time and allocator peaks, with only two separate marked probes per
model/role/task. Preflight probes are always marked. A saved calibration choice
is reused on resume. Actual A100 overhead remains unmeasured for this refactor.

## Verified locally

`tests/test_performance_encoding.py`: **10 passed, 1 CUDA test skipped** after fixes.

- New test builds an actual small local Transformer, nonzero LoRA adapter and
  SAE. No downloaded weights, training or GPU are needed.
- Loader preserves an active adapter; adapted outputs differ from base outputs.
- Marked encoder outputs match canonical ST.encode; normalized FP32 dense
  outputs and prompt/no-prompt paths are checked.
- Reapplying the loaded SAE to saved pre-head vectors matches direct
  SparseEncoder inference at k=2,4,8,16, including truncated inputs.
- Complete encoding of both model/role combinations preserves row order and
  matches canonical outputs with identical input batches, including a partial
  final batch. A failing decoder stub proves production run never decodes.
- Existing tests exercise interrupted resume, committed-chunk checksums,
  changed-input rejection, corrupted artifacts and bounded preflight behavior.

These are CPU/software-contract checks, not proof of real Qwen numerical
equivalence or CUDA event placement on A100.

## Confirmed problems and fixes

1. **Stale checkpoint links** (`pinned_adapter`, lines 38–49): requesting snapshot
   B after snapshot A with the same output root leaves A's existing symlinks.
   Reproduced with two distinct fake weight files. Resume checks protect an
   existing full run against changed settings, but preflight leaves this
   directory without a corresponding encoding state. A subsequent changed
   checkpoint could therefore silently use stale files. Fixed by using a
   source/base-specific directory and rejecting unexpected links inside it;
   regression covers switching revisions and a deliberately corrupted link.
2. **SAE output is not validated** (`encode_batch`, lines 131–162): only dense
   output shape/finiteness is checked. A real SAE with injected NaN weights
   returned nonfinite sparse latents while the encoder reported success. Fixed:
   head dimensions, finiteness, nonnegativity and active-count bounds are checked
   outside every batch's timed interval; regression rejects injected NaNs.

Reproducers: gitignored `outputs/encoding-audit/adapter_reuse.json` and
`sae_validation.json`. Test log: `outputs/encoding-audit/encoding-tests.log`.

## Remaining acceptance work before 1M

- Inspect the new closed-invocation wall-time record separately from the
  compute-only sum. It includes memmap flush/fsync; no separate I/O phase timer
  is implemented. Do not estimate job duration solely from compute throughput.
- Run the strengthened real-model GPU preflight: compare marked and unmarked
  Qwen/CSRv2 outputs against direct inference on identical query/document batches,
  including a genuine 512-token resource probe and partial batches. Dataset
  batches still select shortest/longest **character** lengths; the synthetic
  token-limit probe adds the guaranteed maximum-length resource check.
- Verify event placement with one CUDA trace, peak memory and marker overhead
  on representative query and document batches. Keep calibration samples.
- The submitted job checks a real-checkpoint interrupted/resumed artifact
  against an uninterrupted small run before allowing the full encoding pass.
- The runner batches in manifest order and invokes ST.encode per batch, so it
  only length-sorts within each batch. Global length bucketing might reduce
  padding; measure actual token/padding statistics before spending the budget.
  This is an efficiency question, not evidence of incorrect embeddings.

For operational use, allow only one writer per artifact directory. The current
runner has no exclusive writer lock. If a run spans allocations, retain their
logs: raw journal rows currently lack per-session job attribution and the final
provenance identifies the completing allocation.
