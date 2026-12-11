# LoRA merge diagnostic

Standalone script `scripts/diagnose_lora_merge.py`, importing the unchanged
production loader and batch timer. No training, production checkpoint changes,
embedding replacement, or new 1M encoding.

- Base Qwen; unmerged CSRv2+SAE; merged CSRv2+SAE.
- Load one model at a time; rotate condition order across three rounds.
- Seed 42: sample 256 original full batches of eight documents without
  replacement, preserving original batch membership/padding. Save IDs/positions.
- FP32/highest, 512-token limit, original prompts, k=2, 50 warmups per block.
- Before timing the first block of each condition, compare all 256 outputs to
  saved pre-head vectors. Recheck one batch after subsequent reloads.
- Validate SAE projection values and selected scores against the saved-vector
  reference. Record all sparse support changes; near-tied cutoffs are allowed
  only within the stated numerical tolerance. Base outputs should match the base
  cache; adapted outputs should match the adapted cache, not the base cache.
- Safe merge via the installed PEFT layer API; remove adapter wrappers and
  verify counts. The Transformers loader does not require a PeftModel wrapper.
- Record load/merge durations separately. Wall/stream timers retain their
  production definitions. Raw samples include allocator peaks and token counts.
- Paired bootstrap CI: 5,000 resamples of 256 distinct batch IDs after averaging
  their three repeats. Show per-round means; this is one GPU allocation, not an
  estimate of across-node variability.

Run from existing `~/code`, create `outputs/slurm` before submission:

```bash
sbatch jobs/snellius/E7_lora_merge.job
```

One A100 40 GB, one-hour cap. Results: `results/E7/lora_merge_diagnostic/summary.json`
and `table.md`, copied on exit to
`/scratch-shared/scur0933/csrv2/predictions/E7/lora_merge_diagnostic/`.
Temporary adapter links/config live under the submitting user's scratch `e7/`
directory. Existing result directories are never overwritten. Failures retain
completed blocks and an explicit error in the JSON; no partial CI is published.

The comparison tests our adapter execution cost. It cannot establish how the
authors executed LoRA, or substitute an extrapolation for measured 1M timing.
