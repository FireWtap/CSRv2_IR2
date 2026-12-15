# E10 · Official GPUSparse backend

Decision D-060. The existing performance runner accepts `methods = ["gpusparse"]`.
It uses the original GPUSparse scoring kernel plus our shared PyTorch exact
top-10; this is not a reimplementation of the kernel or its benchmark harness.

- Dependency: `third_party/GPUSparse`, revision
  `92bb87b36f10e78ab39c81e9db2412dbb7a3b650`, read-only.
- Adapter: `src/csrv2_repro/performance/gpusparse.py`. Verify imported source
  hashes before loading the official modules; no global operator overrides.
- Index: original document-list builder, fed sparse CSR row views, preserving
  row IDs and FP32 weights. Avoid the upstream sparse convenience wrapper,
  which densifies input. Indexing uses documents only and no query-dependent
  ordering, pruning or cached scores. CPU construction can be expensive; each
  isolated case currently rebuilds its index outside query latency.
- Queries: reuse our full-nonzero packing helper, with no fixed width/truncation.
  The helper source hash is recorded alongside upstream source hashes.
- JIT: inspect per-query nnz outside timing and warm one representative of every
  packed query width in the planned batch order, on each document block. Record
  `jit_query_widths`; the official kernel specializes on that width. Do not cache
  scores/query matches or allow an unseen shape to compile in measured batches.
- Kernel: unchanged `_fast_scatter_add_kernel`, fixed official `BLOCK_PL=128`
  at every k for both models. Output is dense query-major `[B,N]`; selection
  uses row-wise `torch.topk`, with our existing merge if blocks are configured.
- Environment: preserve `uv.lock`. Importing native scorers does not require
  the optional Triton module or an initialized GPUSparse checkout. CUDA scoring
  fails clearly rather than substituting another kernel or a CPU fallback.

| Scope | Inside query timer | Outside query timer |
|---|---|---|
| `scoring` | Output allocation/zeroing and upstream accumulation | Query packing, top-10, index build, SAE/normalization, JIT warm-up |
| `search` | Query packing, scoring, top-10 and merge | Index build, SAE/normalization, JIT warm-up |

Reuse synchronized wall time, CUDA events, allocator peaks and the existing
paired marker calibration. Accept all-round markers only within the configured
2% overhead limit; otherwise retain unmarked headline calls and 20 separate
phase profiles. Nested `initialization_ms` and `accumulation_ms` subdivide
`backend_ms`: never add them to it. Phase data describe CUDA stream elapsed
time, not isolated hardware kernel execution. Index payload bytes (all six
official arrays, including padding) and `document_prepare_seconds` are saved
separately. Neither scope times encoding or disk writes.

## First GPU checks

Job **30270931** submitted on 6 December 2026: one A100 40GB, up to 40 minutes,
four endpoint preflights only. It runs the existing benchmark CLI from a tested
runtime snapshot under `~/code/outputs/experiments/gpusparse_check/runtime/`,
so concurrent corpus/encoding edits cannot change the pending experiment.
Shared helpers retain their original repository paths. A 76-file hash guard
runs before each model. Tests passed locally and in the frozen Linux runtime
(65 passed, seven CUDA-dependent skips); the official kernel compiled offline
for sm80 at widths 2/64/137. GPU execution/correctness are not established by
those checks. Submission proof: `results/E10/gpusparse_check_submission_20261206/summary.json`.

Initialize the pinned dependency on any checkout before use:

```bash
git submodule update --init third_party/GPUSparse
```

Two check configs select the existing real MS MARCO 1M corpus, k=2/64 and
512 queries per batch. These commands stop after correctness/memory probes
and calibration; they do not execute the 2,000-round timing loop:

```bash
uv run --frozen python -m csrv2_repro.performance.benchmark \
  --config configs/performance/extensions/csrv2_gpusparse_check.toml --preflight-only
uv run --frozen python -m csrv2_repro.performance.benchmark \
  --config configs/performance/extensions/spladev3_gpusparse_check.toml --preflight-only
```

Run only in a GPU allocation. The existing `jobs/snellius/E7_performance.job`
accepts `benchmark CONFIG --preflight-only`; no new runner or job wrapper.
Before real-data probes, each worker checks changed/signed/zero queries,
137-feature queries (no hidden 64-feature cap), empty lists/indexes, tied
top-10 and multiple blocks with a partial final block. It also checks the
untouched official scoring+topk wrapper. Fixtures run on a non-default stream.
Real-data gates compare independent sampled dots and full-1M top-10 scores
at returned original IDs for four queries. Search probes exercise all 512
queries, the actual selector and allocator peaks. Tied IDs may differ.

Local CPU tests exercise the real official index builder and independently
reconstruct its arrays. Timing/dispatch tests use an explicitly labelled CPU
stand-in; they are not evidence of CUDA correctness or compatibility. The real
upstream-kernel pytest is skipped without CUDA. A future GPU preflight must
pass on the current pinned stack before any full experiment.

## Integration result · 6 December 2026

Job 30270931 completed exit 0 in 13m30s on A100 40GB (gcn47). All four
preflights passed with one 1M-document block and 512-query batches.

| Model | k | Peak allocated VRAM during complete-call probes (GiB) | Maximum sampled score error |
|---|---:|---:|---:|
| CSRv2 | 2 | 2.359 | 0 |
| CSRv2 | 64 | 2.821 | 5.96e-8 |
| SPLADEv3 | 2 | 2.869 | 0 |
| SPLADEv3 | 64 | 3.329 | 3.81e-6 |

Each case passed eight GPU edge fixtures, independent dot checks on 64
documents against all 512 queries, and top-10 checks over the full corpus
for four queries, allowing tied IDs. All sixteen planned SPLADE k64 packing
widths (43–64, with gaps) compiled and warmed outside the probes. All runs
kept FP32/highest arithmetic. No OOM occurred.

Each case saved three complete-call probes and ten paired marker checks;
no 2,000-round timing sweep or relevance evaluation ran. These results validate
integration and memory, not a measured speed advantage. Raw JSON and verification
receipts are under `results/E7/msmarco_1m_{csrv2,spladev3}_gpusparse_check_preflight/`;
all raw local/home/shared hashes match.

## Full timing experiment

Job **30278076** submitted on 6 December 2026 after the passed integration check:
one A100 40GB, 18 CPU cores, maximum four hours. The four groups below run
sequentially in one allocation, with each completed/partial JSON preserved and
copied to shared scratch. Use the same frozen GPU-tested source runtime and
now-frozen project metadata, while retaining the existing installed environment;
source/config and dependency-version guards run before every group. No scientific
config, kernel or timing implementation changed. Submission receipt:
`results/E10/gpusparse_sweep_submission_20261206/summary.json`.

Four independent configs use the same frozen inputs, k=2/4/8/16/32/64, one
1M-document block, FP32/highest, 512-query batches, 100 warm-ups and 2,000
measurements. The kernel/default tile size is identical across all 24 cases.

| Model | Scoring-only config | Complete-search config |
|---|---|---|
| CSRv2 | `configs/performance/extensions/csrv2_gpusparse_scoring.toml` | `configs/performance/extensions/csrv2_gpusparse_search.toml` |
| SPLADEv3 | `configs/performance/extensions/spladev3_gpusparse_scoring.toml` | `configs/performance/extensions/spladev3_gpusparse_search.toml` |

Equivalent runner command for one group:

```bash
uv run --frozen python -m csrv2_repro.performance.benchmark \
  --config configs/performance/extensions/csrv2_gpusparse_scoring.toml
```

Keep CSRv2's existing cosine normalization and SPLADE's raw dot product.
No Qwen/MRL/native baseline rerun, encoding, training or relevance-metric
reevaluation is requested. Reuse canonical quality only after confirming
manifest/checkpoint/representation/k identity and backend correctness; label
it as representation quality, not a new GPUSparse quality measurement.

Results are JSON only: `results/E7/<run_name>/{summary,preflight_*,case_*}.json`.
Preflight-only runs append `_preflight` to the run name. On Snellius the existing
wrapper copies them to `/scratch-shared/scur0933/csrv2/predictions/E7/<run_name>/`
and logs to `outputs/slurm/`. Existing embeddings remain in their shared
`E7/artifacts/msmarco_1m_fp32` and `E10/artifacts/msmarco_1m_spladev3_fp32`
directories. No new embedding files or notebook figures are generated.
