# E7 · Latency sweep and ablations

## Run matrix

| Method | Widths | Exact search path |
|---|---|---|
| Full Qwen3-Embedding-4B | 2560 | Dense scoring, query-major top-10 |
| Qwen MRL | 2, 4, 8, 16, 32, 64 | Dense scoring, query-major top-10 |
| Released CSRv2 retrieval | 2, 4, 8, 16, 32, 64 | CSR × CSR scoring, padded row-wise top-10 |

- **Document block sizes** — 16,384 (reference), 65,536, 262,144, and 1M rows.
- **52 planned cases** — 13 per block size, one Slurm job per size. Allow up to 5 A100 GPU-hours provisionally and re-estimate from full-shape preflight times.

## Protocol

- Reuse the existing 1M repeated-row corpus, FP32 caches, and query order. Use one A100 40 GB and 512 queries per batch.
- Per case, run 100 warm-ups and 2,000 uninstrumented batches. Time scoring, exact top-10, and the block merge. Prepare vectors before timing.
- Profile 20 separate batches with CUDA events around each scoring call and the full search. Save raw scoring and selection-plus-other times in ms/batch. Also record mean and p95 batch latency and peak PyTorch allocation.
- Preflight correctness and memory. Save each completed case and record failures with their stage.

## Run and verify

`configs/E7_retrieval8_1m_main_b{16384,65536,262144,1000000}.toml` use query-major dense scoring and fixed 16,384-row SAE preparation chunks. The expected search block counts are 62, 16, 4, and 1. The runner records hashes of the manifest and repeated row order, code provenance and the FP32 matmul settings.

Run the preflight for all four layouts in one A100 allocation after syncing the code. From the repo root:

```bash
mkdir -p outputs/slurm
sbatch --job-name=E7_main_preflight --time=00:30:00 jobs/snellius/E7_profiling.job \
  search --preflight-only configs/E7_retrieval8_1m_main_b{16384,65536,262144,1000000}.toml
```

- Per case, check exact top-10 on four sampled real queries against full-corpus reference scores. Require distinct row IDs and allow ties. Probe six real 512-query batches for search time and peak PyTorch allocation. At width 2 and 1 or 62 blocks, pair markers-on/off timings for MRL and CSRv2 using the same batches. The earlier one-block width-64 case failed during cuSPARSE scoring.
- Review the preflight JSONs before submitting one full job per layout. Estimate each job from setup plus 2,120 search rounds per feasible case, allowing extra time for input preparation, profiling and variability. To run a full job, use the same Slurm command with one config, an updated time limit and `search`.
- Outputs go to `results/E7/<run_name>/retrieval_cache_repeated[_preflight].json`. The runner checkpoints headline timing before the phase breakdown. It records failures with their stage and continues after allocator and cuSPARSE resource failures. `complete` means the runner reached the end. Use `failures` and `planned_cases` to identify missing results.

## Ablations

Use one short paired A100 job at 16,384 documents per block and widths 2, 16, and 64. Reuse the main sweep's 1M corpus and the same 512-query batches for every variant. Rotate variant order across repeats. The main sweep already measures block-size sensitivity.

| Test | Compare | Time in ms/batch |
|---|---|---|
| Scoring only | CSR corpus × dense queries vs. CSR × CSR, with identical embedding values | Matrix multiply only, including score output creation. Record output layout and stored-score density. |
| Selection only | Two-sort, `to_dense().topk()`, and padded row-wise top-10 on identical precomputed CSR score blocks | Select the top 10 from each block, including conversion or padding and zero-score handling. Compute scores and merge blocks outside this timer. |

Verify both scorers against dense reference scores and all selectors against exact top-10, allowing tied IDs. Compare complete search paths separately when reporting the combined effect of scoring and selection.

### Scoring and one-block memory diagnostics

The standalone scoring job compares CSR × CSR with int64 and preconverted int32 indices, plus CSR corpus × dense queries. All six widths use the existing 16,384-row blocks. The job rotates scorer order over 30 paired batches after three warm-ups. It times native score creation and excludes top-10.

The one-block job compares direct cuSPARSE default and ALG2 at width 64 in separate processes on one A100. Each uses int32 CSR, three predetermined 512-query batches, and the existing padded selector. It records native workspace requests, PyTorch allocator peak, stage of any resource failure, and verifies top-10 on sampled queries against scores across the full corpus. This is a feasibility probe with cold and subsequent batch times.

```bash
mkdir -p outputs/slurm
sbatch --job-name=E7_sparse_scoring --time=00:20:00 jobs/snellius/E7_sparse_diagnostics.job scoring
sbatch --job-name=E7_sparse_memory --time=00:15:00 jobs/snellius/E7_sparse_diagnostics.job memory
```

Results are saved to `results/E7/retrieval8_1m_sparse_diagnostics_{scoring,default,alg2}/diagnostic.json`.

### Sparse multiplication orientation

Pair `Q @ D.T` and `D @ Q.T` at widths 2, 16 and 64 using the main 1M-row workload, 16,384-row blocks and one A100. Use default cuSPARSE and int32 CSR in both paths. Alternate order over 30 paired batches after two warm-ups. Record scoring and maximum per-block workspace, then time full search with padded top-10 and the merge. Full search includes converting the document-major result to query-major CSR. Compare full-corpus top-10 for sampled queries against blocked sparse × dense reference scores.

Run `sbatch --job-name=E7_sparse_orientation --time=00:15:00 jobs/snellius/E7_sparse_diagnostics.job orientation`. Results are in `results/E7/retrieval8_1m_sparse_diagnostics_orientation/diagnostic.json`.

### One-block posting-list scorer

Test FP32 accumulation directly into a dense score matrix, using only the active query features and the matching document postings. The score buffer is about 2.05 GB for 512 queries and 1M documents. Time buffer initialization and scoring together. Pair against one-block native CSR scoring at widths 2 and 16. At width 64, probe the previously failing query batch and compare sampled scores and top-10 against the blocked reference. Use 30 timed batches at each width. The approach follows [GPUSparse's exact posting traversal](https://arxiv.org/abs/2606.26441).

Run `sbatch --job-name=E7_sparse_postings --time=00:15:00 jobs/snellius/E7_sparse_diagnostics.job postings`. Results are in `results/E7/retrieval8_1m_sparse_diagnostics_postings/diagnostic.json`.

### Feature-overlap and COO-versus-CSR controls

Keep the same document vectors, one search block, FP32 and 512-query batches. Compare real queries with two fixed permutations of query feature IDs at widths 2, 16 and 64. Query weights, norms and active counts stay fixed. Count intermediate feature products, record scoring time and peak allocation, and check sampled scores against sparse × dense. Native COO and CSR both dispatch to the default cuSPARSE SpGEMM algorithm under the pinned PyTorch release.

Run `sbatch --job-name=E7_sparse_overlap --time=00:15:00 jobs/snellius/E7_sparse_diagnostics.job overlap`. Results are in `results/E7/retrieval8_1m_sparse_diagnostics_overlap/diagnostic.json`.

### Posting-list speed diagnostic

Time the existing posting-list kernel, the same kernel with each list split across eight GPU work groups, and the split kernel with the 64 most frequent corpus features computed by strict FP32 dense multiplication. The dense head initializes the output and the kernel adds all remaining features. Use the same rule at widths 2, 16, and 64. Include dense output initialization in the timer and measure zero-fill separately to estimate its cost. Record the fraction of matching products handled by the dense head, along with separately marked initialization and accumulation times.

Use one A100 40 GB, one 1M-row block, and every batch start in the existing 512-query schedule with rotation across variants. Check all document scores and top-10 for four sampled queries at four starts, including the two real batches that previously exhausted cuSPARSE resources at width 64. Keep selection outside the timing. This is a scorer optimization diagnostic for the fixed workload.

Run `sbatch --job-name=E7_posting_speed --time=00:10:00 jobs/snellius/E7_sparse_diagnostics.job posting_speed`. Results are in `results/E7/retrieval8_1m_sparse_diagnostics_posting_speed/diagnostic.json`.

### Sparse-query duplicate control

Sample 200,000 distinct document texts from the eight cached retrieval tasks. Split the sample into four disjoint 50,000-row shards with balanced task counts. Compare the distinct corpus with each shard repeated four times and shuffled. Apply the SAE once to the distinct sample and copy the resulting CSR rows. The four repeated corpora together contain exactly four copies of every baseline vector.

Use `k=64`, strict FP32, one A100 40 GB, and one native int32 CSR product per case. Keep the 512-query batches fixed and rotate case order. Verify scores before timing. Use three warm-ups and 15 measured batches per case. Save scoring time, matching products, stored score counts, and peak PyTorch allocation. The average product and stored score counts across the four repeats must equal the distinct baseline for each query batch.

Run `sbatch --job-name=E7_sparse_duplicates --time=00:08:00 jobs/snellius/E7_sparse_diagnostics.job duplicates`. Results are in `results/E7/retrieval8_200k_sparse_duplicate_control/diagnostic.json`.

### Native operand layouts

PyTorch 2.7 dispatches CSR times CSR to cuSPARSE SpGEMM and CSR times dense to SpMM. Its SpMM wrapper selects CSR_ALG2 and changes the transpose flag according to the dense operand and output strides. Our earlier dense-output diagnostic passed a transposed query view. NVIDIA recommends row-major operands for CSR_ALG2. See [PyTorch 2.7 dispatch](https://github.com/pytorch/pytorch/blob/v2.7.0/aten/src/ATen/native/sparse/cuda/SparseBlasImpl.cpp#L535) and [CUDA 12.6 SpMM](https://docs.nvidia.com/cuda/archive/12.6.2/cusparse/index.html#cusparsespmmp).

Pair five native expressions on one 1M-row block at widths 2, 16, and 64. Compare query CSR times transposed corpus CSR, document CSR times the transposed query view, the same expression with contiguous dense query columns, document COO times those same contiguous queries, and dense queries times the corpus CSC view using `torch.mm`. All methods use identical vectors and fixed 512-query batches. Prepare conversions outside timing. Use three warm-ups and 15 rotated measured batches, include output allocation, verify sampled scores, and record shape, strides, time, and peak memory. Resource failures remain explicit.

Run `sbatch --job-name=E7_native_operands --time=00:10:00 jobs/snellius/E7_sparse_diagnostics.job operands`. Results are in `results/E7/retrieval8_1m_sparse_diagnostics_operands/diagnostic.json`.

### Warmed scoring trace (D-029)

Run `sbatch jobs/snellius/E7_spmm_trace.job` from `~/code` after creating
`outputs/slurm/`. This requests one A100 40 GB for at most 10 minutes.
The separate diagnostic fixes k=64, 1M rows, 512 queries and one document
block. It uses `addmm` with contiguous query columns and a reusable output.
Manifest and repeated-row hashes must match the saved buffer diagnostic.

After three warm-ups, measure 15 paired batches with and without CUDA events
in alternating order. Save synchronized wall time, CUDA interval and peak
PyTorch allocation. Then profile three separate batches (starts 0, 3072,
7168) with CPU/CUDA activities and memory tracking. Prepare all operands
before entering the profiler. Shape/stack capture is disabled. Validate
sampled scores and a zero-query overwrite before timing. No top-k is run.

The summary goes to `results/E7/retrieval8_1m_spmm_trace/diagnostic.json`;
the compressed Chrome trace goes to
`$SCRATCH_ROOT/e7/traces/retrieval8_1m_spmm_trace/scoring.json.gz`.
The job copies both to shared `predictions/E7/retrieval8_1m_spmm_trace/`.
Use the unprofiled samples for latency; profiler times describe instrumented
calls. GPU kernel sums can overlap, CPU operator totals can nest, and CPU
and GPU durations must not be added together.

### Author scoring reproduction (D-033, 23 November)

The new email and attachment establish a custom replacement for PyTorch sparse
mm, with query-dependent structural preparation excluded from Table 16 timing.
Qwen is used at widths 2–64; the 4096 setting uses Mistral. This supersedes the
earlier assumption that stock PyTorch mm reproduces the authors' computation.

`e7_author_scoring.py` preserves the original sweep. It runs 12 scoring-only
cases on the unchanged cached workload: MRL/CSRv2, six widths, one 1M-row block,
512-query batches, strict FP32, 100 warm-ups, 2000 measured calls. No encoding,
training, top-10 or document-block sweep occurs. The archive's original four
kernel files are under `src/csrv2_repro/author_sparse_mm/`; `SOURCE.json` records
their byte hashes and archive SHA256. Only CSR workers import this package.

All cases run in separate processes within one allocation, releasing global
author buffers on exit. Preflight covers small packed/fallback/zero fixtures,
partial document tiles, changed queries, and full-shape real batches. Sampled
scores use original document IDs and an independent dense reference. COO
validation extracts selected rows in bounded chunks. Full-shape timing is
warmed before estimating the budget. Do not change weights to satisfy the
packing range. Save actual packed/fallback counts on every measured case.

MRL uses a CUDA interval around dense multiplication. CSRv2 reports the supplied
`score_gpu_ms`, `prepare_gpu_ms`, `operator_gpu_ms`, plus synchronized wall time
for the complete call. All input construction and diagnostic reads are outside
that wall timer. The operator rebuilds its preparation per call, unchanged.
Delete each output before the next invocation. No slow sample is discarded.

Run from the existing checkout after creating `outputs/slurm/`:

```bash
sbatch jobs/snellius/E7_author_scoring.job
```

This requests one A100 40GB for up to four hours, sources env.sh, loads the
verified CUDA/12.6.0 toolkit, builds for sm80 with two CPU workers, and caches
the extension under `$SCRATCH_ROOT/torch_extensions/e7_author/`. A preflight
budget guard uses complete-call cost rather than score-only time. Matplotlib
3.10.7 is isolated through `uv run --frozen --with`, with compatible Pillow/dateutil
and project NumPy 2.2.6 pinned in that environment; project pins are unchanged.

Results go to `results/E7/retrieval8_1m_author_scoring/`, with per-case raw samples,
preflight checks, summary.json, comparison.md and PNG/PDF plots. The job copies
partial or complete results to shared `predictions/E7/retrieval8_1m_author_scoring/`
on exit. Logs are `outputs/slurm/E7_author_scoring-<job>.out`. Old results are
never overwritten: choose a new run_name for a repeat. A failed preflight or
budget rejection leaves a partial summary with explicit status/error fields.

## Presentation

- **Latency** — four panels, one per block size, with MRL and CSRv2 curves over width and full Qwen as a horizontal reference. Use a shared latency scale and mark failed cases.
- **Breakdown** — one heatmap each for MRL and CSRv2, with width on the x-axis and block size on the y-axis. Compute scoring and selection-plus-other percentages **in the notebook** from the raw phase times. Show full Qwen in a side table with raw phase times for all methods available in the notebook.
- **Ablations** — two panels showing absolute ms/batch by width, one for scoring and one for selection.
- **Paper comparison** — use the 16,384-row reference for Table 16. Document the repeated corpus, chosen block size and search paths, and Qwen's 2560-dimensional baseline alongside the paper's 4096 column.

[E7 run history and timing audit](e7.md)
