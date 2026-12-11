# E10 · Exact GPU inverted index (D-042)

Implementation lives in `performance/gpu_inverted/`. It does not import the
author extension or replace `torch.sparse.mm`. `SOURCE.json` records the standard
scatter-add algorithm reference; this compact implementation is original, not
a copy of the GPUSparse environment or benchmark harness. Triton is already
pinned transitively on Linux by PyTorch (3.3.0 here); no dependencies are changed.

- `index.py`: CSR-to-CSC document conversion, verified sparse save/load, query
  packing, zeroed FP32 score allocation, explicit kernel adapter.
- `kernel.py`: one Triton GPU program per query/active feature; traverse every
  posting and atomically add its weighted contribution. Same algorithm for
  variable nnz and all k; no pruning or truncation to 64 query features.
- `pilot.py`: bounded diagnostic using existing readers/timers/reference checks.

Build only from documents, outside query timing. Save feature offsets, original
document row IDs and weights; do not densify the corpus. Queries pack to padded
IDs/weights with -1 slots, preserving every active coordinate. `score()` allocates
and zeroes dense [B,N] scores, then accumulates postings. Both steps are timed.
FP32 atomic accumulation is not bitwise deterministic; check numerical tolerance
and allow different tied top-10 IDs. No speed or memory advantage is assumed.

The existing benchmark accepts `methods = ["gpu_inverted"]`. Scoring scope
packs query operands before timing, like the existing native backends. Search
scope includes packing, allocation/zeroing, accumulation, top-10 and merging.
CUDA markers retain `backend_ms` plus nested `initialization_ms` and
`accumulation_ms`; never stack these nested phases on top of `backend_ms`.
The residual calculation excludes the nested phases to avoid double counting.
Calibration reports instrumentation overhead. No new full config is submitted.

## Authorized pilot only

```bash
mkdir -p outputs/slurm
sbatch jobs/snellius/E10_gpu_inverted_pilot.job
```

One A100, 20-minute limit. Reuse the existing FP32 MS MARCO CSRv2 artifacts;
no encoder forward or training. Pick 65,536 distinct document rows uniformly
with seed 42, preserving original order. All six k=2,4,8,16,32,64 use one
document block and 512-query batches. Run 5 warm-ups and 20 measured batches
for each of scoring and complete search; these are diagnostic settings, not
the paper's 100/2000 protocol. Instrument all pilot batches and record a separate
paired marked/unmarked calibration. Timings are provisional when overhead >2%.

Before real data, verify changed/zero/signed queries, empty indexes, long/empty
postings, partial tiles and ties. At each real k, check all 512 queries against
64 independently reconstructed document vectors, full-corpus top-10 for four
queries against native SpMM, and exact index persistence. This subset is not
a qrel evaluation and no MRR/nDCG is claimed. The production full-scoring sweep
requires a separate decision after inspecting this pilot.

Results: `results/E10/msmarco_gpu_inverted_pilot/{summary,k2,k4,k8,k16,k32,k64}.json`.
Completed/partial results are copied on exit to shared `predictions/E10/`.
Indexes and corpus row map: `/scratch-shared/scur0933/csrv2/predictions/E10/artifacts/msmarco_gpu_inverted_pilot/`.
Logs: `outputs/slurm/E10_gpu_inverted_pilot-<job>.out`.

## Pilot result · 30 November 2026

Job 29894719 completed exit 0 in 2m02s on gcn59 (A100). All 25 GPU fixtures,
six real-data widths, score/top-10 checks and index persistence passed. Local,
home and shared JSON hashes match. The 240 marked timing observations are
diagnostic: paired marker overhead was 2.22–8.68%, above the 2% tolerance.
Any production timing must leave `always_mark` false so the existing runner
falls back to unmarked headline calls plus separately marked profiles. Do not
subtract an estimated overhead from recorded times. No full sweep submitted.

The missing native SpMM/MRL baselines can run alone, without rebuilding or
retiming the inverted index:

```bash
sbatch --job-name=E10_gpu_inverted_baselines --time=00:10:00 \
  jobs/snellius/E10_gpu_inverted_pilot.job --baselines-only
```

This verifies the exact saved subset/index identity, reconstructs native CSR
documents from saved weights, and derives MRL from cached base Qwen vectors.
Only the twelve missing scoring cases run. Keep the same query order, warmups
and rounds; omit phase markers but retain one CUDA pair for operator time.
Results go to `results/E10/msmarco_gpu_inverted_pilot_baselines/`. Comparison
with the first marked/allocation-separated inverted pilot remains exploratory.

## Fair partitioning diagnostic (D-044)

`balanced.py` is experimental and does not replace the default. Its new kernel
uses eight programs for each query/feature, visiting disjoint 128-entry tiles
p,p+8,...; both constants stay fixed for all k. Existing document offsets define
the tiles implicitly. Scheduling arithmetic is inside the GPU kernel, so no
query-dependent preparation is excluded. Score allocation and zeroing remain
inside both calls. No approximation or value/format change is introduced.

```bash
sbatch --job-name=E10_partitioned_compare --time=00:10:00 \
  jobs/snellius/E10_gpu_inverted_pilot.job --partitioned-comparison
```

This reuses the saved subset and indexes, checks the new kernel on 25 edge
fixtures, all first-batch scores against the old kernel, independent native
score checks and top-10. Then alternate current/partitioned order for 20 paired
scoring batches at every k, with five warmups each, one preinitialized CUDA
event pair and no phase markers. All inputs/query order match the pilot.
Results: `results/E10/msmarco_gpu_inverted_pilot_partitioned/`, copied to shared
scratch on exit. Only this diagnostic is authorized, not a production sweep.

## Document-owned accumulation diagnostic (D-046)

The paired partitioning test completed (29904477): k64 scoring fell from 4.143
to 3.790 ms/batch, but k2 increased from 0.126 to 0.133. Splitting long lists
therefore did not remove the main cost. Another hypothesis is that scattered
atomic updates and repeated output accesses matter more than list imbalance.
This is a hypothesis, not a measured attribution of kernel time to atomics.

`gather.py` and `gather_kernel.py` implement document-owned accumulation:
pack only document IDs/weights offline, read live query coefficients, accumulate
in registers, write every dense score once. No output zeroing or atomics. The
same 4-document/128-query tile is used at every k. This trades posting sparsity
for contiguous query reads and exclusive output ownership, so it may lose.
The immutable author `highk.cuh` fallback inspires the strategy, not an excluded
query-dependent preparation step. See [SpMM design principles](https://arxiv.org/abs/1803.08601)
for the motivation for contiguous accesses and row ownership; its reported
speedups do not predict this experiment.

```bash
sbatch --job-name=E10_document_gather --time=00:10:00 \
  jobs/snellius/E10_gpu_inverted_pilot.job --gather-comparison
```

Reuse the exact saved 65536-document subset, all six k, 512-query batches,
5 warmups and 20 paired rounds per scope. Rotate/reverse the order of three
methods: eight-partition postings, document gather, and native SpMM. Record
two scopes separately: prepared-operand scoring for comparability, and scoring
including query formatting (posting packing or dense transpose/contiguity).
Only the latter charges every query-dependent format operation; neither scope
contains top-10. One preinitialized CUDA event pair, no inner phase markers.
Keep raw wall/GPU times and incremental peak allocation. Dense gather/native
output is document-major; postings output is query-major. No output layout
copy is hidden, and no search-latency claim follows from scoring times alone.

29 GPU fixtures cover k up to 137, empty/signed rows, changed/zero/signed queries,
ties and partial tiles. Full first-batch scores, independent dense dots on
64 document rows, and full-subset top-10 for four queries gate real timings.
Results go to `results/E10/msmarco_gpu_inverted_pilot_gather/` and shared scratch.
The default backend and all previous results remain unchanged.

## Full 1M document-gather scoring sweep (D-048)

Diagnostic 29958288 passed all 29 fixtures and six widths. At k64 the candidate
scored in 1.615 ms/batch versus 3.790 for partitioned postings and 2.075 for
native SpMM on 65536 documents. These pilot times are not 1M measurements.

`gpu_gather` now uses the shared benchmark runner, without changing its kernel.
Only document packing occurs offline; contiguous query operands are prepared
before scoring timing, matching native SpMM and the main report. Score allocation
and every kernel load, accumulation and store are inside the backend interval.
The worker records packed-document storage, source hashes and Triton version.
Every case runs GPU fixtures, independent dot checks and full-corpus top-10 for
four queries outside the timer. Existing preflight checks peak GPU allocation
and the complete-call runtime budget before the sweep.

```bash
mkdir -p outputs/slurm
sbatch --job-name=E7_msmarco_gather --time=00:30:00 \
  jobs/snellius/E7_performance.job benchmark configs/E7_msmarco_1m_gather_scoring.toml
```

One A100 40GB, original real 1M MS MARCO documents and frozen query order,
FP32/highest, one block, 512-query batches, k=2,4,8,16,32,64, 100 warmups and
2000 scoring observations per width. Markers on every batch and separate
paired overhead calibration follow the saved main sweep; flag overhead above
2% rather than correcting the measured samples. No top-10 in latency, no
encoding, no other-backend rerun or relevance-metric reevaluation. Reuse original
canonical quality only after confirming the representation/input identities.
Keep this run separate until the complete measured sweep has been inspected.

Results: `results/E7/msmarco_1m_gather_scoring/` and shared
`/scratch-shared/scur0933/csrv2/predictions/E7/msmarco_1m_gather_scoring/`.
Logs: `outputs/slurm/E7_msmarco_gather-<job>.out`.

## Shared-memory candidate only (D-051)

`blocked.py` builds document-only posting ranges for each 1024-document tile.
`blocked.cu` assigns one query/tile to a CUDA block, sums only matching feature
contributions into a shared 4KiB buffer and writes every dense score once.
Query matching and local zeroing/atomic sums are timed; no global atomic sums,
query-dependent offline plan, pruning, corpus densification or quantization.
These internal GPU tiles do not introduce host corpus blocks or alter scores.

```bash
mkdir -p outputs/slurm
sbatch jobs/snellius/E10_blocked_scoring.job
```

Short diagnostic: fixed real 1M corpus, **k2 and k62 as requested**, FP32/highest,
512 queries, 100 warmups and 20 measurements, scoring/allocation only. Reuse
saved baselines; k64 is not a matched k62 baseline. Both cases must pass full-size
preflight, independent dots, four-query rankings and nine multi-tile signed/zero/
changed/tied GPU fixtures on a non-default stream. Existing event markers,
calibration, raw timings and peak allocation are retained. No encoding/quality
run or report promotion. One A10040GB, 15-minute cap.

After timing, `blocked_profile.py` attempts one separate k62 Nsight capture.
Setup/warmup/reference checks are outside the capture. Retain raw DRAM/L2/warp
counters in `nsight.csv`, log and profiler exit code. Counter permission failures
must be reported; profiler latency/replay is never mixed into benchmark samples.
Results: `results/E7/msmarco_1m_blocked_pilot/` and shared `predictions/E7/`.
