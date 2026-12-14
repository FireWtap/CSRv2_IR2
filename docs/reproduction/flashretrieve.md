# E10 · FlashRetrieve complete search

FlashRetrieve is a separate **full-search** backend, not a scoring-only replacement.
The original package and kernels remain unchanged. Revision
`09c57dbaf3277adbf543a9d6883993f1b75d551e` is pinned in the adapter's
`requirements.txt`; `SOURCE.json` checks the installed upstream source bytes.
Dependencies live in an isolated environment under
`outputs/experiments/flashretrieve/.venv`, with read access to the existing
project environment. The project's `pyproject.toml`, `uv.lock`, native runner,
custom kernels and existing results are untouched.

The tested deployment installs a pure-Python wheel built from that exact Git
revision, containing the unchanged CUDA source. Its SHA256 and build receipt
are under `outputs/experiments/flashretrieve/`; CUDA compilation happens on
the A100. This avoids an upstream packaging/build-tool conflict on the login
node. Python dependencies remain pinned by `requirements.txt`; the complete
installed environment is recorded in each result. The isolated environment
uses a `.pth` reference to the base environment, with global system packages
disabled, so FlashRetrieve adds no packages to the teammates' shared runtime.

## Historical first check (D-065)

One A100 40GB, at most one hour. Only CSRv2 k=2/64, the real frozen MS MARCO
1M corpus and all 6,980 available queries. Each timed call wraps through the
same query order, 512 queries at a time. There are 100 warm-ups, 20 pilot
measurements, ten paired marker checks, and 20 separate event profiles if
marker overhead exceeds 2%. This is integration evidence, not the full sweep.
No MRL/Qwen, encoding, training, relevance evaluation or notebook rerun.

```bash
UV_PROJECT_ENVIRONMENT=outputs/experiments/flashretrieve/.venv \
  uv run --frozen --no-sync python -m csrv2_repro.performance.flash_retrieve \
  --config configs/performance/extensions/flashretrieve_check.toml

mkdir -p outputs/slurm
sbatch jobs/snellius/E10_flashretrieve.job
```

The whole collection goes into one GPU-resident index, `max_batch=512`:
**no external document shards or result merge**. FlashRetrieve's native
document reordering, 65,536-document index tiles and 64-document block-max
bounds remain enabled. Thus “one corpus block” does not mean disabling its
internal algorithm. Host-posting spill is explicitly disabled; memory failure
must be reported rather than silently switching to host retrieval.

## Preparation and correctness

Use the existing checked embedding loader, released SAE, top-k features and
L2 normalization. Preparation happens before retrieval timing. Build only
from documents using the official bulk writer. Reuse an index only after
checking the ordered sparse-input fingerprint and every index-file hash.
Original corpus row IDs are preserved through upstream document reordering.

The library stores **document weights in FP16**, query weights/accumulators
in FP32. Do not renormalize after rounding or silently call this FP32 exact
search. Exactness is checked against exhaustive FP32 dots on the rounded
document weights. A separate probe reports top10-set overlap and score changes
versus the original FP32 representation; it is tie-sensitive and is not nDCG.
Future Pareto points require relevance evaluation for the rounded representation.
Do not silently reuse the original FP32 quality scores.

GPU fixtures cover a full reordered tile plus a partial tail, zero query,
empty document, absent feature, fewer than ten positive matches, tied cutoff,
137 active query features and changed queries against the same index. The
adapter fills missing results with distinct zero-score IDs **inside** the
timer. Inputs must be nonnegative and finite. More than 256 query features
or document weights overflowing FP16 fail, with no truncation/fallback.
Four spread-out real queries receive exhaustive full-1M top10/returned-ID
checks at each k before timing. A full 512-query batch additionally checks
every returned score against an independent sparse dot product.

## Historical pilot timing and outputs (D-065)

The headline is synchronized **wall ms per 512-query batch**. It includes
query vocabulary mapping/packing, transfers, native pruning/scoring/selection,
CPU result collection and zero fillers. Original CSR queries are prepared
outside the timer, like other backends' prepared query vectors. Offline index
construction/load, normalization, compilation/graph warm-up, checks and disk
writes are excluded. Results also store ms/query, query/s, median/p95 and raw
query starts. Native baselines return GPU tensors; this adapter returns CPU
arrays, so the wall comparison includes additional transfer/host costs and
must say so.

CUDA events record on **FlashRetrieve's own stream**, not PyTorch's default
stream. The interval can include host launch/collection gaps and is not a
kernel-only measurement. Calibrate marker overhead before deciding whether
to mark headline calls. There is no artificial scoring/selection breakdown:
pruning uses the live top10 threshold, so the phases are coupled.

Driver free-memory snapshots describe the resident engine allocation;
PyTorch allocator peaks would omit this library's direct CUDA allocations.
Do not label those snapshots as an exact peak measurement.

- Embeddings: existing shared `predictions/E7/artifacts/msmarco_1m_fp32`.
- Document-only indexes: `/scratch-shared/scur0933/csrv2/predictions/E10/flashretrieve_indexes/msmarco_1m_csrv2/k{k}`.
- JSON: `results/E10/msmarco_1m_csrv2_flashretrieve_check/{summary,case_k2,case_k64}.json`.
- Shared JSON copy: `/scratch-shared/scur0933/csrv2/predictions/E10/msmarco_1m_csrv2_flashretrieve_check/`.
- Logs: `outputs/slurm/E10_flashretrieve_check-<job>.out`.

Temporary uv/JIT caches use scur0911's scratch. The teammate's top-level scratch
and uv cache are read-only to scur0911; shared indexes/results use the writable
`predictions/E10` directory instead.

After the GPU check passes, a separately authorized config can use all six
k values and 2,000 rounds with this same runner. Compare only with the saved
one-1M-block **complete-search** results; this is not a Table16 scoring comparison.

## Submission · 7 December 2026

Job **30335105**, one A100 40GB, maximum one hour. All 13 CPU checks passed
locally and on Linux; the CUDA test is deliberately skipped on CPU hosts.
Pinned upstream bytes, numeric package versions, manifest row counts and
existing embedding metadata identity passed before submission. Run from the
frozen, hash-guarded `~/code/outputs/experiments/flashretrieve/runtime` snapshot.
Submission receipt: `results/E10/flashretrieve_submission_20261207/summary.json`
with its shared copy under `predictions/E10`. GPU correctness and performance
remain pending until the job completes. This does not start the full k sweep.

## Serialization correction · 8 December 2026

30335105 failed after 7m02s when saving the marker calibration: NumPy's boolean
was not JSON serializable. The GPU fixtures and real k2 full-corpus ranking
and 512-query returned-score checks passed; no headline timing was saved and
k64 was not reached. Original result files and log remain preserved.
Calibration now returns native Python float/bool values. Both acceptance
branches are tested through the actual atomic JSON writer (15 CPU tests pass).
The retry uses a separate frozen `retry_runtime`, the identical scientific
config with run_name `msmarco_1m_csrv2_flashretrieve_check_retry`, and the same
checked document-only index path. No full k sweep is included.

Corrected pilot submitted as **30355029**; submission receipt and shared copy:
`results/E10/flashretrieve_retry_submission_20261208/summary.json`.

## GPU result · 8 December 2026

30355029 completed exit0 in10m06s. Both k2/k64 completed on one1M-document
index,512-query batches,100warmups and20measurements. GPU fixtures, exhaustive
four-query full-corpus rankings and all512-query returned-ID dot checks passed.
All40 raw observations/query starts/aggregates and local/home/shared source
result hashes were independently verified (`verification.json`).

| k | Full-search mean wall ms/512-query batch | p95 | Marker wall overhead |
|--:|--:|--:|--:|
| 2 | 4.1458 | 4.2864 | 1.214% |
| 64 | 13.8230 | 14.9450 | 0.292% |

No OOM; both marker calibrations accepted. These are endpoint pilot numbers,
not a2,000-round sweep. Exactness checks use the library'sFP16 document weights.
Against originalFP32, the four-query probe's mean top10 set overlap was87.5%
atk2 and100% atk64; set overlap is tie-sensitive and is not relevance quality.
The largest returned-score changes were0.000301/0.000147. Future Pareto quality
must be evaluated for the stored representation. No new GPU job submitted.

## Current full sweep (D-067): GPU-result boundary

The full sweep supersedes the pilot timing boundary. Config:
`configs/performance/extensions/flashretrieve_sweep.toml`, k2/4/8/16/32/64,100warmups/2000rounds,
512queries, one real1M-document GPU index per k, unchanged nativebm andFP16
stored documents. Use the same frozen inputs/checkpoint/SAE/L2 and query order.
Do not compare the old pilot `mean_ms_batch` to this run without its protocol tag.

Each batch executes the native search **once**, returning both timing scopes:

| Stage | What executes | Recorded field |
|---|---|---|
| Before device-search timer | Query-only feature mapping and native pinned-buffer packing | `query_prepare_wall_ms` |
| Device-search timer | Unchanged native graph: transfers, bounds/pruning/scoring/top10; GPU completion of short rankings with zero ties; stream completion wait | `device_search_wall_ms` |
| After device-search timer | Two bulk GPU-to-CPU copies of finished ranks and CPU list construction | `collection_wall_ms` |
| Whole call | All three stages above | `wall_ms` |

`mean_ms_batch`/median/p95/msquery/query-s summarize **device_search_wall_ms**;
`headline_metric` and `timing_protocol=staged_gpu_results_v2` make that explicit.
`end_to_end_mean_ms_batch` preserves total wall latency, with raw per-round phase
values and phase means. Formatting never looks at document matches/scores/bounds.
The headline ends with GPU-resident `[B,10]` scores and original corpus row IDs,
as in the native full-search baselines. Native graph transfers still count.

Use a verified zero-copy CUDA-array-interface alias of the official device
output (require pointer identity). The official kernels are unchanged. Standard
PyTorch operations on the **same upstream stream** fill missing positive matches
with distinct zero-score IDs. Mask undefined native slots before use; no CPU
count synchronization or hidden zero-fill follows the device-search boundary.

CUDA events bracket launch through GPU result completion, before wait/CPU
collection, and report `cuda_search_ms`. They measure stream elapsed including
kernel-launch gaps, not isolated kernel occupancy. Calibrate marker overhead
on the device-search wall metric (native Python JSON-safe calibration values);
mark all2000rounds only within2%, otherwise use20separate phase/event profiles.
There is no independent scoring-vs-selection number for this fused retrieval.

Before each timed case, gate on public/staged score parity, exhaustive four-query
full1M rankings and512-query selected-ID dots. Initial GPU fixtures exercise
all six widths plus137terms, zeros, cutoff ties, reordered/partial tiles and
changed queries on one unchanged index. CPU tests cover actual worker output/
JSON/ranking-file serialization, execution counts, marker order/both calibration
branches and zero-completion against exhaustive scores. They are labelled CPU
stand-ins and cannot establish CUDA correctness; the job's real GPU gates do.

Keep first-seen rankings for all6980queries from outputs already collected in
the2000rounds (`rankings_k{k}.jsonl`, original manifest row IDs). No extra GPU
search or relevance evaluation is added. These permit later FP16 accuracy
measurement instead of reusing the originalFP32 quality blindly.

One A10040GB allocation capped2h. Frozen runtime:
`~/code/outputs/experiments/flashretrieve/sweep_runtime`. The run records real
checkout dirty state plus the frozen source manifest hash. Results:
`results/E10/msmarco_1m_csrv2_flashretrieve_sweep/` and matching shared
`/scratch-shared/scur0933/csrv2/predictions/E10/` directory. Existing pilots,
MRL/native sweeps, embeddings and notebooks remain separate.

```bash
mkdir -p outputs/slurm
sbatch --job-name=E10_flashretrieve_sweep --time=02:00:00 \
  jobs/snellius/E10_flashretrieve.job configs/performance/extensions/flashretrieve_sweep.toml
```

Submitted **30402454** after18local and18Linux CPU tests (oneCUDA-dependent
skip), optional-absent/native regression18pass/5skips, pinned source/package/
scientific-config checks and frozen57-file hash guard. The GPU checks for the
new output alias/staged path run inside this allocation before timed cases;
CPU tests do not establish CUDA compatibility. Submission receipt:
`results/E10/flashretrieve_sweep_submission_20261208/summary.json` plus shared copy.

## Full sweep result · 9 December 2026

30402454 completed exit0 in12m01s. Six cases/12000 raw measurements pass:
GPU alias identity, public/staged parity, independent full1M sampled rankings,
512-query selected-ID dots, initial all-width/137-term/zero/tie/reorder/changed
query fixtures. All13 raw JSON/JSONL home/shared/local hashes match. Raw means,
medians,p95, query order and per-observation phase sums are verified. All marker
calibrations accepted (0.225–1.394%), so all12000 observations contain device
CUDA events. No OOM. Six files preserve6980unique query rankings each (41880
rankings checked,10distinct valid original row IDs/finite descending scores).

Mean wall milliseconds per512-query batch, one1M-document index:

| k | GPU-result search | Whole staged call incl.CPU | Saved MRL full search |
|--:|--:|--:|--:|
| 2 | 0.8405 | 3.6459 | 13.7985 |
| 4 | 1.1187 | 3.9243 | 14.2059 |
| 8 | 1.3230 | 4.1907 | 14.2361 |
| 16 | 1.8402 | 4.7073 | 14.2880 |
| 32 | 3.6757 | 6.6117 | 14.7145 |
| 64 | 10.4085 | 13.4840 | 16.4183 |

CPU mapping/packing averages2.59–2.87ms, bulk collection0.20–0.25ms. Both the
GPU-result and whole-call latencies are below the saved one-block MRL numbers
at all six widths in these runs. Different allocations and FP16 document
storage vsFP32 baselines remain qualifications; this does not isolate a
precision-independent algorithm advantage. FP16 relevance metrics can be
evaluated from the captured rankings without new GPU search.
Verification receipt: `results/E10/msmarco_1m_csrv2_flashretrieve_sweep/verification.json`
plus shared copy. No new job or notebook change was made during verification.

## SPLADEv3 extension · submitted 14 December (D-072)

Config: `configs/performance/extensions/spladev3_flashretrieve_sweep.toml`.
Reuse complete SPLADEv3 shards, the same1M-document/6980-query manifest and
unchanged pinned FlashRetrieve. No encoding, SAE, training or L2 normalization.
Keep largest positive weights at k2/4/8/16/32/64 in the original30522 vocabulary.
One document-only full-corpus index per k, no external blocking/custom scorer.

Same completed CSRv2 FlashRetrieve protocol: B512/100warmups/2000timed batches,
exact top10 on **FP16-stored documents**, FP32 queries/accumulation. Keep GPU-ready
search and whole-call CPU+GPU walls; native-stream CUDA events with10-pair2%
overhead gate, otherwise20 separate profiling batches. Scoring and selection
are coupled: never label this scoring-only. Existing artifact/hash/order,
overflow, sampled full-corpus correctness and public/staged parity gates remain.
Wrapper checks qrels coverage before the sweep and evaluates actual saved FP16
rankings on CPU afterward, no additional GPU search/FP32 quality reuse.

Command (oneA10040GB/18CPUs,max60min, frozen runtime exported at submission):

```bash
mkdir -p outputs/slurm
sbatch --job-name=E10_spladev3_flashretrieve --time=01:00:00 \
  jobs/snellius/E10_flashretrieve.job \
  configs/performance/extensions/spladev3_flashretrieve_sweep.toml
```

Results: `results/E10/msmarco_1m_spladev3_flashretrieve_sweep/` (summary, rawcases,
rankings, quality.json), copied to the matching shared `predictions/E10/`.
Indexes: shared `predictions/E10/flashretrieve_indexes/msmarco_1m_spladev3/`.
Logs: `outputs/slurm/%x-%j.out`. Use existing isolated optional environment,
check installed source hashes/CUDA12.6 and freeze adapter/config before dispatch.
