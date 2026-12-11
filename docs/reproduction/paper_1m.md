# E7 · Original CSRv2 corpus reconstruction

Decision D-061, "Original mixed 1M corpus and merged encoding preparation".
The user-supplied `build_corpus_1m.py` is preserved byte for byte
under `src/csrv2_repro/performance/csrv2_corpus/`, beside the original sparse
kernel. `SOURCE.json` identifies the attachment and its SHA256. Do not format or
edit the original file. Our wrapper is `scripts/prepare_paper_corpus.py`.

## Completed CPU build

Job **30270195**, 6 December 2026, completed with exit0 in **4m43s** on Rome.
No GPU was allocated and no encoding/search was submitted.

- 1,000,000 globally distinct document texts; 47,235 queries.
- Original size1M/seed42, all11 source datasets, unchanged sampling/shuffle.
- Manifest SHA256 `b1fe4031bb2795843ef8a20ef3310d7e5c593809aae89252e63c1de4aedf24b7`.
- 6,138,677 candidates after deduplication **within** sources; this sum is not
  a cross-source unique-document count.
- 13 sampled cross-source duplicates replaced (SciFact1, SciDocsRR12).
- Before/after Hugging Face repository revisions agree; source download hashes,
  original output hashes, counts/quotas, global document distinctness and
  original-to-manifest text/ID/task/order equality passed.

| Source | Sampled documents |
|---|---:|
| ArguAna | 1,405 |
| NFCorpus | 585 |
| CQADupstackGaming | 7,380 |
| CQADupstackUnix | 7,719 |
| ClimateFEVERHardNegatives (full Climate-FEVER corpus) | 882,371 |
| FiQA2018 | 9,383 |
| SCIDOCS | 4,179 |
| SciFact | 844 |
| AskUbuntuDupQuestions | 1,099 |
| StackOverflowDupQuestions | 63,202 |
| SciDocsRR | 21,833 |

## What the original script does

1. Download corpus/query files from the11 listed repositories, independently
   of MTEB's hard-negative task loader. Climate-FEVER therefore contributes its
   full corpus despite the task label used in the attachment.
2. Join nonempty stripped title/text fields with a newline; discard empty and
   repeated texts within each source. Deduplicate queries separately.
3. Allocate `floor(1M * source_count / total_count)` documents per source and
   distribute leftover slots by largest fractional remainders.
4. Generate a random permutation per source. Select distinct texts in that
   order, skipping texts already selected from earlier sources. The reserve
   provides replacements; exhaustion raises an error rather than duplicating.
5. Shuffle all selected documents with the same seeded generator, assign final
   sequential IDs, and write corpus_1m.jsonl plus queries.jsonl. Its manifest.json
   is a **count summary**, not our ordered encoding manifest.

The wrapper executes this exact CLI through the active Python environment.
It then writes our four fields `id`, `text`, `role`, `task`, documents first and
queries second, preserving both original sequences and every text byte. Original
source IDs/splits remain in the unmodified raw outputs. No qrels are constructed.
This reconstructs the supplied recipe using recorded current dataset revisions;
historical paper document IDs have not been independently recovered.

## Locations and CPU command

Shared root: `/scratch-shared/scur0933/csrv2/predictions/E7/artifacts/paper_1m/`.

| Path below root | Content |
|---|---|
| `source/` | Original per-source corpora, corpus_1m.jsonl, queries.jsonl, count summary |
| `inputs/manifest.jsonl` | Frozen four-field encoding input |
| `inputs/verification.json` | Counts, source revisions, hashes and verification |
| `embeddings_fp32_merged/` | Future encoding artifacts; not created by this build |

The small report also lives at `results/E7/paper_1m_corpus/verification.json`,
with a shared copy under `predictions/E7/paper_1m_corpus/`. A local count summary
is `results/E7/paper_1m_corpus/source_summary.json`; bulk texts stay shared.
Log: `outputs/slurm/E7_paper_corpus-30270195.out`.

```bash
mkdir -p outputs/slurm
sbatch jobs/snellius/E7_paper_corpus.job
```

This is CPU-only. On a completed bundle the wrapper verifies the frozen files
instead of downloading or resampling. An unverified pre-existing source directory
is refused to prevent accidental overwrite of an interrupted build.

## Prepared encoding protocol

`configs/E7_paper_encoding.toml` pins the manifest checksum and both counts.
Two passes: base Qwen (also the MRL source), then adapted CSRv2 plus SAE k2.
Both store pre-head FP32 embeddings so search k does not require re-encoding.
No CSRv2-linear, SPLADE or training is included in this reconstruction.

Explicit assumptions, not settings supplied by the corpus attachment:
one GPU, FP32/highest arithmetic, left padding, 512token cap, batch8, upstream
MTEB instructions on queries only and no document instruction (D-062, superseding
the initial both-role assumption to match the MS MARCO role policy).
Two CQA labels are mapped to their upstream
Retrieval prompt names through `prompt_tasks`; manifest task labels stay intact.
Manifest-order batches can contain different prompts: prefix construction is
inside encoding wall time, Qwen last-token pooling includes all prompt tokens,
and the full public batch encode call provides a correctness reference with
identical padding (single-text references can change absolute positions).
Pooling that excludes prompt tokens is rejected for mixed-prefix batches.

With `merge_lora = true`, model loading merges through PEFT's safe merge API,
removes tuner wrappers, checks before/after embeddings on two fixed canaries,
and records merged layer count/error/setup time before warm-up or inference.
The CPU local transformer/LoRA/SAE tests cover merged and unmerged inference.
`merge_lora` and `encoding_order` participate in artifact identity; new settings
cannot resume/relabel old unmerged arrays. Legacy configs keep their behavior.

Encoding wall covers tokenization, transfers, backbone/pooling/normalization and
SAE. CPU tokenization, CUDA backbone and CUDA SAE phases are recorded separately,
with existing marked/unmarked overhead calibration. Loading, merge, warm-up,
validation, output copies and writes stay outside this inference timer; the
separate pipeline clock includes their elapsed time. Do not add overlapping
CPU and CUDA intervals. Queries have separate totals from the1M documents.

**GPU validation is pending.** Before full encoding: run the bounded GPU
preflight and save/resume gate, verify real mixed prompts/merged outputs/memory,
and estimate the new mixture's throughput including disk commits. Do not use
the Slurm wrapper's default4h limit for the full run without this budget check.

## Existing runners, separate results

These commands are prepared, not submitted:

```bash
# Only after authorization: short GPU validation first.
sbatch jobs/snellius/E7_performance.job encoding configs/E7_paper_encoding.toml --preflight-only

# Full encoding needs an explicit wall-time budget from the GPU check.
uv run --frozen python -m csrv2_repro.performance.encoding --config configs/E7_paper_encoding.toml

# Reuse the completed encoded artifact; no text encoding here.
sbatch jobs/snellius/E7_performance.job reproduce configs/E7_paper_reproduce.toml
sbatch jobs/snellius/E7_performance.job benchmark configs/E7_paper_native_scoring.toml
```

D-062 additionally authorizes the bounded encoding pilot via
`jobs/snellius/E7_paper_encoding_check.job`: one A10040GB/max30minutes, existing
encoding preflight followed by a tiny real-model save/resume comparison. It
never calls full corpus encoding. Inputs/model checksums are checked against
`results/E7/paper_1m_encoding/pilot_submission.json` before model loading;
reports are copied to shared predictions/E7/paper_1m_encoding on exit.

Search: one1M block,512queries/100warmups/2000rounds, k2/4/8/16/64, scoring only.
Original-kernel run:11 cases (Qwen full,5MRL,5CSRv2), retaining original internal
scoring and excluded query preparation separately. Native run:10 cases
(5SpMM,5SpGEMM), keeping resource failures explicit. Full Qwen is2560wide,
distinct from Table16's4096 entry. No top10 is charged to scoring. Keep this
timing workload separate from MS MARCO quality/Pareto results and their qrels.

Small outputs go to `results/E7/paper_1m_encoding/`, `paper_1m_reproduce/`,
`paper_1m_native_scoring/` with shared result copies on exit. Future notebook
figures read saved results; no plots are produced by GPU workers.

## Independent health audit · 6 December 2026

CPU job30273403 passed. `scripts/verify_paper_corpus.py` does not import the
builder or its wrapper and performs no downloads or corpus writes. It checks:

- Every final document/query: strict schema/UTF-8/JSON, nonempty texts, sequential
  document IDs, unique identities, globally distinct documents and within-source
  distinct queries; all manifest fields/order match the original output.
- Every pinned raw download checksum and every reconstructed deduplicated
  source record, including title/text formatting, original IDs and split tags:
  6,138,677 prepared source documents and47,235 queries match raw inputs.
- Independent rational-arithmetic quotas, seed42 sampling, cross-source
  replacement and global shuffle: all1M selected record signatures and every
  output position match. Both before/after hashes of frozen outputs match.
- All three experiment configs reference the actual manifest checksum/counts.

Read `results/E7/paper_1m_corpus/audit.json` (also shared under predictions/E7).
The exact audit source is preserved there as `audit_source.py`. CPU audit time
was219seconds, independently of queue/setup. Re-run using:

```bash
sbatch jobs/snellius/E7_paper_corpus_audit.job
```

The audit found0 NUL-containing documents and9 documents containing a Unicode
replacement character already in the original sources; no conversion corruption
was introduced. There are2,317 query texts also present among sampled documents,
consistent with the original input reconstruction; no relevance evaluation is
claimed for this timing collection. Character lengths: min2, median319,
p95=1,593, max113,535. These are characters, not tokens; the512token cap is a
later, explicit encoding setting and the corpus itself remains untruncated.

The existing-bundle reuse verifier was strengthened to recheck original-script
integrity, successful receipt, manifest identity, size/seed, source quotas,
schema/nonempty text, sequential IDs and query deduplication rather than relying
on previous receipt checks. Fifteen CPU tests include corrupted logical metadata
with recomputed checksums. No corpus rebuild or data modifications were needed.
The original build wrapper is archived shared as `build_wrapper.py`, matching
its recorded build-time checksum; `code_verification.json` describes that earlier
code snapshot. GPU encoding correctness/memory/timing validation remains pending.

## Concurrent full encoding (D-064)

The full run uses two independent A10040GB jobs, each capped at72h:

| Config | Encoded model | Reused for |
|---|---|---|
| `E7_paper_encoding_dense.toml` | Qwen3-Embedding-4B | full Qwen and every MRL width |
| `E7_paper_encoding_csrv2.toml` | released CSRv2, merged LoRA, SAEk2 | adapted pre-SAE vectors for every sparse width |

Same audited1M documents and47235queries, FP32/highest, batch8, max512tokens,
left padding, manifest order, source-task query instructions and no document
instruction. Encoding and marker/resume implementation is byte-identical to
successful pilot30276084. Only model selection, run name and output directory
differ from the joint config. No extra MRL encoding is needed.

Each job writes under the shared corpus root to
`embeddings_fp32_merged_dense/` or `embeddings_fp32_merged_csrv2/`, with independent
state, journal, manifest and checksums. Small results are
`results/E7/paper_1m_encoding_<model>/encoding.json`, copied to shared
`predictions/E7/paper_1m_encoding_<model>/`. Logs stay in `outputs/slurm/`.
Frozen source/config copies in `outputs/paper_encoding_parallel_20261206/` protect
long jobs from subsequent checkout edits; execution-time hashes cover their
sources and the real-repository common helper, prompts, environment and lock.
The existing main checkout and upstream code remain in place.

The dependent CPU-only job invokes:

```bash
uv run --frozen --no-sync python scripts/combine_paper_encoding.py \
  --config configs/E7_paper_encoding.toml \
  --parts configs/E7_paper_encoding_dense.toml configs/E7_paper_encoding_csrv2.toml
```

It runs only after both GPU jobs succeed, validates input identities, completion,
array checksums/shapes and matching protocols, then hard-links the four immutable
arrays into `embeddings_fp32_merged/`. It combines raw journals and metadata,
preserving each model's provenance and pipeline elapsed time separately.
This final artifact works with existing paper search configs. No re-encoding,
array copying, search or notebook work is performed. Individual jobs can resume
independently using their exact frozen config/runtime. Concurrent elapsed time
is not the sum of per-model elapsed times; use Slurm submission/start/end times.
The paper's roughly44.4h/model is a reference estimate, not a measured prediction
for this input/order/token cap. Concurrent execution changes elapsed time, not
the aggregate GPU work. Job IDs and frozen hashes are in
`results/E7/paper_1m_encoding_parallel/submission.json` (local/home/shared).


### Continuation after the72h limit (D-068)

Original model jobs30279354/30279355 timed out on9December at23:29/23:30CET;
Qwen committed829168documents and CSRv2 committed800056, both all47235queries.
All121 guarded runtime/input-config/environment files still match. Resume jobs
**30458094** (Qwen) and **30458105** (CSRv2) reuse the identical frozen source,
config and per-model artifact roots, each oneA10040GB/18CPU capped36h. The runner
checks committed vector checksums before remaining inference; original raw
batch observations remain in the journal and are counted once. No timing,
marker, saving or model changes. Replacement CPU finalizer**30458106** depends
on successful completion of both continuations; old30279356 was cancelled.
Submission/checkpoint counts/raw inference sums/original Slurm accounting are
in `results/E7/paper_1m_encoding_resume_20261209/submission.json` locally, in
`~/code`, and shared predictions/E7. A killed original invocation may have no
closed pipeline session: total allocation elapsed must include original Slurm
accounting, while paper-comparable encoding time uses the combined raw journal.


## Dependent paper scoring sweeps (D-069)

Two one-A10040GB jobs, each capped4h, depend on successful CPU artifact join
30458106. They use frozen configs/runtime in `outputs/paper_search_20261210/`;
canonical runner/kernel/config code is unchanged. The frozen job wrapper only
sets its reviewed PYTHONPATH and checks source/config/environment hashes before
invoking the existing CLI. Each case uses a fresh process, so the original
CSRv2 global sparse override cannot contaminate native PyTorch or dense cases.

| Job group | Command/config | Cases |
|---|---|---:|
| Reference + original kernel | `reproduce --config configs/E7_paper_reproduce.toml` | full Qwen +5MRL +5originalCSRv2 =11 |
| Native sparse implementations | `benchmark --config configs/E7_paper_native_scoring.toml` | 5SpMM +5SpGEMM =10 |

Both: audited original-builder1M documents/47235queries, same ordered queries,
one full1M block, FP32/highest,512queries/batch,100warmups,2000timed batches,
k2/4/8/16/64, scoring only. Input normalization/SAE/operand-format preparation
are outside scoring. Original CSRv2 reports internal `score_gpu_ms` and full
preparation-included `operator_gpu_ms` from the same five cases; its internal
query-dependent matching preparation is charged only in the full operator.
No duplicate run for the two scopes, no top10 inside measured loops. Raw wall,
CUDA stream events/calibration, peaks, correctness/resource probes are retained.
SpMM uses the verified contiguous dense query operand; SpGEMM uses native CSR
operands/output. A resource failure stays explicit with no block/scorer changes.
Existing20-round profile fallback and all-round marker policy are unchanged.

Small outputs: `results/E7/paper_1m_reproduce/` and
`results/E7/paper_1m_native_scoring/` (`summary.json`, per-case and preflight
JSONs), copied on exit to shared `predictions/E7/<run_name>/`. Logs:
`outputs/slurm/E7_paper_<group>-<job_id>.out`. Submission/job commands/source
hashes/dependency/package versions live in
`results/E7/paper_search_submission_20261210/submission.json` local/home/shared.
No encoding, training, quality, MS MARCO or notebook reruns. This reproduces the
paper timing protocol on the released Qwen-based models; fullQwen width2560
remains distinct from Table16's4096-wide reference.

Submitted10December: **30469655** reproduction, **30469656** native scoring;
both `afterok:30458106`, initially pending Dependency. Local and frozen-Linux
CPU regression45passed/1CUDA skip each;132 source/config/env checksums guarded.
