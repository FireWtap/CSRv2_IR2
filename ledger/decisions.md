# Decisions — append-only, numbered. Supersede with a new entry; never rewrite an old one.

Format:
## D-NNN (YYYY-MM-DD, who) Title
Decision. Why (1-2 lines). Status: active | superseded by D-MMM.

## D-001 (2026-11-03, francesco) Scope: Qwen3-Embedding-4B, retrieval only
Primary target is Table 3 (Qwen3-4B) Retrieval column; Table 2's retrieval-time column and Table 4's
ablation are ported to Qwen3-4B + retrieval as documented deviations (paper ran them on e5-Mistral-7B).
Why: Qwen3-4B has native MRL (no MRL finetune needed) and a released retrieval checkpoint; e5-Mistral-7B
needs batch-2048 LoRA MRL training. Status: active.

## D-002 (2026-11-03, francesco) Compute and environment
GPU work runs on Snellius (SLURM, jobs/snellius/). Env = uv + pyproject.toml + committed uv.lock, Python 3.11,
pins copied from upstream requirements.txt for the packages the text pipeline imports. Caches on
/scratch-shared/$USER/csrv2 (jobs/snellius/env.sh). Status: active.

## D-003 (2026-11-03, open) Qwen3-4B SAE hyperparameters
Paper Table 7 lists epoch=128, batch=256 for Qwen3-4B (e5: epoch=10, batch=128). 128 epochs is
suspicious. Default to the upstream script defaults/README command until checked against the released
ckpt's trainer_state.json. Status: open — resolve before E4/E5.

## D-004 (2026-11-03, francesco) Eval protocol details for Qwen3-4B
Follow upstream eval_all(): instruction prompts from upstream MTEB_task_prompts.json, left padding, max_seq_length 512,
cosine similarity, mteb 1.38.39 test split. Upstream applies the task instruction to queries AND documents
(model.prompts keyed by task name); Qwen3 recommends queries only. E1 runs both protocols to find which one
reproduces 58.37; the winner becomes the protocol for all later experiments. Batch size 16 instead of upstream's 2
(padding only; invariant for RoPE + last-token pooling). Status: active (protocol choice pending E1).

## D-005 (2026-11-03, francesco) Inference precision: fp32 (upstream) vs bf16
Upstream inference is fp32 by default. fp32 E1 costs ~7-10 A100-h per protocol; bf16 ~1h. Before any full run,
E1p measures the bf16-fp32 gap on NFCorpus+SciFact for (a) dense Qwen3-4B nDCG@10 and (b) the released CSRv2
ckpt nDCG@10 and TopK active-set agreement at k in {2,4,16,64,2560}. Status: open — decide after E1p.

## D-006 (2026-11-04, francesco) Table 3 CSRv2 column = released checkpoint
The CSRv2 column of Table 3 is filled with the released `Y-Research-Group/CSRv2-retrieval` ckpt (rev af16198, E6b),
not with our own retraining. Principle: use the authors' artifacts wherever they exist, and flag any gap between them
and the paper (known so far: ckpt trainer_state differs from the paper recipe, and test-qrel leakage in its recipe;
see docs/reproduction/upstream_training.md). Own retraining (E6) stays optional. CSR and CSRv2-linear have no released
Qwen3-4B ckpt (HF org checked 2026-11-04), so those columns need E3-E5. Status: active.

## D-007 (2026-11-04, francesco) Resolves D-005: all Table 3 evals in fp32
E1p (results/E1p/precision_report.json): bf16-fp32 dense macro dnDCG@10 = -0.10, 95% CI [-0.26, 0.03]; TOST at
delta 0.2 not passed on 2 tasks, so bf16 equivalence is not established. Evals use fp32, as upstream does. Cost ~12 A100-h
per backbone pass, so eval8 runs as three parallel jobs (PART=both|e6b|query). Status: active.

## D-008 (2026-11-07, francesco) Extend Table 3 to all six task types for Backbone, MRL and CSRv2 (E9)
Partly supersedes D-001's "retrieval only": Table 3's other five columns (classification, clustering, STS, pair
classification, reranking) are reproduced for the Backbone, MRL and CSRv2 rows only; CSR and CSRv2-linear stay out
(no released ckpts, need E3-E5 training). CSRv2 = released `Y-Research-Group/CSRv2-<type>` ckpts (D-006; revisions
pinned in configs/E9_csrv2_released.toml). Open retrieval gaps (MRL k<=16, CSRv2 k>=16) are parked, not blocking.
Protocol: tasks = upstream task_list.json via dataset_to_task.json (STS17, STS22.v2 named as in MTEB_task_prompts.json);
English subsets only (common.HF_SUBSETS; STS17 = en-en, since upstream's hf_subsets=["en"] leaves it no subset);
test split; fp32 (D-007); prompts as D-004 (instruction on every text for symmetric tasks, which equals upstream,
queries only for reranking); metrics accuracy / V-measure / cosine Spearman / cosine AP (paper App. B; mteb's
main_score is max_ap) / MAP, x100. Status: active.

## D-009 (2026-11-11, francesco) Results are not committed to git
Supersedes AGENTS.md's "commit results as small files". `results/` is gitignored (except .gitkeep) and untracked;
every result dir lives on shared scratch at /scratch-shared/scur0933/csrv2/predictions/<EXP_ID>/<run>/ (same layout,
readable by scur0911 and scur0944). Runs still write results/ locally with full provenance in summary.json; copy
(not mv) to scratch when done. Earlier commits on main still hold E0/E1p results in history; not rewritten.
Status: active.

## D-010 (2026-12-01, francesco) E11: CPU retrieval benchmark, CSRv2 + Seismic vs dense/MRL + FAISS
Extension beyond the paper (its efficiency numbers are GPU batched sparse matmul, Tab. 2 / E7). Question: does the
ultra-sparse CSRv2 code pay off in a realistic CPU serving stack, against the dense backbone and MRL served with
the standard CPU ANN index? Data: the E7 MS MARCO v1 1M subset (all judged dev/small passages + seeded uniform
background; 6,980 queries; queries prompted, passages raw) and its fp32 Qwen3-4B / released CSRv2-retrieval
(af16198) embeddings; codes from the released SAE (h=10240) at k in {2,4,8,16,32,64}, L2-normalized (= cosine).
Methods: FAISS IndexFlatIP + IndexHNSWFlat (M=32, efC=200, efS sweep) on dense d=2560 and MRL d=2..1024
(renormalized); exact inverted index (numpy) and Seismic (pyseismic-lsr 0.5.4: brute force + index, n_postings x
heap_factor sweep). Metrics: MRR@10 (MS MARCO official), nDCG@10, R@10 vs qrels; score-recall@10 vs the exact
search of the same representation; single-thread per-query latency (mean/p50/p99) on 1,000 random queries
(200 for exact dense); batch QPS; index bytes; build time. Hardware: half a Snellius genoa node (96 cores).
New deps: faiss-cpu 1.16.0, pyseismic-lsr 0.5.4 (Linux only; no macOS wheel). Not comparable to the paper's
numbers (other corpus, CPU); compared as Pareto curves. Config: configs/E11_msmarco1m_cpu.toml. Status: active.
Addendum (2026-12-01, francesco): E11 adds `numba_taat_exact`, a compiled exact term-at-a-time search over the
CSRv2 posting lists (src/csrv2_repro/sparse_kernels.py), so exact sparse latency is not Python overhead; its
rankings must equal the scipy ground truth id for id. New dep numba 0.68.1. Config: configs/E11_msmarco1m_taat.toml.
Addendum (2026-12-06, francesco): E11 adds `kannolo_hnsw`, kANNolo HNSW over the CSRv2 codes (k=2..64), so CSRv2
and MRL are also compared under the same index family (graph), not only Seismic vs FAISS HNSW. Same grid as FAISS
(M=32, efC=200, efS 16..512), graph="permuted"; latency 1 thread. Library control: kANNolo HNSW on MRL d=64/128 vs
the FAISS HNSW rows. New dep kannolo 0.19.0 (PyPI wheels, Linux + macOS). Config: configs/E11_msmarco1m_kannolo.toml.
Addendum (2026-12-14, francesco): E11 adds `splade` (naver/splade-v3 @ fdfeceb), the same SPLADE baseline as the GPU
part, so the CPU Pareto plot has it too. Vectors are the GPU part's unpruned encodings
(predictions/E10/artifacts/msmarco_1m_spladev3_fp32, same manifest sha256), pruned exactly as on GPU: top-k positive
weights of queries and passages, ties to the lower vocab id, raw dot product, no normalization, k=2..64, no unpruned
point. Methods: numba exact TAAT, Seismic brute force + index, kANNolo HNSW, with the grids of msmarco1m_cpu/_kannolo.
Exact CPU rows must reproduce the GPU MRR@10 (E7 msmarco_1m_spladev3_scoring). SPLADE-v3 is trained on MS MARCO, so
it is an in-domain reference, not a like-for-like baseline. Config: configs/E11_msmarco1m_splade.toml.
Addendum (2026-12-14, francesco): E11 adds `faiss_ivf`, FAISS IndexIVFFlat (inner product) on dense d=2560 and MRL
d=32..1024: the dense counterpart of an inverted index (a literal posting-list index is pointless for dense vectors:
every list holds every passage). nlist=4096 (~4 sqrt(N)), k-means on a seeded sample of 262,144 passages (64 per
list), nprobe 1..256; full vectors stored, so scores are exact. Same data, queries, latency subset and node as
msmarco1m_cpu. Config: configs/E11_msmarco1m_ivf.toml.

Addendum (2026-12-14, francesco): E11 adds `csrv2_linear`, the GPU CSRv2-linear representation on CPU: the selected
E5 head (E7/artifacts/csrv2_linear_selected, sha256 pinned in config, canaries checked) applied to the cached Qwen
dense vectors, top-k pre-activations, ReLU, L2 norm, cosine; k=2..64; same methods/grids as CSRv2 (numba exact,
Seismic, kANNolo HNSW); exact MRR@10 checked against E7 msmarco_1m_linear_scoring. Also fixes `to_csr`, which could
reorder the caller's value array in place when k == kmax (arrays <= 256 rows only; prior full runs verified
unaffected: exact CSRv2 MRR = E7 GPU to 1e-12). Config: configs/E11_msmarco1m_linear.toml.
## D-010 (2026-11-08, niccolo/codex) E7 pilot and timing protocol
Use SciFact test, upstream prompting on both sides, fp32 Qwen3 and released CSRv2 for the pilot.
Time encoding and exact search separately. Search includes top-10 selection and uses CSR corpus
blocks with dense queries via PyTorch on CUDA. The 32/20/100 pilot differs from the paper's 512/100/2000;
the 1M corpus and exact upstream kernel are unspecified. Use the shared read-only feature cache and
a separately configurable scratch destination. Status: active. See docs/reproduction/e7.md.

## D-011 (2026-11-10, niccolo/codex) E7 encoding phases and search memory
Keep wall-clock encoding totals and record CUDA stream intervals around the backbone and SAE
in the same forward. Validate marker perturbation on a paired SciFact smoke. Measure the
PyTorch allocator peak on one additional warmed search batch per case, with the corpus
already resident. Keep representation bytes and peak allocation as separate metrics.
Status: active. See docs/reproduction/e7.md.

## D-012 (2026-11-11, niccolo/codex) E7 merged cache pilot
Use the eight MTEB retrieval test tasks and their shared FP32 caches. Keep all corpus rows
and use an explicit manifest for search. Use 512 queries per batch, 100 warm-ups, 2,000 timed
rounds and 16,384 documents per block. The pilot runs only search. Defer the 1M corpus recipe.

## D-013 (2026-11-12, niccolo/codex) E7 duplicate-row experiments
Use all cached retrieval8 rows, repeated evenly and shuffled, as a 1M-row timing workload.
Compare unique texts and repeated rows at the same row count in a separate paired run.
Use the same queries, block size and search code. Profile scoring and the remaining search
work outside the main latency timing. Treat repetition as a measured workload choice.

## D-014 (2026-11-13, niccolo/codex) E7 single-block and sparse-query diagnostics
Reuse the 1M repeated-row workload from D-013 and its saved baseline. At width 2, compare
one document search block for MRL and CSRv2, while preparing CSRv2 in 16,384-row chunks.
At widths 2 and 64, keep 16,384-row search blocks and compare CSR × CSR plus exact
sparse top-10 against the previous sparse × dense path. Keep 512-query batches,
100 warm-ups and 2,000 timed rounds. Record 20 separately profiled batches.
Treat the block sizes, score selection paths and repeated corpus as E7 protocol choices.

## D-015 (2026-11-13, niccolo/codex) E7 selector and block-size comparison
Reuse the D-013 1M repeated corpus at width 2. Compare two-sort, dense top-k,
and padded row-wise top-k on paired precomputed CSR scores. Select one method
for both block layouts by mean relative latency across layouts. Retain the
512/100/2000 protocol for the two full-search measurements. See the E7 guide.

## D-016 (2026-11-13, niccolo/codex) E7 full single-block width sweep
Use one 1M-row search block for both MRL and CSRv2 at widths 2, 4, 8, 16 and 64.
Use the padded selector from D-015 with sparse queries for CSRv2. Keep the
previous workload and timing protocol. Save each completed case so a GPU
memory failure at a larger width preserves the earlier results.

## D-017 (2026-11-14, niccolo/codex) Planned E7 main latency sweep
Reuse the repeated 1M-row corpus and 512/100/2000 protocol. Cross four document
block sizes with fixed search paths for full Qwen, MRL, and CSRv2. Use 16,384
as the common reference and record raw phase times in separate profiling rounds.
See docs/reproduction/e7_latency_sweep.md for planned deviations and reporting.

## D-018 (2026-11-14, niccolo/codex) Planned E7 scoring and selection ablations
Use paired CSRv2 tests at widths 2, 16, and 64 with the same cached workload
and 16,384-row blocks. Time the two scoring paths and the three selectors
independently. See docs/reproduction/e7_latency_sweep.md.

## D-019 (2026-11-15, niccolo/codex) E7 sparse scoring and memory diagnostics
Use the main sweep's 1M-row workload. Pair three scorers at all six widths and 16,384-row
blocks with three warm-ups and 30 timed batches. Compare default cuSPARSE and ALG2 at one
block and width 64 in separate processes using the same direct API and exact top-10.
See docs/reproduction/e7_latency_sweep.md.

## D-020 (2026-11-15, niccolo/codex) E7 sparse multiplication orientation
Pair query-major and document-major CSR products under default cuSPARSE with int32
indices, 16,384-row blocks and widths 2, 16 and 64. Measure scoring and exact top-10
separately over 30 paired 512-query batches. Charge output conversion to full search.

## D-021 (2026-11-16, niccolo/codex) E7 one-block posting-list diagnostic
Use FP32 posting-list accumulation into dense scores at widths 2, 16 and 64 on
the saved 1M workload. Pair with native CSR at widths 2 and 16. Check exact scores
and top-10 at all widths. Treat this as an alternative scorer to Table 16.

## D-022 (2026-11-16, niccolo/codex) E7 overlap and sparse-format controls
Hold the 1M document vectors fixed and permute query feature IDs using two fixed
permutations. Preserve each query's weights, active count and norm. Compare
native CSR, native COO and posting-list scoring at widths 2, 16 and 64. The
permuted queries are a scoring-work control with a different ranking objective.

## D-023 (2026-11-17, niccolo/codex) E7 posting-list score accumulation
On the saved 1M-row workload, compare the existing posting scorer, an eight-stripe
schedule, and the same schedule with the 64 most frequent features scored by
strict FP32 dense multiplication. One block, real 512-query batches, widths 2,
16 and 64. Include full score buffer initialization in scoring and time it
separately. This diagnostic evaluates alternative exact scorers, with top-10
outside the timer. See docs/reproduction/e7_latency_sweep.md.

## D-024 (2026-11-17, niccolo/codex) E7 duplicate control with sparse queries
Fix one search block at 200,000 rows and k=64. Compare distinct cached
documents with four balanced, disjoint quarters repeated four times each.
Use identical queries and native CSR scoring. Verify matched aggregate work
and report scoring time and memory. See docs/reproduction/e7_latency_sweep.md.

## D-025 (2026-11-17, niccolo/codex) E7 native operand layouts
Compare five native expressions using the same one-block 1M corpus at widths
2, 16 and 64. Include contiguous dense query columns and dense times CSC,
which change SpMM descriptor layouts. Keep conversions outside timing and
include output allocation. See docs/reproduction/e7_latency_sweep.md.

## D-026 (2026-11-17, niccolo/codex-side) E7 reusable SpMM output
Pair native sparse.mm with addmm beta=0 using a reusable output on the existing
1M corpus at widths 2, 16 and 64. Keep contiguous query columns, one document
block, strict FP32, three warm-ups and 15 timed batches. Measure each method's
total peak memory independently. Verify changing batches and zero queries.
The standalone entry point is scripts/diagnose_e7_spmm_buffer.py.

## D-027 (2026-11-17, niccolo/codex-side) E7 controlled SpMM feature positions
Hold one-block CSR-times-dense addmm with a reusable output fixed at k=64,
1M rows, 512-query batches and strict FP32. Compare real features (10,240),
zero extension to 16,384, uniform unique supports in 16,384, and 64 shared
hot features in 16,384. Preserve each row's weights, norm and nonzero count.
Use three warm-ups and 15 measured batches in rotating order. This is a
synthetic sensitivity diagnostic, not the authors' Mistral or corpus setup.
The standalone entry point is scripts/diagnose_e7_spmm_inputs.py.

## D-028 (2026-11-18, niccolo/codex-side) E7 one-block native SpGEMM orientation
Compare Q CSR times D-transpose CSR with D CSR times Q-transpose CSR at k=64
on the unchanged 1M-row workload, one A100 40 GB and strict FP32. Use three
warm-ups and 15 paired 512-query batches in alternating order. Prepare both
orientations outside timing. Time native sparse.mm plus output allocation,
with synchronization, and exclude output conversion, validation and top-10.
Record each resource failure and compare successful paired batches. Verify
all documents for small query probes and sampled documents for full batches.
The standalone entry point is scripts/diagnose_e7_spgemm_orientation.py.

## D-029 (2026-11-18, niccolo/codex) E7 warmed SpMM scoring trace
Diagnose the fastest reliable native scorer at k=64 on the unchanged 1M-row
workload, one block, 512-query batches and strict FP32. Use contiguous dense
query columns and addmm beta=0 with a reusable output. After three warm-ups,
pair 15 plain wall-clock timings with 15 CUDA-event timings in alternating
order. Separately trace three warmed calls with CPU and CUDA activities and
memory events; exclude all input preparation and selection. This is a short
implementation diagnostic, not a paper reproduction sweep. See
scripts/diagnose_e7_spmm_trace.py and jobs/snellius/E7_spmm_trace.job.

## D-030 (2026-11-19, niccolo/codex) E10 efficient sparse retrieval extension
Register E10 for specialized sparse retrieval, starting with Seismic and the
released Qwen-based CSRv2 embeddings. This extends the study beyond E7's paper
timing reproduction. Reuse caches and the SAE, initially without corpus repetition.
Evaluate complete search latency against exact-reference recall, plus index
memory and construction cost, with explicit hardware and thread settings.
Keep E10 code, outputs and reporting separate from E7. Status: planned;
implementation and runs are pending.
Scope and destinations are in docs/reproduction/plan.md.

## D-031 (2026-11-19, niccolo/codex) E10 implementation and initial pilot
Use separate export/search commands in e10_seismic.py, reusing E7 cache/SAE
helpers without changing E7. Start with original SciFact test, 16 active
features, one search thread, 20 warm-up queries, three query passes and heap
factors 0.5/0.7/1.0. These are extension pilot settings, not paper parameters.
Pin pyseismic-lsr 0.5.4 (Linux-only) and psutil 7.2.2 in the optional seismic
extra; preserve existing default package versions. Seismic's standard index
stores FP16 document weights; evaluate against the original FP32 reference.
Record ordinary and tie-aware recall, complete retrieval latency, serialized
size and process RSS. Native build randomness has no exposed seed; save the
index and hash. Keep large artifacts in shared scratch e10/ and small results
under results/E10/. Details and commands are in docs/reproduction/e10.md.

## D-032 (2026-11-19, niccolo/codex) E10 combined CPU pilot
Run the initial SciFact k=16 export and Seismic search sequentially in one
Rome allocation, 16 cores for up to 20 minutes, without a GPU. CPU SAE
projection may use all allocated cores; search uses the single thread from
the D-031 config. Reuse cached backbone outputs and retain the original
corpus and all 300 queries. This validates E10 on real vectors and does not
measure a speedup over exact GPU search. Entry point: E10_pilot.job.
Storage note: the shared project root cannot create new top-level directories.
Set E10_ROOT to /scratch-shared/scur0933/csrv2/predictions/E10/artifacts in
the job wrappers; keep account-local model caches from env.sh. The runner
defaults to $SCRATCH_ROOT/e10 (outputs/e10 locally) when E10_ROOT is unset.

## D-033 (2026-11-23, niccolo/codex) E7 author-kernel scoring reproduction
The authors supplied custom CUDA code and clarified that Table 16 excludes its
query-dependent preparation. Qwen is used at the lower widths; only 4096 uses
Mistral. Preserve the attachment unchanged under author_sparse_mm, including
source hashes. Add a separate scoring-only runner; leave E7 search unchanged.
Use the existing 1M repeated corpus and query order, strict FP32, one A100 40GB,
512 queries, k=2,4,8,16,32,64, 100 warm-ups and 2000 measured calls per method.
Run each method/width in a fresh process because the extension overrides a
PyTorch operator and retains global GPU buffers. Preflight correctness and
full-shape memory at every width before the full sweep; estimate budget from
complete-call wall time. Record author preparation/scoring/operator intervals,
wall time, output branch, memory and raw samples. Never alter vector values to
force the packed path. The repeated corpus and extra width 32 are deviations.
The job loads CUDA/12.6.0, uses two compile workers and isolates Matplotlib
3.10.7 with uv --with, leaving project dependency pins unchanged. The isolated
plotting environment pins Pillow 11.3.0 and dateutil 2.9.0.post0 for compatibility,
and NumPy 2.2.6 to preserve project arithmetic. Allow up to four A100 hours,
aborting before the long loop if preflight exceeds the budget.
See docs/reproduction/e7_latency_sweep.md and E7_author_scoring.job.

## D-035 (2026-11-25, niccolo/codex) Performance package refactor
Checkpoint dff3b05 preserves the historical E7 code/configs/diagnostics. Replace
those active entry points with performance/{reproduce,benchmark,encoding}, sharing
ordered vector artifacts, scoring, exact selection and measurement. Preserve the
author attachment byte-for-byte under performance/csrv2_sparse_mm; isolate its
operator override in child processes. Keep teammate quality runners unchanged.
Keep the repeated-corpus policy and existing results. Collect raw phase samples
with paired marker-overhead calibration; fall back to separately profiled samples
when instrumentation exceeds the configured tolerance. Author score-only timing
excludes its query-dependent preparation; complete search includes it. Artifact
identity is independent of run_name, with resumable batch encoding and pinned
adapter base loading reused from the E10 transfer branch. MS MARCO sampling and
the expensive 1M encoding remain deferred until their protocol is approved.
Implementation and validation are local; no cluster job is authorized by this refactor.

## D-036 (2026-11-25, niccolo/codex) MS MARCO 1M evaluation corpus
Use official MS MARCO v1 passage dev/small (all 6,980 queries). Retain every
distinct positively judged passage for these queries, then uniformly sample
without replacement from the remaining full-corpus passage IDs to reach exactly
1,000,000 IDs, using NumPy PCG64 seed 42. Preserve original text and IDs; order
queries by numeric ID and passages in official collection order. No BM25/model
filter, text deduplication, training or synthetic repetition. Keep all original
qrels; unjudged background passages are not asserted to be nonrelevant. This is
a custom subset, not directly comparable to full-collection leaderboard scores.
Record official input hashes, source archive reference checksum, selected-ID and
output hashes and validation counts. Generate and independently rescan artifacts
before encoding; keep the preparation script separate from inference/search.
Snellius SSH currently refuses connections, so preparation is local. No encoding
or GPU job is authorized by this manifest-generation task.

## D-037 (2026-11-27, niccolo/codex) Full MS MARCO encoding
User requests starting the real encoding after the passed A100 preflight.
Encode D-036's 1M passages and 6,980 queries with pinned base Qwen and released
CSRv2, FP32, left padding, 512 tokens, batch 8, query-only instruction, SAE k=2.
Save both pre-head matrices on scur0933 shared scratch; MRL derives from base
Qwen without another backbone pass. One A100 allocation, 72h wall cap. Run a
small real-checkpoint save/interruption/resume comparison inside that allocation
before the full pass. Record invocation elapsed time including loading/writes
separately from batch compute timers; closed invocation logs exclude abrupt-kill
intervals, which require Slurm accounting. No full search sweep is part of this job.

## D-038 (2026-11-29, niccolo/codex) Bounded LoRA merge diagnostic
One separate script imports the existing encoder without changing production
runners or saved embeddings. Compare bare Qwen, current unmerged CSRv2+SAE and
merged/unloaded CSRv2+SAE on 256 seeded original eight-document batches from the
MS MARCO artifact, preserving padding and FP32/512/k2 settings. Three Latin-order
rounds, 50 warmups per condition block; load one model at a time. Verify saved
vectors and merged outputs before timing; report sparse support changes with
tie-aware checks. Record raw wall/CUDA phases/memory and paired bootstrap CIs
over distinct batches, not repeats. One A100, one-hour wall cap; loading and
merging excluded from inference timers but recorded separately. This tests our
implementation's adapter overhead and cannot replace measured 1M encoding time
or establish the authors' adapter handling. User authorizes implementation/run.

## D-039 (2026-11-29, niccolo/codex) MS MARCO scoring-quality Pareto data
Use D-036's original 1M passages and all 6980 dev/small queries, reusing D-037
FP32 artifacts. One 1M block, 512 queries/batch, 100 warmups, 2000 timed batches;
full Qwen once, MRL and three CSRv2 scorers at k=2,4,8,16,32,64 (25 cases).
Scorers: author attachment, native sparse x contiguous dense, native sparse x
sparse. Record all CUDA/wall samples and author preparation separately; paper
score-only interval excludes the author's preparation, while native backend
interval includes native operator work. No top-10 in timing. Report OOM or
unsupported inputs explicitly and continue feasible cases without substitutions.
Compute canonical quality once per representation (13 evaluations), using
exact native dense/SpMM at batch 32 outside timing, all real queries once with
no padding, score-descending/manifest-row-ascending ties; save per-query top-10,
MRR@10 and binary nDCG@10. Scoring backends are checked against reference dots;
quality is attached to representations, not each backend's arbitrary tie order.
Plots/frontiers belong in notebooks only. One A100, 3h cap; user authorizes run.

## D-040 (2026-11-29, niccolo/codex) Encoding estimate in the report
User requests a clearly labelled merged-encoding estimate and cross-checks in
the reporting notebook, without another full run. Primary estimate: measured
full-document Qwen batch wall time plus ceil(N/B) times the mean paired
merged-minus-base batch wall increment from D-038, excluding queries/writes.
Use original complete batches and average repeats before batch bootstrap.
Intervals describe conditional input sampling, not cross-allocation uncertainty.
Show measured unmerged time unchanged, alternative estimators, held-out split
prediction checks, nonpadding-token strata, round sensitivity and output checks.
CPU and CUDA phase totals retain distinct clocks and are never stacked as an
exhaustive wall-time breakdown. This estimate is not a measured merged 1M time.

## D-041 (2026-11-30, niccolo/codex) SPLADEv3 encoding for MS MARCO extension
User authorizes a complete SPLADEv3 encoding after enabling gated HF access.
Pin naver/splade-v3 fdfeceb91d7b9de7985b38addd3ba9f53a59a355; use exactly D-036's
1M documents/6980 queries and original order. FP32, right padding, max length
512, batch 8, raw text, no prompts, normalization or TopK pruning. This is a
same-dataset extension, not the paper's MTEB Table 9. Future k=2,4,8,16,32,64
and unpruned evaluations derive from these complete sparse outputs; no 40-400
case requested. Save atomic CSR shards (4096 rows), original IDs, frozen
manifest, checkpoint identity and raw batch timings on scur0933 shared scratch.
One A100/4h cap: first verify direct dense/sparse equivalence, long/partial
batches, disk roundtrip and resume, then time 2048 seeded document samples.
Abort the full pass if projected document compute exceeds 3h. Wall batch time
covers tokenization/transfer/MLM/pooling/sparse conversion; CUDA markers isolate
MLM and pooling stream intervals. CPU output transfer/writes are outside batch
timers but within invocation elapsed time; no Table15-equivalent claim or
training/retrieval job is part of this authorization.

## D-042 (2026-11-30, niccolo/codex) Exact document-only GPU inverted-index pilot
User authorizes implementation in a separate subfolder, local tests and a short
GPU pilot only; do not submit a full sweep until pilot results are reviewed.
Use original compact Triton scatter-add implementation informed by GPUSparse,
under performance/gpu_inverted/, without copying its dependency stack or global
operator overrides. Build feature posting lists from documents only via sparse
CSR-to-CSC conversion; preserve values/IDs, save hashes and input identity.
Charge score allocation/zeroing and posting accumulation to scoring; charge
query packing and top-10 to complete search. Record nested initialization and
accumulation events without double counting backend time, and paired marker
overhead. No bitwise-equality claim for atomic FP32 sums.
Pilot reuses D-037 vectors; 65536 seeded distinct original MS MARCO documents,
one block, 512 queries/batch, all k=2,4,8,16,32,64, 5 warmups and 20 timed batches
per scoring/search scope. These pilot values deliberately differ from the paper.
One A100/20m cap. Verify edge-case fixtures, full-batch scores for 64 selected
rows, full-subset exact top-10 for four queries per k and sparse persistence.
No re-encoding, qrel quality claims, approximation, new package pins or full run.

## D-043 (2026-11-30, niccolo/codex) Missing native/MRL pilot baselines only
User requests a quick pilot adding native PyTorch sparse x contiguous dense and
MRL, explicitly without repeating the completed inverted-index experiment.
Reuse D-042's exact saved corpus_rows.npy and saved index weights for native
CSR documents; project only CSRv2 queries, derive MRL from existing base Qwen
arrays. Same six k, 65536 documents, one block, 512-query batches, 5 warmups and
20 timed batches, matching previous query starts. Scoring only, no top-10 or
phase markers; retain one CUDA event pair for the total operator interval.
No new index construction, inverted kernel invocation, encoding or full sweep.
One A100/10m cap. Save separately as msmarco_gpu_inverted_pilot_baselines.
Comparison with the previous marked inverted results is exploratory because
allocation and instrumentation differ; never subtract estimated overhead.

## D-044 (2026-11-30, niccolo/codex) Paired posting-partition optimization pilot
User authorizes implementing and immediately testing one fair optimization,
not a full sweep. Keep the existing kernel unchanged; add an experimental
Triton kernel with eight programs per query/feature, each traversing disjoint
128-entry tiles p,p+8,... from the same document-only index. Use the same
partition/tile constants at every k. Boundaries are implicit in saved document
offsets, so no additional query-dependent plan is built outside timing.
Count all partition selection, score allocation/zeroing and accumulation in
one scoring interval. No pruning, quantization or top-10 timing. Reuse D-042's
saved 65536-document subset/indexes; regenerate query vectors from cached
pre-heads only. Paired current/partitioned on the same 512-query batches, all
six k, five warmups each and 20 alternating-order measured pairs per k, one
outer CUDA event pair and no phase markers. Check new-kernel edge fixtures,
all first-batch scores against current, independent sampled native dots and
top-10. One A100/10m cap; preserve raw timings and all failures. Do not promote
the experimental backend or submit a production run automatically.

## D-045 (2026-12-01, niccolo/codex) SPLADEv3 scoring-quality Pareto sweep
User authorizes a new job on D-036's exact 1M MS MARCO documents and 6980
queries, reusing D-041's complete SPLADEv3 CSR artifacts. Extend the existing
benchmark runner with an explicit SPLADE representation, not another timing
pipeline. Seven representations: symmetric TopK caps 2,4,8,16,32,64 and raw
unpruned vectors. Preserve 30522 coordinates and original weight scale; dot
product, no normalization, no prompts or model forward. Activation ties favor
lower feature IDs. Verify every shard hash/ordered ID and frozen manifest.
Match D-039: one A100 40GB, FP32/highest, one 1M block, 512-query batches,
100 warmups and 2000 timed scoring calls, all-round markers with calibration
reported, no top-10 in latency. Use existing native_spmm with contiguous dense
queries, the common PyTorch backend already measured for CSRv2. Outside timing,
evaluate exact canonical MRR@10/nDCG@10 on all 6980 queries, quality batch 32,
same qrels and manifest-row tie policy. Record actual query/document nnz because
SPLADE can have fewer than k active features. Save raw samples and rankings in
results/E7/msmarco_1m_spladev3_scoring and shared predictions/E7/. One A100/1h
cap, existing full-size preflight and budget gate before timed sweep. No
Qwen/CSRv2 rerun, encoding, experimental index or ANN in this job. Plots remain
in the existing MS MARCO notebook after results are available.
## D-046 (2026-12-01, niccolo/codex) Document-owned register accumulation diagnostic
User authorizes one short GPU diagnostic after online research and inspection
of the immutable author highk.cuh fallback. Hypothesis: replacing posting
atomics and output zeroing with document-owned register accumulation can help;
it also multiplies zero query coefficients, so a win is not assumed. Pack only
document coordinates/weights offline, without pruning or dense corpus storage.
Use the same 4-document/128-query tile and algorithm at all six k. Dense query
transpose/contiguity is online. Compare eight-partition postings, the candidate
and native SpMM on the frozen 65536-document subset, 512-query batches, 5 warmups
and 20 alternating-order rounds. Record two explicitly separate scopes:
prepared-operand scoring, and scoring including query formatting. In the latter,
include posting query packing or the dense-query transpose inside both wall and
GPU timers. No query-dependent plan is built offline. Both include complete
output allocation and initialization when needed; no top-10 in latency.
One A100/10m cap; fixtures and independent score/top-10 checks gate timing.
Retain raw samples, source hashes and failures. Do not change the default
backend, promote a winner or submit a full sweep automatically.
## D-047 (2026-12-01, niccolo/codex) MS MARCO report views and SPLADE integration
User requests a paper-facing report: setup, encoding, then 1M search latency
and quality-latency Pareto. Use native_spmm as the single CSRv2 implementation
in Pareto: complete six-width sweep and same backend as SPLADEv3. Keep Qwen,
MRL and seven SPLADE settings (six caps and unpruned); no author-kernel points
in Pareto. Latency comparison retains every measured 1M implementation, with
author attachment's score interval explicitly labelled as its reported timer.
Show excluded query-dependent preparation separately using measured event
intervals; do not infer an invalid multiplication or general misconduct.
General breakdown may split only measured CUDA intervals into backend work
and remaining stream time; no invented SpMM arithmetic/memory subphases.
Verify SPLADE ranking/metric/timing records independently before plotting;
check frozen corpus, qrels and protocol against original run. Preserve failed
SpGEMM k64 and marker overhead metadata. No new GPU experiment, mixed 65k
pilot latency, or top-10 timing in the scoring-quality Pareto.
## D-048 (2026-12-01, niccolo/codex) Full 1M MS MARCO gather scoring sweep
User authorizes running D-046's document-owned Triton kernel at the existing
real 1M MS MARCO scale. Register gpu_gather in the shared benchmark rather
than adding another timing runner. Same frozen manifest/checkpoint/FP32 vectors,
normalization/query order, one 1M block, 512-query batches, k=2,4,8,16,32,64,
100 warmups and 2000 scoring observations. Same kernel/tile at every width.
Only document packing is offline; format query operands outside the scoring
timer consistently with D-039 native SpMM. Timed work includes output allocation
and all kernel accumulation/stores, excludes SAE/normalization/top-10. Preserve
wall/CUDA intervals and peak VRAM; force all-round markers and report calibration
as in the saved main sweep. Full-size per-width preflight and time budget gate
precede timing. Gate new backend on GPU fixtures, independent dot-product checks
and exact top-10 for four queries. Keep raw samples/source identity and failures.
One A100 40GB/30m cap, run from scur0911 ~/code, existing shared artifacts;
no model encoding, other-method reruns, quality reevaluation or notebook changes.
Reuse original canonical quality only after confirming input identity. Save as
results/E7/msmarco_1m_gather_scoring and shared predictions/E7/. This is a new
measured candidate, not an automatic replacement of the report's selected SpMM.
## D-049 (2026-12-01, niccolo/codex) Full vectorized document-gather comparison
User requests the full sweep of the static audit's CUDA candidate. Add a separate
gpu_gather_vector backend, preserving the existing Triton kernel and immutable
Original CSRv2 attachment. Same padded document-only packing, four documents per
block, one warp per document and four adjacent FP32 query values per lane. No
fast-math, quantization, atomics, query-dependent offline matching or hidden
output conversion. Validate fixed 512-column contiguous/aligned query inputs and
launch on PyTorch's current CUDA stream. Lazy compilation occurs before timing.
Compare candidate, MRL and unchanged gpu_gather in the same one-A10040GB allocation
at all six widths 2,4,8,16,32,64 on the frozen real MS MARCO1M artifacts/query order.
One corpus block, FP32/highest, 100 warmups and 2000 marked scoring samples per
case, allocation included, top-10/normalization/query formatting excluded as in
D-048. Retain wall/CUDA phases, paired marker calibration, source hashes and VRAM.
All 18 full-size preflights and a remaining-time estimate gate the timed sweep;
GPU signed/changed/zero/padded fixtures on a non-default stream plus sampled dots
and four full-corpus rankings gate each candidate case. Fail on any preflight
failure, preserving JSONs. One-hour cap, no encoding, quality rerun or notebook
promotion. Save results/E7/msmarco_1m_vector_scoring and shared predictions/E7/.
## D-050 (2026-12-01, niccolo/codex) Reuse existing baselines for the CUDA sweep
User rejects redundant MRL recomputation. Supersede D-049's method grid with
gpu_gather_vector only, six widths and otherwise unchanged inputs/scoring
protocol. Reuse both saved MRL and gpu_gather sweeps; comparisons are across
allocations. Cancel 29974247, already running baseline preflights, before
editing the config. Preserve partial results/checks and the original source
snapshot. Reduced run uses msmarco_1m_vector_only_scoring and one A100/30m cap;
no baseline timing, encoding, or relevance reevaluation. Keep correctness and
memory preflight gates for the new invocation. Do not rerun existing measured
baselines without a specific scientific need and explicit user agreement.
## D-051 (2026-12-02, niccolo/codex) Shared-memory blocked posting pilot at k2/k62
User explicitly requests k62 and k2 after the online research. Honor 62 rather
than silently substituting 64; no matched saved baseline exists at 62. Build
document-only CSC posting ranges per 1024-document tile. One CUDA block owns a
query/tile, four warps process live query slots and atomically accumulate FP32
contributions into a shared 4KiB score buffer, then store dense [B,N] once.
No global score atomics or zeroing pass, pruning, quantization or query-dependent
offline plan. Same fixed algorithm/tile at both widths. Register gpu_blocked in
the existing benchmark. Preserve 1M real cached MS MARCO/FP32/highest/one corpus
block/512 queries/100 warmups; use 20 measured diagnostic batches, all-round
markers with overhead calibration. No MRL/other-backend rerun, encoding, qrels
or notebook edits. Document packing and query format conversion remain outside
scoring, matching the saved protocol; query-list matching/shared initialization,
atomics/all output writes stay inside. Independent GPU fixtures must cover
multiple tile boundaries, final partial tile, changed/signed/zero/tied inputs
and non-default stream; full-size sampled dots/four-query top10 gate timing.
One A10040GB/15m cap. After timing, attempt one separate k62 Nsight Compute
kernel capture for DRAM read/write bytes, L2 hit rate and active-warps counters;
permission/tool failures remain explicit and do not invalidate raw timing.
Profiler replay times are not benchmark latency. Save candidate-only pilot and
raw profile under results/E7/msmarco_1m_blocked_pilot and shared predictions/E7/.
## D-052 (2026-12-03, niccolo/codex) CPU-only support-group census before a prototype
User accepts starting with a CPU census using the existing frozen 65536-document
pilot indexes at k2/k64. Group by identical effective nonzero feature sets only;
weights remain per-document and are not part of the grouping key. Validate saved
index bytes/model/subset identity, row counts, canonical coordinates and every
row-to-group assignment. Count group sizes, singleton groups/documents, fractions
of documents in groups of at least 2/4/8/16/32, and support-index reuse. Preserve
empty/short rows and report actual nnz rather than assuming every row has k.
This is a subset diagnostic, not a latency result or a definitive census of 1M.
Use a temporary script in outputs/experiments/support_groups; no production
backend/config/job/notebook changes, encoding or GPU submission. Save small
results under results/E10/support_groups_census_65k and copy to shared predictions.
## D-053 (2026-12-03, niccolo/codex) Isolated full-1M k2 support-group GPU pilot
User explicitly requests testing grouping on 1M at k2. Keep the prototype under
outputs/experiments/support_groups, with no production backend/config/job/runner
or notebook changes. Reuse the frozen real MS MARCO1M FP32 pre-head caches and
released SAE, projecting k2 once; do not rerun backbone encoding or baselines.
Count exact support groups on all 1M, retain weights and original IDs per row,
and preserve a compact sparse document/query artifact for reuse. Build groups,
row permutation and work descriptors from documents only. A single Triton launch
shares each group's two live query coefficients across four document rows and
128 queries, using the existing gather tile/FP32 FMA policy. Query matching/reads,
output allocation and stores at original IDs stay inside scoring. No pruning,
quantization, cached query plan or output-order shortcut. Generic transpose of
the full query matrix remains outside timing, as in the saved scoring protocol.
One A10040GB/15m cap, 512-query batches, 100 warmups and 20 diagnostic samples,
outer CUDA/wall timers and peak VRAM; separate marked phase/calibration samples
must not contaminate headline operator timing. Check CPU group reconstruction,
GPU signed/changed/zero queries, partial groups/tiles, empty/short supports,
non-default stream, 64-row independent dots and four full-corpus rankings.
Reuse saved baselines across allocations and label the short pilot accordingly.
Save results/E10/support_groups_1m_k2 and shared predictions/E10/, large temporary
artifacts in shared predictions/E10/artifacts/support_groups_1m_k2. This tests one
grouped implementation, not every possible grouped kernel or a causal ablation.
## D-054 (2026-12-03, niccolo/codex) Five native exact-search selection paths

User authorizes one bounded A100 diagnostic before selecting the MS MARCO search
sweep implementation. Keep production modules unchanged; isolate code/job under
outputs/experiments/topk_paths and archive sources with results. Compare native
CSR SpMM document-major top10, SpMM plus timed contiguous transpose/top10,
torch.mm(dense queries, CSC documents transpose) plus row top10, native CSR
SpGEMM plus padded_row, and identical SpGEMM plus timed to_dense/top10.
Use the first 262144 documents in the frozen real MS MARCO1M manifest, all 6980
ordered queries, k2/k64, corpus blocks16384/262144, FP32/highest, batches512,
100 warmups and100 headline observations per path; rotate path order each round.
The subset is an implementation diagnostic, not Table16 reproduction or quality
evaluation. No encoding, MRL rerun, custom kernel, full1M SpGEMM or qrels run.
Reuse existing k2 sparse artifacts; project only the cached pre-head k64 subset
and save reusable sparse arrays outside timers. Corpus preparation is offline;
query-format preparation, output allocation/conversion, local top10 and global
merge are online. Outer CUDA/wall timers always bracket the complete call;
20 separate marked batches and10 paired marked/unmarked observations quantify
breakdown and overhead. Keep nested phase figures separate from unmarked means.
Verify CPU/GPU fixtures, zeros/ties/partial blocks/non-default stream, full-subset
four-query rankings and independent CPU sampled dots before timing. Record
unsupported CUDA operations/resource failures explicitly and checkpoint each
case. One A10040GB allocation capped20min; results/E7/msmarco_topk_paths and a
completed/partial shared copy under predictions/E7/. Record sources, identities,
raw observations, layout/strides, sparse density, query order and VRAM.


## D-055 (2026-12-03, niccolo/codex-side) Dense complete-search block sweep

User authorizes Qwen3-4B full-width and MRL complete exact-search timing while
native sparse selector diagnostics proceed independently. Reuse D-036/D-037's
frozen real MS MARCO1M documents and 6980 ordered dev/small queries; no encoding,
SAE, quality evaluation, duplicated corpus or sparse/custom backend run. Four
corpus blocks16384/65536/262144/1000000, full dense once per block and MRL widths
2/4/8/16/32/64 give28 cases. FP32/highest on one A10040GB, 512queries per batch,
100warmups and2000 measured calls per case, exact top10 plus global block merge.
Query-major dense scoring and existing row-wise top10 remain unchanged. Corpus
preparation/normalization/transfer are outside timing; query-format preparation,
score allocation/multiplication, local selection and merge are inside wall time.
Use existing paired marker calibration (10pairs/2% limit): phase markers on all
calls only if accepted, otherwise unmarked headline wall times and20 separate
marked profiles. Current unmarked path has no outer CUDA interval; retain this
limitation explicitly and do not conflate separate profiles with headline calls.
All28 GPU correctness/memory preflights must pass and the complete-call budget
estimate must fit before the timed grid. One A100 capped2h, unchanged production
runner and shared checkout; raw JSONs in results/E7/msmarco_1m_dense_search_sweep
and copied to shared predictions/E7/. No notebook changes in this submission.

## D-056 (2026-12-04, niccolo/codex) CSRv2 and SPLADE native complete-search sweeps

User authorizes three sweeps on D-036/D-037 real MS MARCO1M cached vectors:
CSRv2 native_spmm with timed contiguous score transpose/row top10, CSRv2
native_spgemm with padded_row, and SPLADEv3 native_spmm with the same contiguous
selector. No SPLADE sparse@sparse, custom kernel, dense/MRL rerun, encoding,
qrels evaluation or notebook edits. Six caps2/4/8/16/32/64 on queries/documents,
four corpus blocks16384/65536/262144/1M, 512queries/batch, top10, FP32/highest,
100warmups/2000timed batches give24cases per job,72 total. SPLADE keeps raw dot
products with original30522 vocabulary and no normalization; CSRv2 uses existing
L2-normalized SAE vectors. Split sparse SPLADE storage in manifest order without
densifying documents. New contiguous_topk selector charges copying to selection;
legacy dense_topk behavior and previous scoring/quality configs remain unchanged.
Native GPU fixture checks exercise zeros/ties/partial blocks/non-default stream;
existing independent sampled dot/full-corpus ranking/memory gates precede timing.
Use D-055 calibration policy: mark all batches only if measured overhead<=2%,
otherwise20 separate marked profiles. Always preserve an outer CUDA interval,
even in the unmarked fallback; use wall_ms to compare with the saved dense sweep,
whose unmarked cases lack CUDA totals. Raw phases, allocation peaks and failures
remain explicit. CSRv2 SpGEMM resource failures (including known1M/k64) are recorded,
never replaced with another backend or block size. Separate existing-wrapper jobs
permit independent progress: A10040GB,2h per SpMM sweep and3h for SpGEMM (caps,
not runtime estimates); complete-call preflight budget gates still apply. New run
names msmarco_1m_csrv2_spmm_search, msmarco_1m_csrv2_spgemm_search and
msmarco_1m_spladev3_search; normal results/E7 and shared predictions/E7 copies.

## D-057 (2026-12-04, niccolo/codex) Correct D-056 allocation budgets

Job30138177 passed all24 full-size CSRv2 SpMM preflights, then failed the
complete-call budget guard after47m56s: remaining measurement/setup estimate
6229.26s exceeded its two-hour allocation remainder. Zero2000-round cases ran;
retain that failed run and its preflights unchanged. Correct this scheduling
error within the already-authorized three sweeps: retry only failed CSRv2 SpMM
with3h and distinct run_name msmarco_1m_csrv2_spmm_search_retry; raise pending
SPLADE30138178 to3h and pending SpGEMM30138179 to4h in place. Config fallback
budgets10500/10500/14100s match these caps; wrapper deadline remains authoritative.
No data, scorer, selector, cases, timer, warmups, rounds, source or GPU changes.
The strict preflight/budget gates stay enabled. Only time limits and retry name
change; do not overwrite old failed results, repeat dense/Qwen or add new models.

D-057 submission detail: Slurm denied an owner time-limit increase for pending
30138178;30138179 update was not attempted after that rejection. Replace both
still-pending jobs using cancellation plus resubmission with the corrected
limits, retaining their run names because neither has executed. Preserve the
old pending job IDs and their cancellations in the retry submission record.

## D-058 (2026-12-05, niccolo/codex) Recover SPLADE using completed preflight proofs

CSRv2 SpMM30163186 completed24cases/48000samples in1h43m53s; SpGEMM30163192
completed23cases/46000samples in2h15m31s with the known1M/k64 cuSPARSE resource
failure. SPLADE30163189 passed24preflights but failed its remaining-budget guard
after1h04m40s (7541s estimated additional work); zero timing cases. Preserve
all three runs. Retry only SPLADE, run_name msmarco_1m_spladev3_search_retry,
4h cap/max_seconds14100. Avoid repeating its expensive parent preflight sweep:
a temporary recovery driver under outputs/experiments/splade_search_resume
checks all25 proof-file hashes, every passed case/grid/input identity, the
manifest hash, identical scientific config and every unchanged production
Python source hash, then calls the existing isolated timing workers directly.
Only run_name/max_seconds differ; workers still repeat their normal current-GPU
correctness/memory probes,100warmups/calibration/2000timings. Archive recovery
sources and copied proofs in the new result, retain schema-v2 case/summary
layout, and fail if any proof/source/protocol differs. Production runner,
selection/scoring/timers and checkpoint/data are unchanged. No completed CSRv2
case, dense/MRL, encoding, qrels or notebook rerun. Standard shared result copy.

## D-059 (2026-12-05, niccolo/codex) Selected CSRv2-linear MS MARCO1M Pareto

User authorizes six scoring/quality cases for the E5 handoff selection (seed1227,
wd0/gamma1, final128, target64->2, FP32 head2560->10240). Verify archive and
selected safe tensors/metadata/canary hashes; retain source branch1dc1c28.
Use original dense Qwen artifacts, never released LoRA vectors; same frozen
MSMARCO1M/6980queries/qrels and query-only prompt protocol as existing Pareto.
Training-cache both-side prompts apply to the eight-task MTEB reproduction; this
is a separately labeled MS MARCO transfer evaluation with common preprocessing.
One head at inference k2/4/8/16/32/64; no retraining, text encoding or other model
rerun. Native SpMM, one1M block, FP32/highest,512queries/100warmups/2000timings,
score allocation+multiply only; query formatting/SAE/normalization/top10 outside
headline scoring. Keep existing marked-every-round scoring protocol and record
paired overhead. Canonical MRR@10/nDCG@10 on every query is outside timing.
Load three portable parameters into ST SparseAutoEncoder, normalize=False input
preprocessing and L2-normalize codes for cosine; all supplied CPU and current-GPU
canaries plus sampled dots/rank/memory gates must pass. Run each k once with
inline checks, then timing and quality on the same prepared vectors; no separate
whole-grid preflight/repreparation. Four-hour A10040GB cap includes data loading,
SAE, warmup, timing and quality; checkpoint each case. Add only representation
loading/naming to existing worker and a six-case controller in performance/linear.py.
Preserve any running SPLADE source by deploying a frozen package under ~/code
outputs if needed (common.py points to the unchanged real-repo helper so paths
and git provenance remain correct). No checkpoint pickle is loaded. Results
results/E7/msmarco_1m_linear_scoring and shared predictions/E7, rankings shared
under that run; no plots/notebook changes.

## D-060 (2026-12-06, niccolo/codex) Official GPUSparse backend, implementation only

User authorizes adding the official external backend before any GPU submission.
Add third_party/GPUSparse as a new read-only submodule pinned to upstream
92bb87b36f10e78ab39c81e9db2412dbb7a3b650; never edit its sources or existing
CSRv2 submodule. Use the unchanged _fast_scatter_add_kernel through one local
adapter and the current benchmark runner/selection/timers, labeled GPUSparse
scoring kernel + PyTorch exact top-10. Build from document CSR via the upstream
document-list builder, avoiding its densifying convenience wrapper. Preserve
all query nonzeros and original row IDs; no pruning/query-dependent index.
Scoring includes allocation/zeroing and accumulation; complete search also
includes query packing, top-10 and merging. Index build/JIT warmup stay outside
query latency; record pinned revision, source hashes, build time, index bytes,
CUDA allocation peaks and calibrated markers. Preserve CSRv2 cosine and SPLADE
raw dot product, FP32/highest, existing input identities and quality references.
Prepare endpoint preflight configs (real1M/k2,k64) and six-k scoring/search
configs for CSRv2 and SPLADE, one1M block/512queries/100warmups/2000rounds;
no baseline reruns, encoding/training/quality reevaluation or notebook changes.
Keep the current pinned Python/PyTorch/Triton environment; GPU compatibility
must be established by the future preflight and cannot be inferred from CPU
tests. This turn implements and tests locally only; no sync or job submission.

## D-061 (2026-12-06, niccolo/codex) Original mixed 1M corpus and merged encoding preparation

User authorizes implementation and CPU construction of the corpus using the
unchanged build_corpus_1m.py attachment (SHA256 bab6aa7bc0f07c9a36e2b027e394c3442c10123d3d1d2f200d09e0d39b5aec2c),
size1M/seed42, all11 sources and original proportional quotas/dedup/shuffle.
Keep it in performance/csrv2_corpus beside the unchanged sparse kernel; record
source provenance and downloaded-file hashes. A small external adapter writes
the existing four-field manifest without resampling/text changes and checks
counts/quotas/global distinctness/order. Store source/inputs/embeddings separately
under shared predictions/E7/artifacts/paper_1m. Existing MS MARCO data/results
remain untouched. Dataset revisions are unpinned in the attachment: record and
check source revisions across the build, freeze final bytes, and claim recipe
reconstruction rather than identical historical IDs.
Prepare existing encoding/reproduce/benchmark entry points and three configs:
FP32/Qwen4B/left padding/512token cap/batch8, k2 SAE during encoding, source-task
upstream prompts on both roles, manifest-order encoding, checked LoRA merge
before warmup/timing. These encoding settings are explicit assumptions; the
attachment does not specify the original encoding call. Record merge/order in
artifact identity; legacy configs retain behavior. Search uses one1M block,
512queries/100warmups/2000rounds, scoring only, k2/4/8/16/64; original kernel
internal timing and excluded preparation remain separately identified, native
scorers are separate cases. No qrels/quality claims on the mixed collection.
This authorization covers CPU data preparation only: no GPU encoding/preflight
or search submission. Future GPU preflight must check mixed per-row prompts,
merged/unmerged equivalence, token-limit memory, markers, and resume before the
expensive run; measure total pipeline elapsed independently of inference.

## D-061 (2026-12-06, niccolo/codex) Authorized GPUSparse integration preflight

User authorizes re-review/testing, then submission of only D-060's integration
checks if those pass. Reuse real cached MS MARCO1M/6980queries, CSRv2 and
SPLADEv3, k2/k64, one1M block, FP32/highest and512queries, unchanged official
kernel/default128 and existing exact top10/markers. Submit one A10040GB allocation
for up to40minutes; sequentially invoke the existing job wrapper with each
endpoint config and --preflight-only, stopping on failure. This runs fixtures,
JIT width warmup, independent dots/ranking checks, three warmed complete-call
probes and ten paired marker checks per case; never the2000-round sweep or
the100-round production warmup. No encoding/training/quality/baseline/notebook
reruns. Preserve existing ~/code checkout, helper/env differences and current
results; back up replaced owned files, verify local/remote source/config/lock
identities and pinned upstream bytes. Run local/Linux CPU regression checks
and bounded sm80 offline Triton compilation before submitting. Maintain
results/E7/*_gpusparse_check_preflight and shared predictions/E7 copies, logs
outputs/slurm and a submission record. GPU correctness/memory remain unverified
until the allocation runs; successful CPU checks cannot establish GPU health.

## D-062 (2026-12-06, niccolo/codex) Query-only mixed-corpus encoding pilot

User authorizes code/config alignment and a bounded GPU pilot only. Supersede
the corpus D-061 prompt assumption: use source-task instructions on queries,
no document instruction, matching the prior MS MARCO role policy. Keep base
and adapter revisions, FP32/highest, left padding,512token cap,batch8,SAEk2,
manifest order and checked pre-timing LoRA merge. Change all three paper configs
together; preserve the frozen corpus and existing MS MARCO artifacts. Submit
one A10040GB allocation capped at30min: existing encoding --preflight-only,
then the small uninterrupted/interrupted/resumed real-checkpoint guard, keeping
its tiny arrays in the separate _resume_check directory. Hash-check reviewed
sources/configs before model loading. Record correctness, merge counts, phase
markers/calibration, peaks and elapsed time. No full1M encoding, search, training
or notebook work is authorized in this step. The two older D-061 entries are
distinguished by their headings (corpus preparation vs GPUSparse preflight).

## D-063 (2026-12-06, niccolo/codex) Full official GPUSparse timing sweeps

After successful integration30270931, user authorizes the prepared full sweeps.
Use the same GPU-tested frozen runtime and official source92bb87b, current real
MSMARCO1M/6980queries (not the new mixed-paper corpus), one1M block, FP32/highest,
512queries, k2/4/8/16/32/64,100warmups/2000timings and exact top10. Run CSRv2 and
SPLADE scoring-only and complete search as four existing configs,24cases/48000
headline observations total, sequentially in one A10040GB allocation capped4h.
Endpoint integration measured setup125-282s/case and complete probes15-90ms;
repeated parent preflights and timing-worker preparation make a multi-hour cap
appropriate. Keep the existing six-case parent preflight/budget gate per config,
worker correctness/memory gates, all planned JIT-width warmups and calibrated
markers/fallback20separate profiles. No kernel, timing, selector, normalization
or scientific-config changes; scoring includes zeroing/accumulation, search
also packing/top10/merge. Do not rerun MRL/Qwen/linear, encoding/training/quality,
or edit notebooks. Existing config max_seconds14100 is subordinate to the shared
Slurm end-time deadline. Preserve each completed config JSON and copy all partial
or completed result directories to shared predictions/E7 on exit. Archive guarded
source/config/runtime/submission receipts home/shared/local. Existing baseline
comparisons remain across allocations; a narrow win is provisional.

## D-064 (2026-12-06, niccolo/codex) Concurrent original-corpus encoding

User authorizes two full encoding jobs after successful pilot30276084: one base
Qwen (also all MRL widths), one CSRv2 with checked merged LoRA, each one A10040GB
and72h ceiling, concurrent subject to queue availability. Keep frozen original
1M documents/47235queries, revisions, FP32/highest, batch8/512tokens, query-only
source instructions, manifest order, SAEk2, calibrated markers and startup
save/resume guard unchanged. Each job owns a distinct artifact/result directory;
never concurrently write the combined root. Freeze reviewed runtime and verify
source/config identities before loading. A dependent CPU-only finalizer runs
only after both succeed: verify completed artifacts/settings/checksums/order,
link the four existing arrays and combine metadata/journals for the unchanged
search configs, preserving per-model provenance and elapsed times. No extra
encoding, training, search, quality, notebook or MS MARCO reruns. Record each
job and dependent finalizer, copy small results to shared predictions/E7.

## D-065 (2026-12-07, niccolo/codex) FlashRetrieve whole-corpus integration

User authorizes an unchanged official FlashRetrieve backend and bounded GPU
integration test before any full k sweep. Pin09c57db via isolated optional
dependency, verify upstream source hashes, leave project dependencies/native
runners/third_party and ongoing mixed-corpus encoding untouched. Use real cached
MSMARCO1M/6980queries, released CSRv2 SAE/L2/top-k features, one whole GPU index,
512queries, native bm/default internal tiles/pruning, exact top10 and no host
postings. Pilot only k2/k64,100warmups/20measurements,10paired marker checks,
20separate profiles if >2% marker overhead; oneA10040GB/max1h. No encoding,
training, baseline/quality/notebook reruns or full six-k timing sweep.
Full-search timer includes native online query mapping/packing/transfers/
pruning/scoring/top10/CPU collection and zero fillers, excludes document-only
index construction and vector preparation. Use events on the actual upstream
stream; no invented independent scoring/selection phases. Official document
storage isFP16 withFP32 queries/accumulation: validate exactness on rounded
weights and separately measure deviation from originalFP32, requiring future
quality evaluation before Pareto reuse. Reject query width>256/negative weights/
host fallback, preserve original row IDs through internal reordering, verify
full/partial tiles/zeros/ties and four real full-1M rankings. Indexes on shared
scratch, results/E10 plus sharedpredictions/E10, frozen runtime/hash guards and
per-case failure receipts. Details: docs/reproduction/flashretrieve.md.

## D-066 (2026-12-07, niccolo/codex) Complete missing full-search Pareto points

User authorizes two separate A10040GB jobs: six CSRv2-linear k2/4/8/16/32/64
cases and one unpruned SPLADEv3 case. Reuse original realMSMARCO1M/6980queries,
canonical checkpoints/FP32 representations, one1M block/B512/100warmups/
2000measurements/exacttop10. Same nativeSpMM + contiguous_topk path as the
existing releasedCSRv2/SPLADE full-search sweep; include online query formatting,
scoring, dense score transpose/copy, selection and merge in total wall/CUDA.
Preserve calibrated phase markers (<=2% or20 separate profiles), correctness,
VRAM, parent preflight and budget guards. Only relax linear validation to allow
search, and allow ks=[] exclusively for explicitly unpruned SPLADE so the six
already measured caps are not repeated. Keep source/head canaries/score and
ranking checks. Do not change timers or scorers; no encoding/training/quality,
MRL/Qwen/releasedCSRv2/SPLADE capped runs or notebook changes. Quality will be
joined later from the unchanged canonical scoring results, not recomputed.
Freeze reviewed sources/configs in existing~/code and guard hashes before run.
Reserve90min linear and30min SPLADE (caps, not predicted consumption); expected
combined execution roughly1GPU-hour including preflights/setup. Save new distinct
results/E7/msmarco_1m_linear_search and msmarco_1m_spladev3_full_search, shared
copies under scur0933 predictions/E7, logs outputs/slurm. No changes to running
original-corpus encoding jobs or pending FlashRetrieve pilot.

## D-067 (2026-12-08, niccolo/codex) Recover single SPLADE Full timing case

Complete D-066's authorized unpruned-only full-search case after30340722's
30-minute budget guard failure. Setup took804.66s and the conservative remaining
estimate1244.77s did not fit. Reserve oneA10040GB for60min, same frozen MS MARCO1M,
6980queries/FP32/nativeSpMM+contiguous_topk/B512/100warmups/2000timings and markers.
Reuse the passed parent preflight only after verifying summary/probe hashes,
all frozen worker sources, unchanged scientific config and single k=None grid;
change only run_name and max_seconds. Use the already-tested temporary recovery
controller from D-058 adapted to one case, not a new production runner. The
unchanged timing worker still performs fresh GPU fixtures/dots/full1M ranking,
memory probes and marker calibration before timing. Preserve failed receipts;
new results/E7/msmarco_1m_spladev3_full_search_retry and shared predictions/E7
copy. No encoding/quality/linear/other-cap reruns or altered scoring/selection.

## D-067 (2026-12-08, niccolo/codex) Comparable FlashRetrieve device-result timing and full sweep

User authorizes fixing the comparison boundary, thorough checks and the full
six-k CSRv2 sweep now. Keep unchanged pinned FlashRetrieve09c57db nativebm,
realMSMARCO1M/6980queries/releasedSAE/L2/FP16document storage, one whole GPU
index/no host spill,512queries/100warmups/2000measurements, k2/4/8/16/32/64.
Expose the native staged API without altering upstream kernels: CPU query
vocabulary mapping/packing before the device-search timer; actual native
launch plus exact top10 and GPU zero-fill inside; bulk CPU collection after.
Return GPU-resident scores/IDs at the device-search boundary, like the saved
native complete-search baselines. Retain all preparation/collection and total
wall durations in the same execution; no subtraction to manufacture GPU time.
Record CUDA events directly around native launch and GPU completion work on
its actual stream, before waiting/CPU collection; use calibrated markers or
20 separate profiles. Native graph transfers remain charged. Preparation may
format queries only, never cache document matches/scores/bounds. Preserve old
end-to-end pilot results with their original boundary/FP16 qualifications.
Use a zero-copy checked CUDA-array-interface alias of native output; fail if
GPU output is unavailable or aliasing changes. Finish short native positive
rankings with distinct zero-score IDs on GPU inside the timer. Verify zeros,
ties, reordered/partial tiles, changed queries, all six widths and137terms,
public-vs-staged parity, independent full1M ranking and512-query selected dots.
Gate each timed case on correctness and warmed resource checks, JSON-save
both calibration branches, retain raw observations/source/config identities.
Save first-seen rankings from the already collected timing outputs for later
FP16 relevance evaluation, with no additional GPU search/quality pass. One
A10040GB allocation capped2h, frozen reviewed runtime from existing~/code;
no MRL/Qwen/PyTorch reruns, encoding/training/thirdparty/notebook edits. Results
under results/E10/msmarco_1m_csrv2_flashretrieve_sweep and sharedpredictions/E10.

## D-068 (2026-12-09, niccolo/codex) Resume original-corpus encoding after time limits

Continue the authorized full encoding after30279354/30279355 reached72h.
Reuse the exact121-hash frozen runtime, per-model configs/artifact directories,
A10040GB/18CPU, FP32/highest, batch8/512tokens, source-query-only prompts,
merged LoRA, SAEk2, manifest order, calibrated markers and per-batch persistence.
No code/config/timer/save-frequency changes. Submit independent36h continuations;
production resume validates input/protocol/manifest and committed vector checksums
before remaining inference, retains existing journal observations exactly once,
and recomputes only uncommitted output. Source and checkpoint structural checks
must pass before submission. Record original timeout accounting separately from
closed pipeline sessions, since SIGKILL cannot close a session. Original CPU
finalizer30279356 was cancelled after dependencies failed; submit a replacement
CPU-only20min finalizer afterok both continuations. No training/search/quality/
notebook/other-model reruns. Submission and parent checkpoint/timing receipts
are local/home/shared under results/E7/paper_1m_encoding_resume_20261209/.

## D-069 (2026-12-10, niccolo/codex) Original-corpus scoring sweeps after encoding

User authorizes two queued GPU jobs after successful CPU artifact join30458106.
Reuse the two existing paper scoring configs: oneA10040GB/max4h each, exactly1M
original-builder documents/47235queries, FP32/highest, one full corpus block,
512query batches/100warmups/2000observations, k2/4/8/16/64, scoring only/no top10.
JobA reproduction has11cases (full2560Qwen,5MRL,5originalCSRv2kernel); record
kernel internal score and full operator including query-dependent matching
preparation from the same calls, not duplicate runs. JobB native benchmark has
10cases (5SpMM with contiguous dense query operand,5SpGEMM), explicit resource
failures retained without changing block size or scorer. All representation,
normalization, SAE and operand-format preparation outside scoring timer;
original kernel internal query-dependent work remains included in full operator.
Existing all-round CUDA markers, calibration records, wall samples, correctness,
memory and parent budget gates retained; no runner/config/kernel/timer changes.
Freeze runtime/configs and guard source/upstream/env identities before loading;
separate worker processes isolate the original global sparse override. Save
small results per run under results/E7 and shared predictions/E7, logs outputs/
slurm; submission local/home/shared. Corpus-construction reproduction uses the
released Qwen-based models, not the paper4096-wide model. No encoding/training,
quality, top10 sweep, MS MARCO rerun or notebook work. Dependencies ensure jobs
cannot start on incomplete embeddings; failed join blocks both automatically.

## D-070 (2026-12-11, niccolo/codex) Remove obsolete performance paths

User approves cleanup plan: retain only MS MARCO and original-corpus report
notebooks; remove repeated-corpus runner/configs/builder, discarded custom
scorers and one-off diagnostic runners. Keep native scorers, original kernel,
gpu_blocked, GPUSparse, FlashRetrieve, Seismic, linear/SPLADE, shared posting/
query helpers and correctness/resume checks. Preserve original source bytes,
all saved artifacts/results/frozen runtimes and E0-E6/E9 teammate workflows.
Keep historical references in ledger/history and Git checkpoint632b7bf rather
than an archive code tree. Group active configs by paper/msmarco/extensions,
retain successful run names and exact scientific settings when moving them;
remove superseded recovery configs/wrappers and update live docs/tests/job
references. No timing/kernel arithmetic changes, GPU jobs, encoding or remote
checkout mutation. Validate CPU suite, config graphs/CLI and both notebooks
against saved measurements. Three local commits cover duplication/notebooks,
backend diagnostics and configuration/documentation cleanup.

## D-071 (2026-12-14, niccolo/codex) Prepare missing SPLADE evaluations

User requests code/config/job checks before reviewing configurations; no GPU
submission yet. Exclude our custom scorer. Reuse complete lexical SPLADEv3
artifacts for pinned FlashRetrieve full top10 at sixcaps2/4/8/16/32/64,
one1M index,B512/100warmups/2000rounds; retain FP16 document storage and actual
saved-ranking CPU relevance, existing native-stream markers and both device/
whole-call walls. Separately evaluate Samuele's existing E11 linear_splade
trial2 best128 on cached original Qwen2560 using existing CSRv2-linear SpMM
scoring-only protocol/allquery canonical quality, one1M block/sixcaps. Head
log1p(ReLU)/TopK/raw dot/no output norm; not lexical SPLADEv3 or identical
training objective to CSRv2-linear. Pin archive/portable/original hashes from
published branch1dc1c28; safe tensor/canary loading without pickle/extraction.
No new encoding/training/custom kernels/baseline reruns. CPU checks before
review; remote artifacts/real-head canaries/environment still need checking.
Small results shared under E10/E7 respectively, logs outputs/slurm.

## D-072 (2026-12-14, niccolo/codex) Submit seven missing full-search sweeps

User authorizes implementation and submission of the reviewed seven-job plan.
Four native jobs: SPLADE-linear SpMM, plus CSRv2-linear/SPLADE-linear/SPLADEv3
SpGEMM. Three FlashRetrieve jobs: CSRv2-linear/SPLADE-linear/SPLADEv3. No custom
scorer or already-completed baselines. All42cases use the same real1M manifest,
6980query order, k2/4/8/16/32/64, B512/100warmups/2000timed batches, exact top10,
one full corpus block/index, A10040GB. Native FP32/highest complete search includes
query formatting/top10/layout conversion; SpMM contiguous_topk and SpGEMM
padded_row fixed across caps. Preserve cosine for CSRv2-linear and raw dot for
both SPLADE representations. Only new SPLADE-linear SpMM computes canonical
allquery quality (untimed); other native jobs reference existing/same-head FP32
quality. Flash uses pinned unmodified engine with FP16 documents/FP32queries
and actual saved-ranking relevance, preserving GPU-ready and whole-call clocks.
Same10pair/2%marker gate/allround-if-accepted/20profile fallback; native phase
timings and Flash coupled interval retained. New SPLADE-linear search config
supersedes unexecuted scoring-only config, avoiding redundant sweep. No train/
encoding. Native90min and Flash60min allocation ceilings; complete-call budget
and GPU correctness/memory gates before loops, explicit resource failures without
changing scorer/partitioning. Freeze sources/configs in existing ~/code/outputs,
guard hashes and optional environment, preserve mutable remote changes with
backup; queued jobs use exported runtime, not later edits. Results E7/E10 and
matching shared predictions, logs outputs/slurm, submission receipt references
all seven jobs. Existing completed linear full-search59m29 motivates90min ceiling.

## D-073 (2026-12-14, niccolo/codex) Integrate verified complete-search results

User authorizes notebook integration of D-072 results. Verify all42cases/84000
raw batches, source/data/query-order identities and home/shared/local hashes;
independently recompute actual relevance for167520saved query rankings. Add
new results only to complete-search views of msmarco_scoring.ipynb. Dedicated
scoring31points and encoding sources unchanged; paper_reproduction stays separate.
Keep GPUSparse exploratory panels, final released-model panels SpMM/SpGEMM/
FlashRetrieve, and replace matched-training placeholder with Frozen Qwen
linear-head comparison (objectives/selection differ). Explicit FP16/GPU-ready
Flash scope, whole-call diagnostics and actual FP16 quality; native canonical
FP32 quality. Old releasedCSRv2 SpGEMM64 failure stays marked. Compact tables
show throughput and MRR, no extracted phases as standalone scoring benchmarks.
Backup remote notebook and sync executed version. Separate CPU plotting env
outputs/notebooks/.venv/kernelcsrv2-notebooks on Snellius, pinned matplotlib3.10.3/
pandas2.3.0/numpy2.2.6/IPython9.4.0/ipykernel6.30.1; model envs, pyproject/lock
and GPU measurement code intact. Executed locally and on Snellius CPU.
## D-007 (2026-11-04, Samu / codex) Shared query-held-out training and evaluation
User authorized following the missing-train fallback while evaluating only actual held-out queries.
Preserve official train/dev/test; for the five test-only tasks split sorted query IDs 80/20 with
NumPy RandomState(seed=42), rounding the held-out count up. All judgments for a query stay together.
LoRA and SAE preparation must consume the same frozen manifest; never add held-out query texts or
labels back as singleton training examples. Optional validation comes only from the training pool;
default fraction is 0 (keep the requested 80/20), while existing dev splits remain validation.
Search the full corpus and compare all methods on identical manifest test queries. Full-corpus
unlabeled exposure is transductive; query-disjointness does not guarantee distinct document/text content.
This fixes the released recipe's full-test reuse and intentionally replaces its inconsistent row/query
splits with one deterministic query partition. Held-out scores are a separate protocol, not directly
comparable to paper Table 3 averages. D-006's full-test released-checkpoint reference remains separate;
its training overlap stays unknown even when rescored on our held-out subset. Pin MTEB 1.38.39 dataset
revisions and verify qrel hashes in our loader; upstream remains read-only. Details and commands:
docs/reproduction/splits.md; manifest: results/E3/split_manifest.json. Status: active.

## D-008 (2026-11-05, Samu / codex) Complete the existing dense fp32 query cache
User authorized encoding the missing official train/validation queries for NFCorpus, FiQA2018 and
SciFact. Match the populated E1 cache: pinned Qwen3-Embedding-4B revision 5cf2132, fp32 inference,
left padding, max length 512, batch 16 and upstream task instructions on queries. Query prompts are
identical for E1 both/query modes; encode once, preserve ordered IDs and D-007 manifest provenance.
This completes data extraction for the existing fp32 protocol; it does not settle the broader
D-004/D-005 sensitivity comparisons or authorize training. Status: active.

## D-009 (2026-11-05, Samu / codex) E3 indexed training pool and many-to-many supervision
Complete the user-authorized dataset builder using D-007 query partitions and the existing D-008
dense fp32 cache. The reconstruction pool contains each selected query once and every corpus document
once per task (explicitly transductive). Validation/test queries are absent from the training view;
only training qrels create its supervision. Preserve original grades, with grade > 0 defining positive
query-group membership. A document keeps all its positive query groups; do not overwrite one scalar
label or merge groups transitively. Collation marks distinct items sharing a positive query group;
unjudged/zero-grade relations create no positive membership. Group IDs include the task namespace.
Match the actual MTEB 1.38.39 corpus order (descending string IDs, 50000-row chunks), despite its
misleading length-sort log message. Verify pinned text/model/prompt cache keys and array checksums
before reuse. Epoch sampling and SAE loss implementation remain E4/E5 work. Status: active.

## D-010 (2026-11-10, codex) Preserve queries whose judged documents are absent
The pinned ArguAna corpus is missing the positive documents for five D-007 training queries.
Keep their original judgments and query embeddings in the indexed dataset, and explicitly audit the
missing document IDs. They remain reconstruction examples but have no available supervised positives;
do not fabricate vectors, silently delete judgments, or change the frozen query split. Positive-pair
iteration only emits documents present in the corpus. These queries have empty collator memberships.
The source-coverage check found no such gaps in the other seven tasks or held-out/validation splits.
This refines D-009's handling of incomplete source data; final counts are recorded in the E3 audit.
Status: active.

## D-011 (2026-11-10, Samu / codex) Reuse verified upstream SAE components; distinguish paper from code
User requests CSRv2-linear on frozen original Qwen vectors and maximal upstream reuse after verifying
paper agreement. Import the pinned upstream CSR class and k scheduler directly. Keep its initialization,
tied weights, biases, preprocessing/forward/decoder methods, mean-MSE convention and Adam epsilon.
Repair TopK locally: preserve preactivations, support auxk=0, count dead-feature inactivity once per
target-k training pass and never during inference (threshold 30 and activity cutoff 1e-5 remain upstream).
For the paper-equation core, implement Eq. 7's dot-product log-sum-positive ratio using D-009 memberships,
without upstream's cosine/temperature-0.2 transform or duplicated self-positive views; use ordinary
auxiliary residual MSE without upstream's variance normalization. Preserve a detached reconstruction
target for auxiliary gradients; remove decoder bias from the auxiliary prediction. Unpaired anchors
contribute zero, averaging over the entire batch; reject batches with no positive pair and duplicate item
keys. Other distinct in-batch items act as negatives, not verified nonrelevant documents. These explicit
choices address underspecified edge cases; they are not proof of the authors' historical implementation.
This single-process core changes released-code behavior where it disagrees with the printed recipe;
do not report it as an unchanged upstream run. No LoRA, full-run sampler, epoch budget or highest-k
workaround is selected by this decision; CPU checks use a small head only for correctness. D-003 remains
open for the full-run recipe. Audit and executable checks: docs/reproduction/sae_audit.md. Status: active.

## D-012 (2026-11-10, codex) Enforce reconstruction-only exclusion from contrastive candidates
Second review found that D-011's zero contribution for an unpaired anchor did not prevent gradients
through that item as another anchor's negative. This contradicted D-010's reconstruction-only promise.
Require E3 per-item query-group memberships in supervised batches; items with empty membership are
excluded from both contrastive anchors and candidates, including the five missing-positive ArguAna
queries and unlabeled corpus documents. They still contribute to reconstruction and auxiliary losses.
Other labeled items without an in-batch positive can remain negatives; the contrastive sum is still
divided by the full batch size under D-011. This supersedes only D-011's treatment of empty-membership
items as negatives. This is our explicit incomplete-label convention, not an author-verified recipe.
Regression, finite-difference, independent objective-gradient, dead-feature lifecycle and evaluation
parity checks accompany the repair. Status: active.

## D-013 (2026-11-10, Samu / codex) Pair-frequency sampler and bounded GPU pilots
User authorized finalizing sampling and running a small GPU pilot. Each available positive training
qrel contributes one query and one document appearance; every remaining selected query/corpus item
appears once. Only D-007 training judgments with grade > 0 count; D-010/D-012 remain in force.
Keep pair units together and identities distinct within a batch. Pack frequent IDs first into the
least-filled compatible batches, then fill slots with singletons; seed tie/unit/batch ordering with
1227 and epoch. Preserve every appearance, including residual batches, and audit exact frequencies.
This intentionally changes upstream's row-wise shuffle and its use of all-split/zero-grade judgments;
it preserves corrected per-pair epoch frequency rather than uniformly sampling the E3 index.
No task balancing or replacement sampling is added. Empty-positive batches, if any, use reconstruction
and auxiliary losses only and are explicitly counted, never dropped or assigned synthetic labels.
Pilot two separate targets k=2 and 16, each 256 steps, with identical initialization and batch order;
Qwen dimensions 2560/10240, batch 256, Adam lr 2e-5/wd 1e-4/eps 6.25e-10, auxk 1024, beta .1/gamma 1.
Use original cached fp32 Qwen vectors, one A100, no AMP/TF32 or LoRA. Compress 64-to-target annealing
into 70% of pilot steps to exercise the entire schedule; this is not the full paper schedule or an
accuracy result. Check finite gradients, reconstruction-only exclusion, saved inference at all five
evaluation k values, and exact next-step optimizer-resume parity. Artifacts stay on scratch, small
metrics in results/E5. Full epoch budget and highest-k training policy remain open. Status: active.

## D-014 (2026-11-11, Samu / codex) One full CSRv2-linear head, annealed 64 to 2
User explicitly selected one linear model trained from k=64 to k=2, without backbone fine-tuning.
Train a fresh SAE on the original frozen Qwen3-Embedding-4B fp32 cache; do not resume the compressed
pilot schedule or load LoRA. Use the printed Qwen SAE budget of 128 epochs and batch size 256,
retaining D-013's lr/weight decay/auxk/beta/gamma, D-007 through D-012's data/loss corrections and
pair-frequency sampler. This supersedes D-003's script-default fallback for E5: there is no evidence
that the printed epoch and batch values were swapped, and backbone trainer_state cannot settle SAE
training epochs. Audit all 128 deterministic epoch plans, sum their actual batch counts, then use the
original global-step annealing formula reaching k=2 at 70% of that budget and holding it thereafter.
Evaluate the same final head at k={2,4,16,64,2560} later; no per-k retraining or held-out checkpoint
selection. This is the user's chosen single-head reproduction protocol, not a verified mapping of
the authors' Table 3 rows to checkpoints. Retain upstream imports and documented D-011 repairs.
Use one A100, fp32 without AMP/TF32; reserve 24 hours (a limit, not a runtime prediction), checkpoint
at epoch ends, every 1000 steps or 600 seconds, and before graceful time-limit exit. Save optimizer,
RNG, exact sampler cursor and source/data identities for strict resume; final checkpoint is selected
by fixed budget. Pilot timings were confounded and do not establish full-run throughput. Status: active.

## D-015 (2026-11-11, Samu / codex) Measured runtime plus 25%, replacing the 24-hour reservation
User explicitly rejected D-014's 24-hour limit and requested a good estimate plus 25%. No full job
had been submitted. Calibrate with the first two actual epochs of the 128-epoch schedule (20-minute
bounded timing allocation), retaining that checkpoint for continuation. Estimate remaining steps
from complete second-epoch walltime, including data access/packing/checkpointing; add measured
startup and first-epoch excess to account for a cold continuation node. Use near-initial k throughput
as a conservative proxy, not a claimed exact prediction at later k. Multiply the estimated remaining
runtime by 1.25 and round up to a minute. On successful calibration, automatically submit exactly one
source-guarded continuation with that limit and the saved optimizer/sampler cursor. Scientific recipe
and fixed final checkpoint selection remain D-014; only the reservation plan changes. Status: active.

## D-016 (2026-11-11, Samu / codex) Direct full training with user-selected six-hour limit
User rejected another timing allocation because queue turnaround is slow, then explicitly requested
six hours and immediate scheduling. Cancel pending calibration 29105826 (zero runtime) and submit
E5_linear_full.job directly, fresh, with 06:00:00; no calibration dependency or extra smoke. This
supersedes D-015's two-stage launch and D-014's 24-hour reservation. Existing pilot job 29072175 took
487 seconds overall; each head saw 256x256=65536 row appearances, with training-loop times 427.78s
and 11.58s. Extrapolating the slower rate over one 1902-batch epoch and the warm rate over 127 epochs,
plus 300s overhead, gives approximately four hours; this assumes transient first-use/data-access
costs and is not a validated throughput model. User's six-hour choice overrides the earlier exact
25% margin request. Scientific recipe, 128-epoch schedule, frozen Qwen cache and checkpointing are
unchanged. Status: active.

## D-017 (2026-11-12, codex) Pass batch-launch identity through positional arguments
Full job 29105891 failed before Python because TRAIN_COMMIT was absent in the batch environment.
Pass the reviewed commit, scratch output path and fresh/resume flag as explicit sbatch script
arguments; assign/export them after module initialization, and explicitly use --export=ALL for
sbatch and srun. Remove the unused mandatory TRAIN_TIME_LIMIT environment check: SLURM's time
argument controls the reservation. Locally verify the real batch script with TRAIN_* absent before
resubmission. This changes launch plumbing only; D-016's six hours and scientific recipe remain.
Status: active.

## D-018 (2026-11-12, Samu / codex) Additional H100 linear run with batch-size cap 512
User requested an additional H100 run and a larger batch. Keep A100 job 29175659 intact; use a
separate worktree, config, branch and output directory so additions cannot trip its queued source
guard. On gpu_h100 request one GPU, 16 CPUs and the same six-hour limit; raise batch-size cap from
256 to 512. Preserve pair frequencies and distinct IDs: a frequently repeated item requires at
least 1363 batches per epoch, so the actual average cannot reach 512 without changing sampling.
Audit the actual batch distribution and global schedule. Retain 128 epochs, original frozen Qwen
fp32 vectors, k64-to-2 annealing, lr 2e-5 and all other loss/optimizer settings; no AMP/TF32 or LoRA.
This is a separate batch-size experiment, since the contrastive candidate set and optimizer-step
count change. No additional GPU smoke/calibration job. Use D-017 explicit launch arguments and
local empty-environment launch validation. Status: active.

## D-019 (2026-11-12, Samu / codex) Stage verified embedding shards on node-local NVMe
User authorized SURF's --constraint=scratch-node fix. H100 job requests this constraint and requires
TMPDIR under /scratch-node on a non-GPFS filesystem. Copy each referenced embedding shard once into
that job-local directory, verify its original SHA256/shape/dtype, and mmap the local copy. Keep the
original index, data/manifest identities, sample selection, labels, sampler and optimizer unchanged;
keep checkpoints and schedules on shared scratch because node-local storage is deleted at job end.
Gracefully signal current trainer to checkpoint and exit, then resume the saved state in a new
six-hour H100 allocation with staging. Preserve original checkpoint/schedule backups. Because source
hashes change, explicitly migrate their identity only after checking unchanged non-main training
AST and every other previously hashed file; verify all tensor/optimizer/RNG/cursor contents bitwise.
Do not bypass normal strict resume checks or modify third_party. Source: SURF Snellius filesystems,
https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/85295828/Snellius%2Bfilesystems . Status: active.

## D-020 (2026-11-13, Samu / codex) Paired full-test and protected E5 evaluation
User requested both evaluations of the completed D-018 H100 linear head. Freeze checkpoint SHA256
 a1299d9b0760e75d265ccf6c5e4265743918cca31d8333b58b64910d0057efe3 and evaluate k=2,4,16,64,2560.
Compute full-test rankings once per task/k, then score both original full test and D-007 test queries:
20% held-out for the five fallback tasks; unchanged official test for NFCorpus, FiQA2018 and SciFact.
Keep the full pinned corpus in both. Full-test results include training-query overlap in fallback
tasks and are an authors-scope diagnostic, not an unbiased generalization result or an assertion
of exact paper reproduction. Primary generalization results use the protected query set. Reuse
MTEB 1.38.39 exact search, task-specific identical-ID exclusions and pytrec_eval graded nDCG@10;
preserve original judgments, including absent corpus documents. Report unrounded task means and
8-task macro means x100, retaining MTEB-rounded equivalents. Use the original frozen fp32 Qwen
cache, verified against pinned texts, query/document order and the training corpus fingerprints;
no backbone inference, training or checkpoint selection. Stage verified caches on node-local NVMe.
Save rankings and per-query metrics on scratch, and small provenance/summary files under results/E5.
Use one H100 allocation with a one-hour cap for the 40 cached retrieval runs; no GPU smoke job.
Status: active.

## D-021 (2026-11-15, codex) Qualify D-011 after E5 feature-collapse audit
The completed D-014/D-018 run is a failed literal-equation variant, not a validated reproduction of
the released author's training recipe. Withdraw the interpretation of cosine/temperature and
auxiliary variance normalization as established upstream defects: the printed equations omit details,
while both released text and image trainers deliberately implement these operations. D-011 also
removed duplicated self-positive views; D-012/D-013 changed singleton supervision and sampling.
These are material objective choices, distinct from proven label-key, split leakage and mutation bugs.
The final checkpoint has only 22/10240 features active in its last 30 training batches; same-cache
NFCorpus validation drops from dense 37.88 to head 4.60 at k2 and 10.77 at k2560. Inference parity is
exact and collapse was already evident at step309 before storage migration. Do not treat finite
loss/gradient and checkpoint parity checks as evidence of representation quality or paper fidelity.
Keep historical artifacts and production training code unchanged. A proposed future implementation-
faithful variant should preserve released loss semantics, prove numerical/gradient parity, document
necessary label/split repairs, and use fixed validation plus feature/reconstruction diagnostics;
this audit does not launch or select that experiment. See results/E5/post_result_audit/findings.json.
Status: active; supersedes only D-011's qualification of these normalization choices as defects.

## D-022 (2026-11-15, Samu / codex) New author-loss H100 run after collapse audit
User authorized a new training run with the D-021 corrections. Start a fresh shared linear head from
seed1227 on the same frozen original Qwen3-4B fp32 cache and D-007 manifest; do not resume or overwrite
the collapsed checkpoint. Retain 128 epochs, k64-to-2 over 70% of actual steps, lr2e-5/wd1e-4,
auxk1024/beta0.1/gamma1, no LoRA/AMP/TF32, and the user-requested H100 batch512 and six-hour limit.
Batch512 remains a deviation from the printed batch256 reference.
Use a separately named author objective: normalized sparse vectors, temperature0.2, two deterministic
views with self-positive identity, original positive/negative sum-and-log reduction, and the actual
upstream variance-normalized auxiliary MSE with its pre-bias/stop-gradient behavior. Extend scalar
label equality only to direct shared query-group membership and repeated item identity; do not merge
groups transitively. Unlabeled items, including the five missing-document ArguAna queries, receive
self-view instance discrimination but no fabricated external positives. This supersedes D-012's
reconstruction-only rule for this run only; historical paper-equation code/results remain unchanged.
Restore row-wise shuffling of the same D-013 pair-frequency population; allow repeated item IDs
within batches and count them correctly. No pair packing or forced in-batch qrel mate. Keep the frozen
query split, full corpus pool and multi-membership label repair as explicit deviations from upstream.
Reuse upstream initialization, architecture, scheduler, optimizer epsilon and normalized_mse. Count
activity on all three k/4k/k training forwards, as released; keep TopK nonmutating and pure inference.
Handle exactly zero residual variance before division to prevent the upstream nan-gradient corner.
Validate loss values, parameter gradients and activity counters against actual author functions on
scalar-label batches, plus singleton/duplicate/multi-membership cases and exact resume tests.
Record fixed native NFCorpus validation retrieval and training-probe feature/reconstruction diagnostics
at initialization and each epoch; no test-based tuning or checkpoint selection, final budget unchanged.
Warnings expose low feature diversity or reconstruction >10x zero baseline; finite-gradient guards
remain fatal. CPU-only preflight verifies data, all epoch schedules and initial numeric/validation
behavior. Submit the real job directly with scratch-node NVMe and explicit D-017 arguments, no extra
GPU smoke allocation. Status: active; new variant, not a claim of exact Table3 reproduction.

## D-023 (2026-11-15, Samu / codex) Match author-loss batch size to paper
User explicitly requests batch256. Supersede D-022's retained batch512 for the new author-loss
run; historical D-018 run/results remain unchanged. Cancel pending job29272641 before editing
its guarded configuration (confirmed CANCELLED with zero runtime), and submit a fresh run with
batch256 in a separate scratch directory. Keep 128 epochs, k64-to-2, H100 scratch-node, six-hour
limit and all other D-022 settings. The same 486688 row appearances yield 1902 batches per epoch
(1901x256 plus 32), 243456 optimizer steps total; annealing uses the recomputed total steps.
Recheck the actual full-data schedule and finite first-batch gradients on CPU before submission;
no extra GPU smoke job. Status: active; supersedes D-022 batch size only.

## D-024 (2026-11-16, Samu / codex) Consolidate into one working folder
User explicitly requests merging the extra checkout into the original project directory.
Use /gpfs/home3/scur0944/CSRv2_IR2 as the sole working folder going forward. Consolidate
H100 code/results/report and the earlier E3 checkout's remaining ledger commits; preserve
original uncommitted edits and copy/verify ignored logs and paper files before removing
extra worktrees. Retain Git branches/history and scratch checkpoints/embeddings. No jobs
are active at consolidation. Historical provenance paths remain unchanged as records of
where jobs executed. This supersedes D-018's separate-worktree arrangement; do not create
additional worktrees for future work without the user's explicit request. Status: active.

## D-025 (2026-11-16, Samu / codex) Two prespecified seed repeats of corrected E5
User authorizes two additional seeds to test training variance. Use seeds1228 and1229
alongside the existing seed1227, chosen before observing results. Change only seed and
run_name from configs/E5_author_h100.toml: frozen original Qwen/no LoRA, same D-007
splits, full corpus, author objective, row-shuffle, batch256, 128 epochs, k64-to-2,
optimizer and final-epoch selection. Each run has243456 steps and62296064 appearances.
Keep the fixed monitor probe (seed1227 inside TrainingMonitor) and official validation
identical; initialization and training row order vary. Do not select a winning seed.
Use one H100/scratch-node allocation per repeat, six-hour limit, fresh outputs and no
extra GPU smoke. Run the existing dual evaluator immediately after successful training
within the same allocation, avoiding a second queue wait. Bind the audited evaluation
index to each completed checkpoint only after verifying config, hash and data/split
identity; evaluate all8 tasks at k2/4/16/64/2560 under both D-020 protocols. Keep the
original project folder (D-024), preserve local edits, and retain historical provenance.
Report all three runs and mean/sample standard deviation when results are complete;
three seeds estimate variability but do not by themselves establish a causal explanation
or a statistically secure paper comparison. Status: active; no hyperparameter tuning.

## D-026 (2026-11-18, Samu / codex) Resolve released-code recipe conflicts before per-k heads
The paper's Qwen CSRv2 table specifies weight decay 1e-4 and contrastive coefficient
gamma=1, which is the recipe used by the completed seed1227/1228/1229 runs. The released
MTEB pipeline instead omits `--wd` (so `CSR_training.py` uses its default 0) and defaults
and documents `--cl_coef 0.1`. Use the authors' trainer seed1227 and target k=2 for a
2x2 controlled comparison: retain the existing (1e-4,1) run; add (0,1) to isolate weight
decay, (1e-4,0.1) to isolate the contrastive coefficient, and (0,0.1) to measure the
released settings and their interaction. Keep all other data, model, loss, sampling,
batch, schedule, optimizer, epoch, checkpoint-selection and dual-evaluation choices fixed.
Only the k=2 score is confirmatory; other k values from a target-k=2 head are diagnostics.
The paper's per-target initialization rule and released single-`--topk` train/package/eval
pipeline imply one checkpoint per reported k. After selecting the documented recipe from
the target-k=2 controls, train separate seed1227 heads for k=4,16,64,2560; do not reuse the
k=2 head as the primary result for those rows. The Qwen hyperparameter table's terminal
4096 is inconsistent with its d=2560 and Table 3; use 2560 and record this paper typo.

## D-027 (2026-11-18, Samu / codex) Paper recipe is primary; per-k heads precede code-default ablations
Supersedes D-026's experiment order after user clarification. The reproduction targets
the paper's reported numbers, so retain its weight decay 1e-4 and contrastive coefficient
gamma=1. The released pipeline's effective weight decay 0 and documented `cl_coef=0.1`
remain genuine code/paper discrepancies, but they are secondary ablations rather than the
primary recipe. Resolve the confirmed checkpoint-target mismatch first: reuse the completed
seed1227 target-k=2 run, and train seed1227 heads for target k=4,16,64,2560 with every other
paper setting unchanged. Use the paper initialization rule (64 for k<64, 4k otherwise),
subject to the released trainer's required 4k loss fitting h=10240: initial k is 64, 64, 256,
and 2560 respectively. Evaluate each row primarily with its matching target-k checkpoint.
The all-k evaluation of any one head is diagnostic only. If the matching k=2 row remains
unexplained after the per-k table is complete, revisit the code-default ablations explicitly.

## D-028 (2026-11-19, Samu / codex) Run target-k=2 code/paper recipe controls
After D-027's matching-head experiment failed to recover Table 3, user authorizes the
three remaining cells of the prespecified 2x2 target-k=2 comparison from D-026. Reuse the
completed paper cell (weight decay1e-4, gamma1, seed1227); train (wd0,gamma1) to isolate
weight decay, (wd1e-4,gamma0.1) to isolate contrastive weight, and (wd0,gamma0.1) for the
released pipeline/README combination and interaction. Keep seed1227, frozen Qwen fp32,
D-007 data, author loss, row-shuffle, batch256, k64-to-2, 128 epochs/243456 steps, Adam,
final-epoch selection and both evaluation protocols unchanged. Use 3h06m H100 scratch-node
allocations (observed maximum train+eval2h35m53s plus30m rounded up), automatic evaluation,
and treat k2 as primary; all other inference k values are diagnostic. No extra seed or smoke.

## D-029 (2026-11-19, Samu / codex) Extend the best target-k2 recipe across k and seeds
D-028 identifies weight decay0 and gamma1 as the strongest tested target-k2 recipe, reaching
17.89 full-test versus the paper's 18.47. User authorizes two follow-ups: train seed1227
matching heads for target k=4,16,64,2560, and repeat target k=2 at seeds1228 and1229 while
reusing the completed seed1227 run as the variance baseline. Keep frozen Qwen fp32, D-007
data, repaired many-to-many labels, author loss, row-shuffle, batch256, 128 epochs/243456
steps, Adam, final-epoch selection, gamma1 and both evaluation protocols unchanged. Use
initial k=64,64,256,2560 for targets4,16,64,2560 and k64-to-2 for the seed repeats. Submit
six independent 3h06m H100 scratch-node allocations with automatic evaluation and no smoke.
Matching target k is primary for the per-k table; k2 is primary for the three-seed mean and
sample standard deviation. All nonmatching inference k values remain diagnostic.

## D-030 (2026-11-28, Samu / codex) Select the target-k2 head as the E5 reproduction
Supersedes the checkpoint-primacy parts of D-026, D-027 and D-029 after their prescribed
controls completed. Use the seed1227, weight-decay0, gamma1, k64-to-2 final-epoch head as
the primary CSRv2-linear reproduction model, selected by the prespecified seed and recipe
rather than by the best test result. Evaluate that one frozen checkpoint at inference
k=2,4,16,64,2560. Use full-test scores for the direct Table 3 comparison and retain D-007
protected-heldout scores as the corrected secondary protocol. Treat k=2,4,16 as broadly
comparable to the paper (full-test17.89/25.64/36.25 versus18.47/24.82/39.09), without
claiming exact replication; the k=64 and2560 gaps remain unresolved. Separately trained
target-k heads are ablations, not reproduction rows, because they were weaker at every
nonmatching k and dramatically weaker at k64/2560. This is a reporting/model-selection
decision based on completed runs and requires no new training.

## D-031 (2026-11-28, Samu / codex) Train a linear MRL retrieval adapter and validation search
User authorizes one new model on frozen Qwen embeddings: a shared bias-free2560x2560
identity-initialized projection trained with equal-weight contrastive prefix losses at
k=2,4,16,64,2560. This is E10, a new adapted MRL baseline; native E2 remains the paper
baseline. Use query-to-document multi-positive InfoNCE (mean positive log probability),
temperature-scaled cosine, no CSR loss, reconstruction, auxiliary loss, TopK or annealing.
Deduplicate candidate documents and mark every known positive in the batch using train
qrels only; unjudged in-batch documents act as negatives. Batches are task-local and
sample one available positive per query per epoch. Queries without available positives
cannot contribute. Keep D-007 training queries, seed1227, fp32 and frozen source vectors.
Use128 query pairs/batch (up to256 embeddings; singleton tails merged) and128 query epochs;
this is not the same optimizer-step/row-exposure budget as the E5 reconstruction sampler.
First search is six fixed trials: lr={2e-5,1e-4,5e-4} x temperature={0.05,0.2}, Adam,
weight_decay0. Select the checkpoint/config by mean native-validation nDCG@10 over all
five prefixes, evaluate every8 epochs plus epoch0, retain earlier checkpoint/lower trial
index on ties. Native NFCorpus validation has324 queries and preserves E5 training data.
FiQA's500-query dev shard is referenced by the audited bundle but missing from both scratch
trees; it is excluded explicitly from this initial search. This single-domain validation
limits generalization of tuning; no claim of globally optimal hyperparameters is justified.
Training/search jobs never read test rankings or the test index. A dependent job requires
all six trials complete, freezes the validation winner, then evaluates both full-test and
protected-heldout protocols across eight tasks. Use one-hour H100/scratch-node trials:
rough upper estimate0.1s per query batch plus staging/validation allowance, then30m tolerance;
35m for the dependent selection/evaluation. These are estimates, not measured MRL timings.
No GPU smoke or additional seed jobs. Preserve checkpoint-selection and tuning-budget
differences from E5 in reporting; no statistical method advantage follows from scores alone.

## D-032 (2026-11-29, Samu / codex) Diagnose joint MRL with single-prefix controls
User authorizes k2-only and k4-only controls, retaining joint E10 as the intended model.
Reuse the E10 projector, identity initialization, frozen fp32 embeddings, training split,
query-positive sampling, task-local batches128, seed1227, Adam lr5e-4/temperature0.2/wd0,
128 query epochs and validation every8 epochs. Only the objective prefix set changes to
[2] or [4]; use the ordinary single-prefix loss without an extra1/5 multiplier. This removes
other prefix objectives and their gradients; any improvement is evidence about the joint
objective under these hyperparameters, not proof of gradient conflict specifically.
Primary comparison is fixed final epoch128 for controls AND existing joint trial5, at
matching inference k, avoiding a checkpoint-selection confound. Reuse the saved joint
last.pth and evaluate k2/4 without retraining. Also evaluate each control's native-NFCorpus
validation-best checkpoint separately; those secondary selections use their own k and are
not equivalent to joint all-five-k selection. Record each single-prefix training loss
every epoch and native-validation retrieval every8 epochs; retain existing joint histories.
Use both full-test and protected-heldout protocols, unchanged eight tasks/corpora/metrics.
No new hyperparameter sweep or GPU smoke. Two H100 scratch-node train+dual-checkpoint-eval
jobs request39m (observed max training7m + two evals <=2m +30m tolerance); the existing-joint
final-checkpoint evaluation requests31m (observed eval57s +30m rounded up). CPU checks must
verify config parity, all128 sampling plans, finite prefix gradients, final-checkpoint
selection, and current data/checkpoint identities before submission. No changes to third_party.

## D-033 (2026-11-29, Samu / codex) Bounded MRL diagnostic round and FiQA validation recovery
User authorizes all four proposed checks: untrained identity baseline, tiny-set overfit,
orthogonal initialization, and a larger document-candidate pool. Keep the linear projector
and equal-weight MRL-only objective. The CPU tiny-set diagnostic uses32 distinct SciFact
training query/document pairs, one positive per query, identity active rows, Adam lr5e-4,
temperature0.2/wd0, at most5000 updates per k2/k4; pass requires all32 strict top1 matches
for50 consecutive updates. It is an actual diagnostic, not a GPU smoke. It passed at
142/60 steps. An independent least-squares feasibility check has rank64 and residual<1e-13.
Recover the purged pinned Qwen snapshot5cf2132abc99cad020ac570b19d031efec650f2b into a
separate scratch cache. Re-encode FiQA's500 official validation queries at fp32, max length512,
left padding, original prompt and batch16. Pinned source27a168819829fe9bcd655c2df245fb19452e8e06
texts/IDs must match the old descriptor hashes; compare16 re-encoded training-query canaries
against cached fp32 vectors (min cosine>=0.99999, relative L2 error<=0.001). Save a versioned,
checksummed validation override; never replace the old shard/index or change training IDs,
embeddings, corpora or split identities. Fail closed on any canary/identity mismatch.
Two full joint-MRL configurations only: orthogonal initialization with original128-query
batches, and identity initialization with up to512 unique document candidates per original
128-query batch. Additional candidates come only from the task's training-positive document
pool; mark all known in-batch positives correctly. Preserve the original query/positive sample
order,128 epochs/14208 steps and seed1227, lr5e-4/temp0.2/wd0. The candidate control increases
document exposure and can add known positives; it does not change the query/update budget.
Log loss per prefix every epoch and retain initial/final/validation-best weights. Use both
NFCorpus and recovered FiQA validation every8 epochs for the new best-checkpoint summaries.
Primary comparisons use final epoch128 across original joint and new controls; secondary
best-checkpoint selections have a different validation criterion from the original sweep.
An evaluation-only job measures identity and original joint-final at all five k under both
test protocols, and scores surviving original checkpoints on the two validation tasks.
Submit recovery first; baseline and both training jobs depend afterok on recovery. All jobs
use one H100/scratch-node. Limits include30m tolerance: recovery40m (10m encoding/staging
estimate), baseline33m (3m two evals/validation estimate), orthogonal44m (14m estimate),
candidates51252m (22m estimate); increased validation/candidate costs are estimates, not
measured timings. No new seeds or broader sweep. Never use test scores for selection.

## D-034 (2026-11-29, Samu / codex) Train a SPLADE-style latent sparse adapter
User authorizes training the discussed adapter. E11 uses one shared2560->10240 affine
projection on the unchanged frozen fp32 Qwen pooled embeddings, followed by log1p(ReLU).
The10240 coordinates match E5 encoder output width but are learned latent features, not
vocabulary terms; this is an adapted baseline, not a standard lexical SPLADE reproduction.
Use raw dot-product multi-positive contrastive loss (mean positive log probability, as E10)
plus separate query/document FLOPS penalties sum_j(mean_batch abs(s_j))^2. No cosine,
temperature scaling, reconstruction, MRL prefix loss or training-time TopK. Reuse E10's
D-007 train queries, task-local128-query batches, sampled/deduplicated positive documents,
all-known-positive masks, seed1227,128 epochs/14208 updates, Adam lr5e-4/wd0. In-batch
negatives only; unlike original SPLADE, no additional BM25 hard negatives. Initialize
weights with torch Linear default and bias zero; all trials share identical initialization.
Bounded three-trial search lambda_q=lambda_d in{1e-4,1e-3,1e-2}; quadratically warm up
regularization during first4736 updates (one third of budget), then hold constant. These
are experimental adaptation choices, not claimed optimal SPLADE hyperparameters.
Validate on native NFCorpus and recovered FiQA every8 epochs and epoch0. Select by mean
nDCG@10 across the two tasks and fixed pruning budgets2/4/16/64/2560, earlier epoch/trial
wins ties. Natural unpruned sparsity/metrics are diagnostic and excluded from selection.
Inference pruning retains AT MOST k positive coordinates (zero vectors remain zero),
without normalization. Train all trials to completion before freezing a validation winner;
then evaluate best and final checkpoints of that selected trial at five budgets plus natural
sparsity on both full-test and protected-heldout protocols. Test results cannot select a
trial, epoch or regularization. Log rank/FLOPS/total losses, nnz, zero vectors and validation
curves. Use H100 scratch-node jobs:55m per trial (25m estimated for4x MRL projection width
and expanded validation +30m tolerance),40m selection/two-checkpoint eval (10m estimate+30m).
These are estimates from E10, not measured E11 timings. No additional seed or GPU smoke.

## D-035 (2026-12-05, Samu / codex) Extend inference budgets and freeze three-model handoff
User requests the supervisor's powers-of-two evaluation for all three trained adapters,
and the correct checkpoints for a collaborator. Evaluate k=2,4,8,16,32,64,128,256,512,
1024,2048,2560 (doubling from the existing minimum2, plus the full2560 endpoint).
This extends the paper's five-budget grid; no training, tuning, checkpoint reselection,
new seed or backbone encoding. Freeze E5 D-030 seed1227/wd0/gamma1 final128; E10 original
six-trial winner trial5 validation-best epoch40; E11 trial2/lambda0.01 best epoch128
(verified identical weights to final128). Preserve original checkpoint hashes and recipes.
Use both existing full-test and D-007 protected-heldout protocols, identical eight tasks,
fp32 source caches, exact search and graded nDCG@10. Repeat the original five budgets as
regression anchors alongside seven added budgets. MRL's added prefixes were not explicit
loss targets; report them as inference generalization, not newly trained prefixes.
Keep CSRv2-linear TopK-before-ReLU and cosine, MRL prefix truncation and cosine, and
SPLADE-style log1p-ReLU/positive TopK with raw dot product. The latter is a latent adapter,
not lexical SPLADE. Use a separate evaluation entry point so historical selection and
training configs remain immutable. One H100/scratch-node evaluation-only job has a40m
limit (approximately10m staging/evaluation allowance plus30m tolerance); no GPU smoke.
Package original selected checkpoints, inference-only tensor exports, a standalone loader,
checksums, exact preprocessing/scoring instructions and real-vector all-budget parity
checks. Keep large files on scratch and small provenance under results/model_handoff/;
no external message is sent without a resolved recipient/channel.

## D-036 (2026-12-08, Samu / antigravity) E12 Phase 1 sparse mechanisms and interpretability
Discard E4 (unsupervised CSR) and exclude linear_mrl (dense signed projection without
non-negative sparse activation) from sparse-neuron analyses. Run inference-only Phase 1
analyses on the existing audited fp32 eight-task retrieval caches (240,884 docs, 7,344
test queries; no retraining or backbone encoding):
- Primary models (all modules A/B/C): released Y-Research-Group/CSRv2-retrieval (LoRA
  backbone cache released_ckpt_fp32 + SAE loaded in fp32), E5 selected csrv2_linear
  (D-030 wd0/gamma1 seed1227), and E11 selected linear_splade (D-034 lambda=0.01).
- Diagnostic E5 controls (modules A/B DF-skew only): paper-recipe wd=1e-4 target-k=2
  (seed1228; seed1227 checkpoint purged on scratch), wd=0 target-k=64, and first-attempt
  collapsed E5 head.
- Module A (Dead neurons): document/query dead-neuron ratio, rare-neuron ratios, nnz and
  zero-vector counts across k in {2,4,8,16,32,64,2560} (+ natural unpruned for SPLADE),
  plus per-task dead-neuron counts and saved checkpoint stats_last_nonzero buffers.
- Module B (Most active / hub neurons): DF distribution, Gini, top-1/10/100 posting share,
  expected FLOPS collision cost, 8-task normalized entropy, and causal top-m DF neuron
  masking ablation (m in {1,5,10,20,50,100}, both post-TopK and pre-TopK replacement, plus
  3-seed random-alive controls at m in {10,50}) scored with exact nDCG@10 on both full-test
  and D-007 held-out protocols at k in {2,16,64}.
- Module C (In-domain SAE interpretability): forward quantitative task purity, within-task
  dense coherence lift vs same-task random baseline, positive-pair query-doc co-activation
  lift, and deterministic c-TF-IDF distinctive terms + top-5 doc snippets for stratified
  neurons at k in {2,64}; inverse centroid-to-direction mapping on (1) the 8 MTEB task
  centroids and (2) human-judged qrels micro-clusters (queries with >=5 judged positives).
One H100 scratch-node job (45m limit, ~10m expected + 35m tolerance); verify all 17
released_ckpt_fp32 cache shards and unmasked baseline nDCG@10 anchors.

## D-037 (2026-12-15, Samu / codex) E12 Phase 2 transfer and Phase 3 measured retrieval
User requested both follow-ups. Freeze D-036's three primary heads and compare the eight
MTEB corpora with the team's MS MARCO v1 passage dev/small subset (1M passages including all
7,433 judged positive IDs, 6,980 queries, seed42). Use the existing fp32 E7 caches with
query instructions and raw passages. Document prompting thus differs from the MTEB adapter
cache. No new training or backbone encoding. This tests transfer across datasets, without
assuming MS MARCO was unseen by the authors or during pretraining. Do not mix with Table 3.
Phase 2 compares document frequency ranks, top-100 hub overlap, dead features, and the
semantic alignment of the same feature's highly activating documents across corpora at
k=2,16,64. Compare text profiles to shuffled features of similar frequency, report sample
coverage, and measure judged query-passage coactivation versus random pairs. Check for
duplicate texts. Keep documents, per-query scores and embeddings on scratch.
Phase 3 uses the same fixed budgets and an exact CPU inverted index. Contrast unmasked,
drop after TopK, and replace before TopK using 100 highest MS MARCO document-frequency
features, with size-matched random alive controls. Select masks without query judgments.
Measure actual index bytes, build time, postings, single-thread top-10 latency with warmup
and repeats, and all-query MRR@10 and nDCG@10 x100. Keep zero scores, break ties by lower
passage row, check against independent exact search. Separate projection and index work.
Precompute top 164 features to support exact replacement. Use Snellius Genoa CPU jobs,
source guarded, locked environment, fp32 and no GPU reservation. Status active.

## D-038 (2026-12-15, codex) Run D-037 on interactive CPU allocation
The gpuuva090 account has no genoa or rome batch budget. Use the supported interactive
partition (two CPU cores, shared Rome nodes), bounded-memory projection from the verified
D-035 portable weights and D-036 released weights, and single-thread timing on one pinned
CPU. Randomize timing order, report dispersion and avoid comparisons to dedicated nodes.
Supersedes D-037's Genoa choice only. No GPU or new dependency. Status active.

## D-039 (2026-12-15, Samu / codex) E13 non-retrieval Table 1 extension
User requests the five non-retrieval families in Overleaf 73d8897. Extend D-001 for these
15 new family-level adapters. Preserve retrieval and native E9 MRL. Use the E9 English
task list, MTEB 1.38.39 transformations and pinned datasets, Qwen3-Embedding-4B 5cf2132
fp32, length 512, left padding, batch 16 and task prompts except on reranking candidates.
Rebuild expired caches with checked input hashes. Use official train only in families
where available (classification, STS, reranking). Other tasks in those families contribute
test scores only. Never pool validation with training. Keep every official test row there.
Clustering and pair classification have no native training split. Adapt D-007 by reserving
20% of unique groups (ceil, sorted, RandomState 42) in the transformed test data. Group
clustering by normalized titles with aligned Bio/Med title and abstract IDs, Twitter pairs
by connected component and Sprint by first sentence (one giant candidate component).
Keep entire held-out pairs. Remove boundary rows from training, including reversed pairs
and any overlap with normalized held-out text across tasks of a family. Exclude validation
example identities and remove test queries and candidates even inside reranking lists.
Freeze IDs, prompts, checksums and counts before fitting. No full-test accuracy claims on
fallback families. Their held-out means cannot directly fill the existing E9 comparison.
Same splits for all three heads. Report the E9 metrics at 2/4/16/64/2560, unweighted by task.
Status active.

## D-040 (2026-12-15, codex) Fixed-budget family training for E13
Fresh 128 epochs, seed 1227, no tuning, final epoch for all three methods. Reuse D-030
CSRv2-linear author objective, shuffled rows, 256 batch, 64 to 2, Adam 2e-5, wd0, gamma1.
Use task-specific class labels and full hierarchical label paths, STS raw score >=3 as
upstream, pair label 1 and reranking positive lists. Unpaired items retain self views.
Transfer E10 and E11 selected learning rate 5e-4, temperature .2 for linear MRL, FLOPS
.01 for latent linear SPLADE with quadratic one-third warmup, task-local 128-anchor
batches with one sampled positive and all known batch positives. No retrieval weights
or checkpoint search. Use in-batch negatives. Distinguish E13 fixed-final selection
from E10's original epoch-40 winner. Use E9 metric definitions including cosine for
pair AP, STS Spearman and reranking MAP for every model. E13 extends the retrieval
study and does not create published paper targets. Keep all raw data on private scratch.
Status active.
