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
