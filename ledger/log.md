# Log — append-only, one line per entry, newest at the bottom

Format: `YYYY-MM-DD | owner | exp/area | TYPE | what happened (<=1 line) | pointer`
TYPE in {DONE, RESULT, BUG, BLOCKED, NOTE}. Pointer = path, commit, job id or URL. Never edit old lines.
Read with `tail -n 30 ledger/log.md`, search with `grep -n "E4" ledger/log.md`.

2026-11-03 | francesco/claude | setup | DONE | repo scaffold: AGENTS.md, ledger, uv env (py3.11, upstream pins), CSRv2 submodule @3b2d4d2 | AGENTS.md
2026-11-03 | francesco/claude | setup | NOTE | paper Table 2 & 4 use e5-Mistral-7B; Table 3 is Qwen3-4B; scope set by D-001 | ledger/decisions.md
2026-11-03 | francesco/claude | upstream | BUG | text/data_preparation/get_embeddings_of_each_dataset.py does not parse (IndentationError l.112: docstring/body indent mismatch); we must reimplement it in src/ (E3) | third_party/CSRv2@3b2d4d2
2026-11-03 | francesco/claude | upstream | NOTE | upstream scripts read ./*.json and write ./ckpt ./CSR_results_* relative to CWD and spawn bare `python`: run them via scripts/upstream_rundir.sh under `uv run` | scripts/upstream_rundir.sh
2026-11-03 | francesco/claude | setup | NOTE | released ckpt Y-Research-Group/CSRv2-retrieval = Qwen3-4B + LoRA + SAE(h=10240), k adjustable -> E0/E6b | docs/reproduction/plan.md
2026-11-03 | francesco/claude | E1 | NOTE | precision issue: upstream loads Qwen3-4B without torch_dtype -> fp32 (transformers 4.55 default); fp32 E1 ~7-10 A100-h/protocol vs ~1h bf16; bf16 may flip TopK active sets at small k. Blocking E1 full runs until E1p measures the gap | ledger/decisions.md D-005
2026-11-03 | francesco/claude | E0 | BUG | ST 5.0 SparseEncoder copies SAE k into model.max_active_dims at load and passes it to forward, overriding sae.k: must set both to change k (fixed in our E0 code) | src/csrv2_repro/e0_released_ckpt.py
2026-11-03 | francesco/claude | E1 | NOTE | padding_side matters for absolute-position models (MiniLM NFCorpus: left 29.44 vs right 31.59 = plain mteb); Qwen3 uses RoPE so left (upstream) should be invariant; our CachedEncoder matches plain mteb exactly | src/csrv2_repro/encoders.py
2026-11-03 | francesco/claude | E0,E1 | DONE | E0/E1 code + configs; CachedEncoder == plain mteb (MiniLM NFCorpus 31.59, right pad); E0 cached path == upstream SparseEncoder path (diff 0.00, fp32+bf16, fake ckpt) | src/csrv2_repro/
2026-11-03 | francesco/claude | E1p | NOTE | job ready: bf16 vs fp32 on NFCorpus+SciFact (dense + released ckpt, all k, active-set Jaccard); not yet run on Snellius | jobs/snellius/E1p_precision.job
2026-11-03 | francesco/claude | E1 | BLOCKED | full 8-task E1 waits for D-005 (dtype) from E1p results | configs/E1_dense_*.toml
2026-11-03 | francesco/claude | E1p | NOTE | env set up on Snellius, models+NFCorpus/SciFact pre-downloaded; E1p submitted on gpu_a100, pending (all partitions down) | slurm 28872577
2026-11-03 | francesco/claude | upstream | BUG | test contamination: for 5/8 retrieval tasks (no train split) upstream LoRA finetune + SAE label-CL train on 80% of TEST qrels, eval on full test; affects CSRv2(-linear) rows of Tab.3 -> needs a decision | docs/reproduction/upstream_training.md
2026-11-03 | francesco/claude | upstream | NOTE | released CSR_training.py trains one --topk target per run (no multi-k loss), but model card claims one Multi-TopK SAE for all k; unresolved | docs/reproduction/upstream_training.md
2026-11-03 | francesco/claude | E6b | NOTE | released ckpt trainer_state: LoRA 1 epoch (stopped 16000/17289), per-device bs 4, peak lr 1e-5, warmup ~1800 steps; paper says 10 ep / 2e-5 / 1000 | docs/reproduction/upstream_training.md
2026-11-03 | francesco/claude | upstream | NOTE | leakage check: certain in released code; released ckpt step count (<=69156 pairs) fits recipe with test-derived pairs (61806) not train-only (35085), but not exact | docs/reproduction/upstream_training.md
2026-11-03 | francesco/claude | E1p | NOTE | E1p now saves per-query rankings (top 100) and the report adds paired per-query stats + TOST equivalence (proposed delta 0.2 nDCG pts, to confirm in D-005) | src/csrv2_repro/paired.py
2026-11-03 | francesco/claude | E1,E2,E6b | NOTE | 8-task eval job ready (E1 both+query, E2 MRL, E6b released ckpt all k); dtype passed at submit (DTYPE=..., refuses without); E1->E2 cache path tested on CPU (MiniLM SciFact: E2@full dim == E1, 64.51) | jobs/snellius/eval8_E1_E2_E6b.job
2026-11-04 | francesco/claude | E0 | RESULT | released CSRv2 ckpt on NFCorpus+SciFact, bf16 and fp32, k=2..2560 (bf16 mean k2 37.80 / k64 55.05 / k2560 56.86; 2-task subset, not comparable to 8-task targets) | results/E0/released_ckpt_*/summary.json
2026-11-04 | francesco/claude | E1p | RESULT | bf16 vs fp32 dense macro dnDCG@10 = -0.10 (95% CI -0.26..0.03), cosine >0.9993; TOST at delta 0.2 not passed -> input to D-005 | results/E1p/precision_report.json
2026-11-04 | francesco/claude | E1,E2,E6b | NOTE | 8-task fp32 evals submitted on gpu_a100: both=28894853 e6b=28894855 query=28894858 (~12-15 h each) | jobs/snellius/eval8_E1_E2_E6b.job
2026-11-05 | francesco/claude | E1 | RESULT | 8-task dense fp32: query-only prompts 58.19 (paper 58.37), both 55.88 -> query-only is the D-004 protocol for retrieval | results/E1/*/summary.json
2026-11-05 | francesco/claude | E2 | RESULT | MRL truncation fp32 (query): k2560 58.19, k64 45.74, k16 14.54, k4 0.48, k2 0.22; matches paper at k>=64, far below at k<=16 | results/E2/*/summary.json
2026-11-05 | francesco/claude | E6b | RESULT | released CSRv2-retrieval fp32: k2 23.10, k4 31.46, k16 43.89, k64 49.93, k2560 52.61; ~5.7 below paper at k>=64 (ClimateFEVER, FiQA) | results/E6b/released_ckpt_fp32/summary.json
2026-11-05 | francesco/claude | E2 | NOTE | small-k MRL gap not explained by similarity: dot product on cached embs (SciFact+NFCorpus) no better than cosine; paper says plain truncation, upstream has no MRL eval code | docs/paper/latex_src/main.tex:760
2026-11-05 | francesco/claude | E6b | NOTE | hypothesis: released ckpt prompts documents (gap pattern matches E1 both-prompt protocol); unverified | results/E6b/released_ckpt_fp32/summary.json
2026-11-05 | francesco/claude | scope | NOTE | HF Y-Research-Group has released CSRv2 ckpts for all 6 task types (classification, clustering, sts, reranking, pair_classification, retrieval): other Tab.3 columns' Backbone/MRL/CSRv2 rows need eval only (~15-25 A100-h est.) | https://huggingface.co/Y-Research-Group
2026-11-05 | francesco/claude | infra | NOTE | scratch shared with scur0944 via ACLs (emb_cache, hf, predictions under /scratch-shared/scur0933/csrv2); scur0944 must run the symlink setup once | docs/reproduction/shared_scratch.md
2026-11-06 | francesco/claude | E6b | NOTE | query-only prompt check of released ckpt (ClimateFEVER+FiQA, all k, fp32) submitted; tests prompt hypothesis of 2026-11-05 | slurm 28942221
2026-11-07 | francesco/claude | E9 | NOTE | submitted: per type dense/csrv2 on gpu_a100 + MRL on gpu_mig (afterok dense); jobs 28967010-28967025, ids in scripts/submit_E9.sh output order (classif, clust, sts, pair, rerank) | commit 3e7e7ea
2026-11-08 | francesco/claude | E9 | BUG | 5 csrv2 jobs failed offline: ST drops revision for PEFT ckpts, repo lookup needs refs/main (absent after pinned prefetch); fix: load from resolved snapshot path | commit e7afdb9
2026-11-08 | francesco/claude | E9 | BUG | MRL pair_classification cache miss: mteb dedups via list(set()), order varies with hash seed; fix: PYTHONHASHSEED=0 in env.sh | commit e7afdb9
2026-11-08 | francesco/claude | E9 | NOTE | resubmitted csrv2 x5 (28994384-87, 28994389) + dense/MRL pair_classification (28994388, 28994390) | commit e7afdb9
2026-11-08 | francesco/claude | E9 | BUG | MRL pair_classification missed cache again: dense resubmit loaded old mteb results, never re-encoded; resubmitted dense with EXTRA_ARGS=--overwrite (28997519) + MRL afterok (28997520) | jobs/snellius/E9_pass.job
2026-11-11 | francesco/claude | E9 | NOTE | reranking prompt check, instruction on queries+candidates (upstream protocol) vs query-only: dense=29111517 csrv2=29111521 mrl=29111525 (afterok dense) | configs/E9_*_prompt_both.toml
2026-11-11 | francesco/claude | infra | BLOCKED | scur0911 cannot write to shared scratch: csrv2/ is r-x for them and csrv2/e7 does not exist; default ACLs on emb_cache/ and hf/ lack scur0911 (new run dirs read-only for them). Owner must create e7 + add default ACLs | docs/reproduction/shared_scratch.md
2026-11-11 | francesco/claude | E6b,E9 | NOTE | results kept out of git: results/E9/ and results/E6b/released_ckpt_query_fp32/ moved to shared scratch (copied, inherits ACLs) | /scratch-shared/scur0933/csrv2/predictions/{E9,E6b}
2026-11-11 | francesco/claude | infra | DONE | results untracked + gitignored (D-009); all 207 tracked result files copied to shared scratch first, verified identical | /scratch-shared/scur0933/csrv2/predictions/
2026-11-11 | francesco/claude | E6b | DONE | query-only check finished (results on shared scratch predictions/E6b/released_ckpt_query_fp32); claim released; old merged branches deleted | PR #1
2026-11-05 | niccolo/codex | setup | DONE | read first meeting note; local Python 3.11.12 env installed with uv sync --frozen; upstream @3b2d4d2 initialized clean; imports, configs/prompts, E0/E1/E2/report CLI and shell syntax checks passed; no GPU runs | AGENTS.md
2026-11-08 | niccolo/codex | E7 | NOTE | implementation and CPU smoke checks passed; SciFact cache keys verified on Snellius; cached GPU pilot submitted as 29002139; shared encoding output needs write access | docs/reproduction/e7.md
2026-11-08 | niccolo/codex | E7 | DONE | reformatted and annotated the profiling flow; CPU before/after comparison matched dense and sparse scores and indices | src/csrv2_repro/e7_profiling.py
2026-11-08 | niccolo/codex | E7 | DONE | replaced TextRow dataclass with manifest dictionaries; MTEB ordering and manifest round-trip smoke passed | src/csrv2_repro/e7_profiling.py
2026-11-09 | niccolo/codex | E7 | BUG | job 29002139 missed shared cache and fell back to personal scratch; added explicit cache-root argument and verified forwarding locally; no resubmission | docs/reproduction/e7.md
2026-11-10 | niccolo/codex | E7 | NOTE | encoding CUDA intervals and search allocator peak implemented, CPU checks passed, Snellius smoke submitted as 29094401 | docs/reproduction/e7.md
2026-11-11 | niccolo/codex | E7 | DONE | added results notebook, checked real SciFact retrieval and synthetic encoding and CUDA-memory results | notebooks/e7_results.ipynb
2026-11-11 | niccolo/codex | E7 | BUG | smoke 29094401 failed resolving Qwen offline; passed shared checkpoint cache explicitly and resubmitted as 29104915 | docs/reproduction/e7.md
2026-11-11 | niccolo/codex | E7 | DONE | tightened retrieval plots and verified measured-width tick labels on the SciFact pilot | notebooks/e7_results.ipynb
2026-11-11 | niccolo/codex | E7 | RESULT | A100 smoke 29104915 passed encoding and retrieval; notebook opens its retrieval metrics by default | results/E7/e7_smoke_qscht8pb/
2026-11-11 | niccolo/codex | E7 | DONE | notebook displays both smoke result files and uses a separate comparison for the single measured width | notebooks/e7_results.ipynb
2026-11-11 | niccolo/codex | E7 | DONE | restored per-k sweep plots, split metric tables, and plotted backbone and SAE timings | notebooks/e7_results.ipynb
2026-11-11 | niccolo/codex | E7 | DONE | implemented merged cache pilot locally; verified 240,884 documents and 7,344 queries; Snellius sync and run pending review | docs/reproduction/e7.md
2026-11-11 | niccolo/codex | E7 | DONE | consolidated manifest and cache helpers into e7_profiling; local cache loader check passed | src/csrv2_repro/e7_profiling.py
2026-11-11 | niccolo/codex | E7 | DONE | added and verified published Tables 15 and 16 in the local notebook | notebooks/e7_results.ipynb
2026-11-11 | niccolo/codex | E7 | NOTE | verified 34 shared FP32 cache files for 240,884 documents and 7,344 queries; submitted merged search pilot as 29134488 | docs/reproduction/e7.md
2026-11-12 | niccolo/codex | E7 | DONE | generate Table 15 and 16 layouts from actual results in their notebook sections; tested with jobs 29104915 and 29134488 | notebooks/e7_results.ipynb
2026-11-12 | niccolo/codex | E7 | NOTE | submitted 1M repeated search as 29197139 and matched duplicate control as 29197143; CPU checks passed | docs/reproduction/e7.md
2026-11-12 | niccolo/codex | E7 | RESULT | jobs 29197139 and 29197143 completed; added 1M and matched duplicate-control results to the notebook | notebooks/e7_results.ipynb
2026-11-12 | niccolo/codex | E7 | DONE | verified distinct 241k and 1M plot data and shared the latency axis limits | notebooks/e7_results.ipynb
2026-11-12 | niccolo/codex | E7 | DONE | restored the SciFact encoding table and breakdown plot locally and on Snellius; verified all notebook sections with recorded results | notebooks/e7_results.ipynb
2026-11-12 | niccolo/codex | E7 | DONE | verified Tables 15 and 16 by PDF text and image OCR and added side-by-side signed timing comparisons locally and on Snellius | notebooks/e7_results.ipynb
2026-11-12 | niccolo/codex | E7 | DONE | verified and synced single timing tables with inline paper values | notebooks/e7_results.ipynb
2026-11-13 | niccolo/codex | E7 | DONE | implemented single-block and sparse-query diagnostics; CPU correctness and job dispatch checks passed; A100 validation pending submission | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | submitted one A100 for single-block and sparse-query diagnostics as 29207251 from the Snellius home checkout | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | verified three selectors locally and submitted paired 1M block-size comparison as 29214566 | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | submitted full 1M correctness check of sparse single-block search as 29218618; local fixture passed | scripts/verify_e7_single_block.py
2026-11-13 | niccolo/codex | E7 | NOTE | local sweep dispatch passed; submitted full 1M single-block width sweep as 29220875 | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | RESULT | added nine single-block timings from job 29220875 and documented CSRv2 width-64 cuSPARSE failure in notebook | notebooks/e7_results.ipynb
2026-11-13 | niccolo/codex | E7 | NOTE | prepared and locally checked source-based MRL timing diagnostic; A100 measurement pending authorization | scripts/diagnose_e7_mrl.py
2026-11-13 | niccolo/codex | E7 | NOTE | documented Table 16 unit and backbone ambiguities and quantified the MRL phase gap | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | reconstructed Figure 5c ratios and checked raw-batch timing against A100 throughput limits | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | cross-checked CSR v1 benchmark workload and quantified observed E7 sparse score overlap against a uniform reference | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | added batched normalization control and measured width-dependent normalization on a local 1M synthetic CPU fixture | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | quantified the effective memory throughput needed for batched versus per-query normalization to explain the MRL width gap | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | verified author-response versus final timing cells and tested cross-table ratios against printed rounding precision | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | traced PyTorch CUDA top-k selection strides and added a locally verified selection-only layout comparison | scripts/diagnose_e7_mrl.py
2026-11-13 | niccolo/codex | E7 | NOTE | checked compact corpus transfer against the Table 16 gap and scoped the matched duplicate control to its measured search paths | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | identified the released image-only FAISS timer and measured CPU top-10 versus full-sort width sensitivity | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | replayed the upstream nDCG evaluator's full rank-to-relevance loop and checked its timing magnitude against Table 16 | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | compared the original MRL FAISS notebook and paper timings with E7 and Table 16 | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | traced pinned cuSPARSE work buffers and checked output index capacity for the width-64 one-block failure | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | verified blocked width-64 score density and the failing cuSPARSE call against Snellius results and log | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | inspected saved width-2 blocked CUDA trace and quantified kernel launches and metadata transfers | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | compared existing one-block and blocked dense-query CUDA traces and localized their width-2 penalty to selection | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | checked the paper's accelerator examples against A100 structured-sparsity requirements and separated the quality cutoff from the timing protocol | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | verified cross-width latency ratios for the paper's Qwen quality comparisons against saved E7 runs | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | checked the authors' SSR follow-up for retrieval timer and code lineage | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | measured the effect of query grouping on MRL width sensitivity in a local one-block 1M CPU control | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | verified the 1M audit inputs on Snellius and measured CPU top-10 sensitivity to ties | docs/reproduction/e7.md
2026-11-13 | niccolo/codex | E7 | NOTE | verified the CSR v1 helper replay locally and submitted authorized one-A100 MRL timing audit as job 29233435 | scripts/diagnose_e7_mrl.py
2026-11-14 | niccolo/codex | E7 | NOTE | documented the planned main latency sweep and report figures | docs/reproduction/e7_latency_sweep.md
2026-11-14 | niccolo/codex | E7 | NOTE | added paired scoring-only and selection-only ablations to the latency plan | docs/reproduction/e7_latency_sweep.md
2026-11-14 | niccolo/codex | E7 | NOTE | audited main sweep readiness and verified CPU top-10, timer boundaries and abort-on-OOM behavior | docs/reproduction/e7_latency_sweep.md
2026-11-14 | niccolo/codex | E7 | DONE | implemented the 52-case main sweep, validated local scoring and checkpoint recovery, and documented the pending A100 preflight | docs/reproduction/e7_latency_sweep.md
2026-11-14 | niccolo/codex | E7 | NOTE | preflight 29253634 passed 51/52; submitted the four full-sweep jobs 29254916/20/21/23 | docs/reproduction/e7_latency_sweep.md
2026-11-14 | niccolo/codex | E7 | RESULT | verified the report notebook on all four sweep results, with 51 timings and one recorded OOM | notebooks/e7_latency_report.ipynb
2026-11-15 | niccolo/codex | E7 | NOTE | implemented standalone sparse diagnostics and submitted paired scoring 29274189 and one-block cuSPARSE memory 29274190 | docs/reproduction/e7_latency_sweep.md
2026-11-15 | niccolo/codex | E7 | BUG | replaced unsupported sparse .T with explicit transpose after both diagnostics failed during setup; verified locally and resubmitted as 29274288/89 | scripts/diagnose_e7_sparse.py
2026-11-15 | niccolo/codex | E7 | RESULT | verified all 18 paired scoring cases and ALG2 exact top-10 on all three one-block probes; default failed on the second probe | results/E7/retrieval8_1m_sparse_diagnostics_alg2/diagnostic.json
2026-11-15 | niccolo/codex | E7 | NOTE | verified orientation top-10 on a CPU fixture and submitted paired A100 diagnostic as 29276086 | docs/reproduction/e7_latency_sweep.md
2026-11-15 | niccolo/codex | E7 | RESULT | verified paired A100 orientation job 29276086; document-major output slowed full search at all three widths | results/E7/retrieval8_1m_sparse_diagnostics_orientation/diagnostic.json
2026-11-15 | niccolo/codex | E7 | NOTE | added and rendered four scoring-only block-size panels from the saved CUDA phase timings | notebooks/e7_latency_report.ipynb
2026-11-16 | niccolo/codex | E7 | NOTE | implemented a standalone one-block posting-list scorer and verified scores and top-10 in the Triton interpreter; A100 measurement pending | docs/reproduction/e7_latency_sweep.md
2026-11-16 | niccolo/codex | E7 | NOTE | submitted paired one-block posting-list scoring diagnostic as 29298878; queued for A100 | docs/reproduction/e7_latency_sweep.md
2026-11-16 | niccolo/codex | E7 | RESULT | verified and shared 29298878; posting-list scorer passed the one-block width-64 probes at 2.79 GiB peak allocated, sped up width 16, and slowed width 2 | results/E7/retrieval8_1m_sparse_diagnostics_postings/diagnostic.json
2026-11-16 | niccolo/codex | E7 | NOTE | verified the overlap control and COO scores on a CPU fixture and submitted the A100 diagnostic as 29306008 | docs/reproduction/e7_latency_sweep.md
2026-11-17 | niccolo/codex | E7 | RESULT | verified and shared 29306008; feature permutations reduced native CSR time and removed width-64 resource failures, while COO was slower | results/E7/retrieval8_1m_sparse_diagnostics_overlap/diagnostic.json
2026-11-17 | niccolo/codex | E7 | NOTE | checked exact scores and top-10 in the Triton interpreter, compiled all A100 variants, and submitted the paired posting-list speed diagnostic as 29358412 | docs/reproduction/e7_latency_sweep.md
2026-11-17 | niccolo/codex | E7 | NOTE | verified all four repeat groups on the cached manifest and submitted sparse-query duplicate control 29386110 | docs/reproduction/e7_latency_sweep.md
2026-11-17 | niccolo/codex | E7 | RESULT | verified and shared 29386110; paired sparse scoring at width 64 differed by at most 0.6% between distinct and averaged fourfold-repeat corpora at 200k rows | results/E7/retrieval8_200k_sparse_duplicate_control/diagnostic.json
2026-11-17 | niccolo/codex | E7 | NOTE | audited PyTorch 2.7 native dispatch, verified operand fixtures, and submitted A100 layout comparison 29394323 | docs/reproduction/e7_latency_sweep.md
2026-11-17 | niccolo/codex | E7 | RESULT | verified and shared 29394323; contiguous dense query columns sped up one-block CSR SpMM by 10.4x at width 64, passing all 15 batches at 31.29 ms median and 6.43 GiB peak allocation | results/E7/retrieval8_1m_sparse_diagnostics_operands/diagnostic.json
2026-11-17 | niccolo/codex-side | E7 | NOTE | verified reusable-output scoring on a CPU fixture and submitted paired A100 buffer diagnostic 29398542 | scripts/diagnose_e7_spmm_buffer.py
2026-11-17 | niccolo/codex-side | E7 | RESULT | verified and shared 29398542; addmm output reuse saved about 1.3 ms per batch and 1.91 GiB peak allocation, reaching 29.89 ms at width 64 | results/E7/retrieval8_1m_spmm_buffer/diagnostic.json
2026-11-17 | niccolo/codex-side | E7 | NOTE | verified support controls on CPU and submitted paired A100 feature-position diagnostic 29400395 at width 64 | scripts/diagnose_e7_spmm_inputs.py
2026-11-17 | niccolo/codex-side | E7 | RESULT | verified and shared 29400395; median real/extended/uniform/hot SpMM times were 29.98/29.92/31.81/16.95 ms per 512-query batch with matching weights and nnz; synthetic supports did not explain the roughly 9x paper gap | results/E7/retrieval8_1m_spmm_inputs/diagnostic.json
2026-11-18 | niccolo/codex-side | E7 | NOTE | checked orientation logic using CPU COO fallback for macOS and submitted one-block native CSR orientation diagnostic 29411275 with CUDA preflight | scripts/diagnose_e7_spgemm_orientation.py
2026-11-18 | niccolo/codex-side | E7 | RESULT | verified and shared 29411275; native query/document-major CSR scoring passed 9/15 and 12/15 measured batches, with paired medians 171.47/166.21 ms and persistent resource failures; both corpus orientations were resident | results/E7/retrieval8_1m_spgemm_orientation/diagnostic.json
2026-11-18 | niccolo/codex | E7 | NOTE | audited all 34 result JSONs and new diagnostics, verified cached SAE and package versions, corrected and executed both notebook paper comparisons, and ranked remaining hypotheses | docs/reproduction/e7_audit.md
2026-11-18 | niccolo/codex | E7 | NOTE | locally verified score and trace-summary fixtures, matched remote dependency hashes, and submitted authorized warmed k64 SpMM trace as job 29435355 | scripts/diagnose_e7_spmm_trace.py
2026-11-19 | niccolo/codex | E7 | RESULT | verified job 29435355 completed in 1m45s, shared/local trace hashes match; k64 scoring 29.95 ms/batch, 95.3% of traced GPU work in cuSPARSE multiply, 2.81 GiB peak; sampled score/overwrite checks passed | results/E7/retrieval8_1m_spmm_trace/diagnostic.json
2026-11-19 | niccolo/codex | E10 | NOTE | registered efficient sparse retrieval extension starting with Seismic; documented scope, metrics and output locations under D-030; implementation and runs pending | docs/reproduction/plan.md
2026-11-19 | niccolo/codex | E10 | DONE | implemented separate cache export and CPU Seismic search, optional pinned dependency, pilot config and jobs; local checks passed and four real-Linux API tests passed on 20 synthetic documents; no benchmark submitted | docs/reproduction/e10.md
2026-11-19 | niccolo/codex | E10 | NOTE | synced E10 to existing Snellius checkout and submitted combined CPU SciFact k16 export/search pilot as job 29482861; shared artifacts use writable predictions/E10/artifacts | jobs/snellius/E10_pilot.job
2026-11-19 | niccolo/codex | E10 | RESULT | pilot 29482861 completed in 49s on CPU; heap factors 0.5/0.7/1.0 gave 71.09/52.11/42.36 us/query and 99.90/99.80/99.33% tie-aware recall@10; all 300 queries returned 10 valid IDs | results/E10/scifact_seismic_k16/summary.json
2026-11-23 | niccolo/codex | E7 | NOTE | copied author kernel byte-for-byte, verified CUDA 12.6 build and six tests locally/on Linux, and submitted isolated 12-case scoring-only sweep as job 29610024; pending priority | jobs/snellius/E7_author_scoring.job
2026-11-23 | niccolo/codex | E7 | RESULT | verified 29610024 completed in 36m58s; all 12 cases and 24000 timings passed, CSR used packed throughout, k64 scoring 5.654 ms plus 188.213 ms preparation at 14.23 GiB peak; shared outputs copied locally | results/E7/retrieval8_1m_author_scoring/summary.json
