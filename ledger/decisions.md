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
