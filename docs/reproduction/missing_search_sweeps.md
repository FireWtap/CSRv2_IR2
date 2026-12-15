# Missing MS MARCO 1M comparisons (D-072)

Seven authorized jobs, six caps each. Existing Qwen/MRL/releasedCSRv2 and
completed linear/SPLADE baselines are reused, never re-run. No custom scorer.

| Config under configs/performance/ | Representation/backend | Limit |
|---|---|---|
| msmarco/splade_linear_search.toml | SPLADE-style Qwen head, SpMM | 90min |
| msmarco/csrv2_linear_spgemm_search.toml | CSRv2-linear, SpGEMM | 90min |
| msmarco/splade_linear_spgemm_search.toml | SPLADE-style Qwen head, SpGEMM | 90min |
| msmarco/spladev3_spgemm_search.toml | Lexical SPLADEv3, SpGEMM | 90min |
| extensions/csrv2_linear_flashretrieve_sweep.toml | CSRv2-linear, FlashRetrieve | 60min |
| extensions/splade_linear_flashretrieve_sweep.toml | SPLADE-style Qwen head, FlashRetrieve | 60min |
| extensions/spladev3_flashretrieve_sweep.toml | Lexical SPLADEv3, FlashRetrieve | 60min |

Common: real1M documents, same6980queries/order, B512/100warmups/2000rounds,
k2/4/8/16/32/64, exact top10, one full block/index, A10040GB/18CPUs. Existing
cached vectors and frozen heads only. No encoding/training. Input/source hashes
and canaries checked; each allocation gates full-size correctness/memory and
time budget before measured loops. SpGEMM failures remain explicit, with no
automatic block/scorer changes. Independent jobs preserve unrelated results.

Native FP32/highest: complete search includes query conversion, multiply,
selection and merge. SpMM uses contiguous_topk; SpGEMM padded_row. Keep raw wall
samples and CUDA phase events:10calibration pairs/2%overhead gate, all timed
batches marked if accepted, otherwise20 separate profiling batches. Scoring
phases are stream intervals within complete search, not independent pure kernel
benchmarks. SPLADE-linear SpMM additionally computes canonical MRR@10/nDCG@10
on allqueries after timing; other native jobs reference same FP32 representation
quality. Preserve CSRv2-linear cosine and SPLADE raw dot without output norm.

FlashRetrieve pinned engine unchanged: exact on FP16-stored documents, FP32
queries/accumulation. Same staged timers/native-stream markers as completed CSRv2:
GPU-ready full search and whole CPU+GPU call both retained; scoring/top10 coupled.
Actual first-seen timed ranks feed CPU quality afterward, never borrow FP32 metrics.

Run from existing ~/code as scur0911. Freeze runtime under outputs/experiments/
missing_search_20261214/runtime, source guard checked at job start. Export
PERFORMANCE_RUNTIME for E7_performance.job benchmark CONFIG; FLASH_RETR_RUNTIME
for E10_flashretrieve.job CONFIG. Keep original mutable files backed up, no Git
reset/pull or scratch clone. Isolated Flash optional env unchanged. Submission
receipt under results/E7/missing_search_submission_20261214 records exact args,
configs, source hashes and job IDs; shared copy in predictions/E7/. Each native
run saves results/E7/<run_name>, Flash results/E10/<run_name>, copied to matching
shared predictions directories. Logs outputs/slurm/%x-%j.out. Plot from JSONs
later. Allocation ceilings total9GPU-hours; elapsed consumption may be smaller.
