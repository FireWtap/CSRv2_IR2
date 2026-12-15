# SPLADEv3 on the frozen MS MARCO 1M subset (D-041)

Encode the same 1M documents and 6,980 queries used by the Qwen/CSRv2 scoring
experiment. This is an extension on the custom subset, not full-collection
leaderboard evaluation or a reproduction of the paper's MTEB SPLADE table.

Pinned checkpoint: `naver/splade-v3`, revision
`fdfeceb91d7b9de7985b38addd3ba9f53a59a355`. FP32, right padding, 512-token limit,
batch 8, raw text, complete positive vocabulary weights (30,522 coordinates).
No instruction, normalization, TopK pruning or training. Future evaluations use
native dot products; derive k=2,4,8,16,32,64 and the unpruned case from this cache.

```bash
mkdir -p outputs/slurm
sbatch jobs/snellius/E10_splade_encoding.job
```

One A100, 4h cap. First check direct query/document inference against dense
output, a 512-token batch, partial batches, CSR disk roundtrip and resume. A
seeded 2,048-document sample estimates compute throughput; abort before the
full pass if projected document compute exceeds 3h. This estimate excludes
output I/O, so it is not a promised completion time.

Artifacts: `/scratch-shared/scur0933/csrv2/predictions/E10/artifacts/msmarco_1m_spladev3_fp32/`.
`query/` and `document/` contain ordered CSR `.npz` shards of at most 4,096 rows.
Each matching JSON commits original IDs, row offset, matrix hash, nonzero count
and raw batch samples. Resume verifies committed hashes, IDs and shapes; an
uncommitted payload is recomputed. `identity.json` guards checkpoint/protocol
reuse; `manifest.jsonl` preserves input text and order; `metadata.json` marks
successful completion. A small `resume_check/` is separate from production data.
The pinned checkpoint leaves pooling width null until its first forward. The
loader checks the MLM vocabulary width first, then validates concrete output
dimensions after encoding; it does not change checkpoint weights or pooling.

Small results: `results/E10/msmarco_1m_spladev3_encoding/{preflight,encoding}.json`,
copied on exit to the same run name under shared `predictions/E10/`.
Logs: `outputs/slurm/E10_spladev3_encoding-<job>.out`.

Synchronized batch wall timers include tokenization, device transfer, MLM,
SPLADE pooling and GPU sparse conversion. CUDA hooks separately record MLM
and pooling stream intervals. CPU export and disk writes occur after the batch
timer; invocation elapsed time includes loading/checks/writes. These marked
encoding measurements are operational records, not a Table 15 reproduction.
This job does not run retrieval, compute accuracy or modify the existing Qwen/
CSRv2 arrays. Plotting belongs in the MS MARCO notebook after evaluation.

## Scoring and quality sweep (D-045)

The existing benchmark runner reads the verified sparse shards via
`performance/splade.py`. Derive caps k=2,4,8,16,32,64 with deterministic
weight-descending/feature-ID-ascending selection; keep an additional unpruned
case. No normalization or repeated encoding. Query vectors remain logically
30522-dimensional; documents remain compressed CSR throughout preparation.

```bash
mkdir -p outputs/slurm
sbatch --job-name=E7_spladev3_scoring --time=01:00:00 \
  jobs/snellius/E7_performance.job benchmark \
  configs/performance/msmarco/spladev3_scoring.toml
```

Match the previous Pareto protocol: A100 40GB, FP32/highest, one 1M block,
512 queries, 100 warmups, 2000 scoring observations, full-size preflight and
reported marker calibration. Native sparse-document x contiguous-dense-query
scoring includes output allocation; format conversion and TopK pruning are
outside scoring timing. Top-10 is evaluated separately, on all 6980 queries,
with original qrels and canonical ties. Actual mean/max nnz and zero rows are
saved for queries and documents. Full SPLADE is labelled `spladev3_full`;
other quality artifacts are `spladev3_k2`, etc. No backend substitution.

Small results: `results/E7/msmarco_1m_spladev3_scoring/`. Per-query JSONL rankings:
shared `predictions/E7/msmarco_1m_spladev3_scoring/rankings/`. The wrapper copies
small results to shared scratch on exit; existing MS MARCO results stay intact.
Job 29929160 completed all seven cases in 23m46s. Independent CPU verification
checked 488600 retrieved IDs and all 14000 timing observations; MRR/nDCG agree
with pytrec_eval within 9.11e-15. The report notebook now uses Qwen, MRL,
CSRv2 native SpMM and SPLADEv3 native SpMM in one scoring-quality Pareto.
The author kernel appears only in the latency/backend comparison and its
separate preparation-cost figure, not in this Pareto (D-047).
