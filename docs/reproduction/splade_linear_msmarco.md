# Samuele's SPLADE-style linear head on MS MARCO 1M

D-072 supersedes the earlier scoring-only preparation. Evaluate the missing `linear_splade` head;
CSRv2-linear already exists in `msmarco_1m_linear_scoring`. No new training,
encoding, custom scorer or existing-baseline rerun.

Source: `codex/E5-E10-E11-expanded-k` commit1dc1c28, model_handoff.md/manifest.json.
Selected E11 trial2, lambda_q=lambda_d0.01, validation-best epoch128. This is a
SPLADE-style **latent Qwen adapter**, not lexical SPLADEv3 or an identical
training objective/model-selection recipe to CSRv2-linear.

Input: original cached Qwen3-Embedding-4B FP32 unit vectors, dimension2560,
same MS MARCO query-only prompt protocol as previous CSRv2-linear. Training
used task prompts on both roles; this transfer protocol is distinct and
unchanged from that previous run. Output10240 latent coordinates;
`log1p(ReLU(Wx+b))` then positive TopK preserving feature IDs. Raw dot product,
**no output L2 normalization**.

Config: `configs/performance/msmarco/splade_linear_search.toml`.
Same1M original documents/6980queries/qrels, one full corpus block,
k2/4/8/16/32/64, FP32/highest, cuSPARSE SpMM with contiguous dense query operand,
B512/100warmups/2000timed batches. Existing calibrated CUDA markers/wall/memory/
correctness machinery. Projection, operand preparation, checks and canonical
MRR@10/nDCG@10 (allqueries, quality batch32) outside retrieval timing. Top10 is **included in latency**; all-query
canonical relevance is evaluated separately after timing.

Portable source archive:
`/scratch-shared/scur0933/csrv2/predictions/Niccolo handoff/selected-three-models-20261205.tar`.
Pin published archiveSHA6964b97d…, portableSHA06d1532d… and originalSHA9b915fbe…
in config. Read safe tensors/canaries directly, never unpickle original
checkpoint or extract/execute archive code. Verify all six budget canaries.

CPU fixture tests cover formula/raw scale, chunk assembly, worker integration
and corruption. SSH recovered during preparation: archive/portable/original
checkpoint identities and all six real CPU canaries verified (max error0.0),
manifest/qrel hashes checked. Published path contains a space. Existing
FlashRetrieve optional environment/pinned source hashes verified as well
(torch2.7.0+cu126). Use the source-guarded runtime for the authorized seven-sweep submission.
GPU correctness/memory gates remain inside the allocation before timing.

Command (oneA10040GB/18CPUs,max90min; frozen runtime exported at submission):

```bash
mkdir -p outputs/slurm
sbatch --job-name=E7_splade_linear --time=01:30:00 \
  jobs/snellius/E7_performance.job benchmark \
  configs/performance/msmarco/splade_linear_search.toml
```

Results: `results/E7/msmarco_1m_splade_linear_search/` (summary/rawcases/quality),
copied by existing wrapper to matching shared `predictions/E7/`. Rankings in
that shared run's `rankings/`. Logs `outputs/slurm/%x-%j.out`. Plot from JSONs
later. Both compare complete top10 search; native CUDA scoring/selection phases are retained.
