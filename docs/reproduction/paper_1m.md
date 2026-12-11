# Original CSRv2 corpus reproduction

The author-supplied builder is preserved byte for byte under
`src/csrv2_repro/performance/csrv2_corpus/`, with its SHA256 in `SOURCE.json`.
Our `scripts/prepare_paper_corpus.py` executes that recipe and converts its output
into an ordered encoding manifest. `scripts/verify_paper_corpus.py` independently
checks raw source files, exact text/IDs/order, quotas and seeded sampling.

## Corpus

The recipe joins nonempty title/text fields, deduplicates each full source corpus,
assigns largest-remainder proportional quotas, samples with seed42, replaces
cross-source duplicate texts and shuffles the selected documents. It uses full
corpora, including Climate-FEVER, rather than hard-negative subsets.

Completed build30270195 and independent audit30273403 establish:

- 1,000,000 distinct document texts and47,235queries from11sources.
- Climate-FEVER contributes882,371documents;13cross-source duplicates replaced.
- Manifest SHA256 `b1fe4031bb2795843ef8a20ef3310d7e5c593809aae89252e63c1de4aedf24b7`.
- All6,138,677canonical source documents, quotas and1Mselected/shuffled records
  independently reconstructed from frozen source downloads. Original builder
  SHA256 `bab6aa7bc0f07c9a36e2b027e394c3442c10123d3d1d2f200d09e0d39b5aec2c`.
- Nine documents contain source-inherited replacement characters; no conversion
  corruption was introduced. Texts are untruncated in the manifest.

Shared corpus root:
`/scratch-shared/scur0933/csrv2/predictions/E7/artifacts/paper_1m/`.
Original files are in `source/`; ordered four-field input is
`inputs/manifest.jsonl`, with verification receipts alongside it.

```bash
sbatch jobs/snellius/E7_paper_corpus.job
sbatch jobs/snellius/E7_paper_corpus_audit.job
```

The mixed collection is for timing. No qrels, relevance/Pareto or exact original
sample-ID claim is made. MS MARCO remains the quality/latency collection.

## Encoding

Configs are in `configs/performance/paper/`. `encoding_dense.toml` encodes Qwen
once for full Qwen and every MRL width; `encoding_csrv2.toml` encodes the released
CSRv2 with checked merged LoRA, applying SAEk2 and saving adapted pre-SAE vectors
for every future sparse width. `encoding.toml` describes the combined artifact.

Pinned model/base/tokenizer revisions, FP32/highest, left padding, batch8,
512-token cap, manifest order, source-task query instructions and no document
instruction are explicit assumptions; the corpus attachment does not specify
all encoder settings. These differ from the historical unmerged MS MARCO run.
The merge is verified before warm-up; artifact identity prevents accidental
reuse of an unmerged encoding. All252adapter wrappers were merged/removed in
pilot30276084, with maximum embedding difference2.72e-7. The pilot also checked
real mixed prompts, full8x512 memory, partial batches, markers and save/resume.

See [performance commands](e7.md) for per-model encoding, bounded preflight and
CPU join. The two independent writers use `embeddings_fp32_merged_dense/` and
`embeddings_fp32_merged_csrv2/`; the CPU join hard-links verified arrays into
`embeddings_fp32_merged/`. It preserves per-model provenance and raw journals.

Original jobs30279354/30279355 reached72h and continuations30458094/30458105
completed. Join30458106 succeeded. All committed timings span both allocations
and count each batch once. Document encoding was138686.230s Qwen/MRL and
138735.586s mergedCSRv2. Those inference-wall sums include tokenization/transfers/
forward/pooling/SAE and exclude model loading, merging, queries, warm-up, validation,
disk writes and queue time. Killed sessions require original Slurm accounting
for total execution time; inference sums are independently retained in journals.

## Scoring and reports

`reproduce.toml`: full Qwen, MRL and original CSRv2kernel at k2/4/8/16/64,11cases.
`native_scoring.toml`: nativeSpMM/SpGEMM at the same five widths,10cases.
Both use one1M block,512queries/batch,100warmups,2000measurements, FP32/highest,
scoring only. SpMM uses a contiguous dense query operand. Separate workers prevent
the original global sparse override from contaminating native or dense cases.
The original kernel records internal scoring and preparation-included operator
time from the same calls; top10 is excluded from both. Preserve all raw timings,
marker calibration, correctness probes, memory and explicit resource failures.

Completed30469655:11/11cases. Completed30469656:9/10cases; SpGEMM k64 failed
inside cuSPARSE with insufficient resources. No smaller block or alternative
method substitutes for that missing point. Paper timing is ms per512-query
batch according to the email correction. FullQwen width2560 differs from the
paper4096-wide reference.

Notebook: `notebooks/paper_reproduction.ipynb`, encoding comparison withTable15,
all scoring implementations and Table16 comparison. Small results:
`results/E7/paper_1m_encoding/`, `paper_1m_reproduce/`, `paper_1m_native_scoring/`;
shared copies under `predictions/E7/`. Logs in `outputs/slurm/`. Submission,
resume and frozen source receipts remain in results/shared scratch and Git history.
