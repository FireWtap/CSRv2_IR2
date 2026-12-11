# MS MARCO 1M evaluation manifest (D-036)

Prepared locally on 2026-11-25 without encoding, training or GPU use.
The input is official MS MARCO v1 passage dev/small. This is a custom 1M subset,
not a replacement for full-collection leaderboard evaluation.

## Fixed selection policy

Keep all 6,980 dev/small queries and their 7,437 positive relevance judgments.
Include all 7,433 distinct relevant passage IDs, then uniformly sample 992,567
other IDs without replacement from the full 8,841,823-passage collection.
Use NumPy PCG64 seed 42. No model/BM25 filtering, training or synthetic repeats.
Preserve original text/IDs; queries use numeric-ID order, passages use original
collection order. Naturally identical texts are retained as distinct IDs; this
particular sample contains no exact repeated passage texts.

The source ID range is verified in full before publication. Every selected text
is independently compared with the source during validation. All known relevant
passages remain searchable. Unjudged background passages are not asserted to be
nonrelevant. Scores may increase when competing passages are removed; do not
compare the absolute metrics directly to full-collection papers.

## Script and outputs

The policy lives in `scripts/prepare_msmarco_corpus.py::select_documents`.
Only source/output paths and verification are CLI options; the 1M protocol is
fixed in the script rather than introducing multiple presets.

```bash
uv run --frozen python scripts/prepare_msmarco_corpus.py \
  --source outputs/msmarco/source \
  --output outputs/performance/manifests/msmarco_1m

# This succeeds against the generated dataset; generation refuses to overwrite it.
uv run --frozen python scripts/prepare_msmarco_corpus.py \
  --source outputs/msmarco/source \
  --output outputs/performance/manifests/msmarco_1m --verify-only
```

The source directory contains `collection.tsv`, `queries.dev.small.tsv` and
`qrels.dev.small.tsv` from the official archive. The archive URL is
https://msmarco.z22.web.core.windows.net/msmarcoranking/collectionandqueries.tar.gz
and its reference MD5 is `31644046b18952c1386cd4564ba2ae69`, as recorded by
ir_datasets. Its three input payloads were also checked independently against
the extracted files. The small qrels URL is the same directory plus
`qrels.dev.small.tsv`.

| File | Content |
|---|---|
| manifest.jsonl | 6,980 queries followed by 1M passages; id/text/role/task |
| qrels.json | Original query-ID to passage-ID relevance map |
| qrels.tsv | Byte-identical official small-dev judgments |
| passage_ids.txt | Sorted selected original passage IDs |
| metadata.json | Input/output hashes, policy, seed, source and script identity |
| validation.json | Counts, complete relevant coverage, text checks and character lengths |

The bundle is about 408 MiB. Files live in gitignored outputs/, not Git.
Small independent checks are in `results/E10/msmarco_1m_preparation/`:
`archive_input_validation.json` and `pipeline_check.json`.

## Encoding handoff

`configs/performance/msmarco/encoding.toml` pins both expected counts and the manifest SHA256.
The shared destination is
`/scratch-shared/scur0933/csrv2/predictions/E7/artifacts/msmarco_1m_inputs/`.
The separate encoded artifact will use sibling `msmarco_1m_fp32/`.
For local format validation only, override the manifest path in memory; do not
load the checkpoint or invoke an encoding forward just to validate the dataset.

The real performance input reader has checked all rows and resolved the explicit
query/document prompts successfully. Before a GPU job, copy the bundle to the
configured shared destination and verify the manifest hash. Then perform the
separate GPU encoding preflight and budget review. Manifest validation does not
claim to validate CUDA timing hooks or the full 4B encoder on this hardware.

Snellius SSH refused connections during preparation, so the generated bundle and
reports currently remain local. No cluster job was submitted.

## Missing complete-search Pareto points (D-066)

Reuse the existing quality scores and completed one-1M-block search sweeps.
Only two new configs are needed: `configs/performance/msmarco/linear_search.toml` (six caps)
and `configs/performance/msmarco/spladev3_full_search.toml` (one unpruned case, `ks=[]` and
`include_unpruned=true`). Both use the existing benchmark runner, native SpMM
and `contiguous_topk`, FP32/A10040GB/B512/100 warmups/2,000 measurements.
Total timing includes query preparation, scoring, layout copy, top10 and merge;
normalization/head projection and artifact reads stay outside the timer.
Phase markers/calibration, preflight correctness and VRAM checks are unchanged.
Neither config contains qrels, so no quality or encoding is rerun. Results go
to `results/E7/msmarco_1m_linear_search/` and
`results/E7/msmarco_1m_spladev3_full_search/`, with shared copies under
`/scratch-shared/scur0933/csrv2/predictions/E7/` and logs in `outputs/slurm/`.
Submit separate one-A100 allocations capped at 90 and 30 minutes respectively.
The frozen runtime and submission receipt live under
`outputs/experiments/pareto_completion/` and
`results/E7/pareto_completion_submission_20261207/`.

Submitted 7 December 2026: **30340721** (linear, 90-minute cap) and
**30340722** (SPLADE Full, 30-minute cap), initially PENDING for priority.
41 local and 41 Linux tests passed, with one CUDA-only skip; source/input/head
checks passed before submission. Timed GPU correctness remains gated by each
job's preflights. The two jobs add exactly seven cases, not another full sweep.
