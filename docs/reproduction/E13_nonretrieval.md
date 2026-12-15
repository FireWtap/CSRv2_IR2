# E13 non-retrieval training for Table 1

Overleaf revision `73d8897`, file `tables/table3_full.tex`, defines five non-retrieval
families and budgets 2, 4, 16, 64 and 2560. Each method gets one new head per family
on frozen Qwen3-Embedding-4B. The native MRL row is a separate baseline. The new
numbers are experimental extensions. The paper columns have no matching published
targets in this table.

## Evaluation units and splits

The audit counts rows after the pinned MTEB 1.38.39 transformations. Each training
count excludes overlap. Reranking rows are queries with their candidates. STS and
pair classification rows are sentence pairs. Clustering counts include repeated
appearances and precede MTEB's evaluation subsampling and bootstrapping.

| Family | Tasks | Training rows | Evaluation rows | Evaluation split | Metric ×100 |
| --- | ---: | ---: | ---: | --- | --- |
| Classification | 10 | 184,788 | 50,610 | Official test | Accuracy |
| Clustering | 8 | 256,977 | 64,140 | Grouped holdout | V-measure |
| STS | 10 | 6,849 | 24,397 | Official test | Cosine Spearman |
| Pair classification | 2 | 47,685 | 30,224 | Grouped holdout | Cosine AP |
| Reranking | 3 | 16,236 | 7,345 | Official test | MAP |

Where a family has training data, use only its native training splits. All ten
classification tasks, STS12, STSBenchmark, STS22.v2 and StackOverflowDupQuestions
supply training rows. The other seven STS tasks and two reranking tasks measure
transfer within their family. Classification probes also use the filtered train
pool. Removing shared text can change the probe sample compared with E9.
No validation examples are used for fitting or checkpoint selection.

Clustering and pair classification lack official training rows. D-039 assigns
20% of unique groups to evaluation with seed 42, rounded up. The eight clustering
tasks group repeated titles. BioRxiv and MedRxiv also align title and abstract
rows across tasks. TwitterURLCorpus groups connected pairs by both endpoints.
SprintDuplicateQuestions has a single connected component, so the split groups
first sentences and discards training pairs touching held-out text. This leaves
6,175 Sprint training pairs, just 42 positive, compared with 10,414 positives
from TwitterURLCorpus. **Keep the two grouped holdouts distinct from the original
E9 full-test results.** Re-score comparators on the same holdouts before a direct
comparison. Do not mix protocols in a six-family average.

The checks compare normalized text across all tasks within each family, including
reranking candidates. They cannot rule out semantic duplicates or prior exposure
during Qwen pretraining. See [the split audit](../../results/E13/splits.json) for
source revisions, prompt digests, example counts and partition hashes.

## Runs

| Family | Qwen encoding | CSRv2-linear | Linear MRL | Linear SPLADE |
| --- | --- | ---: | ---: | ---: |
| Classification | 30620245, 30620246, 30620247 | 30620495 | 30620496 | 30620497 |
| Clustering | 30620366, 30620367, 30620369, 30620370 | 30620509 | 30620510 | 30620514 |
| STS | 30620243 | 30620486 | 30620488 | 30620489 |
| Pair classification | 30620244 | 30620490 | 30620493 | 30620494 |
| Reranking | 30620248, 30620249 | 30620498 | 30620507 | 30620508 |

Each training job waits for all the encoding jobs in its row. Encoding uses
`2c54d62`, training and evaluation use `f66079b`. The [configuration](../../configs/E13_nonretrieval.toml)
and D-040 specify fresh seed 1227 weights, 128 epochs and fixed final selection.
The three heads use different objectives and numbers of updates as detailed in
[preflight](../../results/E13/preflight.json). CSRv2-linear uses the E5 author
loss with weight decay zero. Linear MRL uses the joint E10 prefix objective.
Linear SPLADE uses the E11 latent projection with a FLOPS penalty.
Evaluation uses the metric in the table for all three heads.

The scratch directory is `$SCRATCH_ROOT/E13`. The path
`runs/<manifest_sha256>/<training_commit>/<method>/` contains an optimizer
checkpoint every eight epochs, `final.pth`, `training.json` and `evaluation.json`.
The corresponding `results/E13/<family>/train.json` gives the manifest, commit
and method identifiers. Logs are under `outputs/slurm/E13-*.out`.

After all training and evaluation jobs succeed, CPU job 30620538 verifies 15
checkpoint hashes, 495 task scores and 75 means. It writes the per-family JSON
summaries and `results/E13/table1_nonretrieval.csv`. No Overleaf edits are automatic.

## Reproducing the input audit

Use a fresh scratch root with the pinned Qwen files under `E13/qwen`. The model
hashes are in `results/E10/targeted/recovery_inputs.json`. The data preparation
command can populate the pinned Hugging Face cache on a network-enabled login node.

```bash
source jobs/snellius/env.sh
export E13="$SCRATCH_ROOT/E13" HF_HOME="$SCRATCH_ROOT/E13/hf"
export PYTHONPATH="$PWD/src" PYTHONHASHSEED=0
uv run --frozen --no-sync python -m csrv2_repro.e13_data
uv run --frozen --no-sync python scripts/audit_e13.py
uv run --frozen --no-sync python scripts/preflight_e13.py
uv run --frozen --no-sync python -m pytest -q tests/test_e13.py
```

Submission records protect against duplicate launches. The jobs already listed
above require no manual follow-up to start. On a failed prerequisite, Slurm
cancels the affected dependents. Inspect the failed job's log before resubmitting.
