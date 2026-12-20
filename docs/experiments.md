# Collecting new measurements

The [CPU instructions](../README.md) rebuild the report from its measurement archive. This guide describes the original experiments and the dependencies for collecting fresh observations. A Slurm submission returns a job ID immediately. Wait for successful completion of each stage before consuming its outputs, except where the launcher wires the dependencies itself.

## Trace a result to its inputs

| Report item | Source runs | Computation and checks |
| --- | --- | --- |
| Table 1 | E1, E2, E6b, E9, E5 and E13 | Average scores within each of six families, then average the six means. E9 rounds family means before the final average. E13 retains full precision. |
| Table 2 | E10, E5 and E11 expanded budgets | Mean held-out nDCG@10 × 100 across eight tasks. Compare with full-test scores in `adapter_scores.csv`. |
| Figure 1 | E7 Mixed 1M on A100 | Average 2,000 batches of 512 after 100 warmups. Separate the CSRv2 scoring kernel from preparation. The failed SpGEMM case at 64 stays missing. |
| Table 3 and Appendix D | E7 MS MARCO scoring, DAS-6 quality and transfer | Canonical FP32 nDCG@10 for 6,980 queries. Resample paired query differences 5,000 times with seed 1227. Compare dense width 2k with sparse cap k at 8k bytes per passage. |
| Figure 2 and Tables 4–5 | DAS-6 search, quality, transfer and feature counts | Dense GEMM, SpGEMM, GPUSparse and FlashRetrieve at batch 512. Device and host rates use different clocks. Compare postings before skipping with mean active counts. |
| Figure 3 | DAS-6 exact, inverted and HNSW sweeps | Use median single-query latency, MRR@10 and at least 95% score recall. Keep confirmation runs separate. Two additional low-budget HNSW points show the effect of reducing k. |
| Figures 4–5 and Table 6 | E12 MTEB analysis, projection and cross-collection transfer | Compare shared-feature counts and control pairs, within-task coherence, cross-collection similarity, unused dimensions and replacement of the 100 most frequent features. |
| Table 7 | DAS-6 quality for both training collections | Evaluate selected checkpoints at identical budgets. Include the additional SPLADE-linear model trained for 243,456 updates. |

The [table functions](../src/csrv2_repro/report/tables.py), [CPU selection](../src/csrv2_repro/report/cpu.py), [plot functions](../src/csrv2_repro/report/figures.py) and [verification checks](../src/csrv2_repro/report/validation.py) are shared with the notebooks. The paper's original comparison values come from the typeset Table 1. Only the reproduced columns are counted in verification.

### Requirements and conventions

Use a Git checkout with both submodules, Python 3.11 and `uv.lock`. The ZIP is sufficient for CPU replay. Model inference needs access to pinned Hugging Face snapshots and MTEB datasets. For MS MARCO use the official passage-ranking TSVs under their dataset terms. Weights, corpora and full prediction archives are external. One FP32 matrix of a million 2,560-dimensional passages takes about 10.24 GB before indexes, queries or caches. Plan scratch space for multiple matrices and checkpoints.

Run the following on a Snellius login node. The setup script installs uv if needed, initializes the submodules, syncs the environment and creates `outputs/slurm`. The default scratch directory is `/scratch-shared/$USER/csrv2`. Set `SCRATCH_ROOT` before sourcing the environment to use another absolute path.

```bash
bash jobs/snellius/setup_env.sh
source jobs/snellius/env.sh
rev=$(git rev-parse HEAD)
git submodule status
```

CSRv2 should start with `3b2d4d2` and GPUSparse with `92bb87b`. Keep both checkouts read-only. Our loaders resolve `${SCRATCH_ROOT}` inside TOML paths, with local fallback `outputs/`. Cluster jobs use CUDA 12.6 for kernel builds. Pre-cache dependencies on a network-enabled node for offline jobs. Store credentials outside the checkout.

**Reference identities.** Some profiles include a timestamped experiment path, selected epoch or SHA-256 for a specific artifact. These protect comparisons that use existing checkpoints. For a fresh run, give it a new directory, verify its dataset, model, split and shapes, then bind dependent profiles to the actual paths and digests. Preserve that configuration in a commit and refresh `rev` before submitting jobs that check the source tree. Exact reference checks can reject newly trained weights even with the same seed. A new measurement needs its own provenance. Keep the report archive unchanged.

## 1. MTEB baselines

E1 uses the 2,560-dimensional Qwen model. E2 truncates its embeddings and normalizes again for cosine search. E6b loads the released CSRv2 checkpoint. These are FP32 runs with the original retrieval instruction applied to both queries and documents. The task list lives in [common.py](../src/csrv2_repro/common.py).

For a single-task GPU check, use a separate checkout or fresh run names so partial scores stay separate from the complete runs.

```bash
uv run --frozen python -m csrv2_repro.e1_dense_backbone --config configs/E1_dense_both.toml --dtype float32 --tasks NFCorpus
uv run --frozen python -m csrv2_repro.e2_mrl --config configs/E2_mrl_both.toml --dtype float32 --tasks NFCorpus --cache-only --ks 2 4 16 64 2560
uv run --frozen python -m csrv2_repro.e0_released_ckpt --config configs/E6b_released_ckpt.toml --dtype float32 --tasks NFCorpus
```

The complete retrieval passes take hours on an A100. E2 can reuse E1's cache. E9 evaluates the remaining 33 tasks across five families. The E9 launcher submits one dense, one released and one dependent MRL job per family.

```bash
sbatch --export=ALL,DTYPE=float32,PART=both jobs/snellius/eval8_E1_E2_E6b.job
sbatch --export=ALL,DTYPE=float32,PART=e6b jobs/snellius/eval8_E1_E2_E6b.job
uv run --frozen python scripts/prefetch_E9.py
bash scripts/submit_E9.sh
```

For the five separately trained CSRv2-linear heads see [E13 non-retrieval](reproduction/E13_nonretrieval.md). Clustering and pair classification use grouped holdouts for the learned heads. Their E9 baselines use the original tests. Treat the six-family mean as descriptive.

## 2. Train and evaluate the MTEB adapters

After the full E1 cache exists, build the [query splits](reproduction/splits.md), missing vectors and [indexed training dataset](reproduction/training_data.md). E3 reuses the full corpus. Five tasks use seeded 80/20 partitions of test query IDs. This creates training overlap in the full-test comparison. Table 2 uses only protected queries. The [upstream audit](reproduction/upstream_training.md) explains the group-label mismatch. The local loader constructs positive groups from relevance judgments.

```bash
uv run --frozen python -m csrv2_repro.prepare_splits
export PREPARED_QUERIES=$(uv run --frozen python -m csrv2_repro.e3_missing_queries --prepare-only)
sbatch --export=ALL jobs/snellius/E3_prep.job
```

Check for 240,884 documents, 13,756 train queries and 824 validation queries. E3 prepares an evaluation index at `$SCRATCH_ROOT/evaluation/matched243k_preflight/index.json`. E5 uses seed 1227, weight decay zero and a shared head annealed from 64 to 2. E10 searches three learning rates and two temperatures on NFCorpus. E11 searches three FLOPS coefficients on NFCorpus and FiQA2018. A fresh E3 build provides both validation shards.

```bash
index="$SCRATCH_ROOT/evaluation/matched243k_preflight/index.json"
runs="$SCRATCH_ROOT/heads/$rev"
mkdir -p "$runs"
uv run --frozen python scripts/preflight_e11.py
sbatch jobs/snellius/E5_author_seed.job "$rev" configs/E5_control_wd0.toml "$runs/csr" "$index"
for i in 0 1 2 3 4 5; do
    sbatch jobs/snellius/E10_linear_mrl.job "$rev" "$runs/mrl" "$i"
done
for i in 0 1 2; do
    sbatch jobs/snellius/E11_splade_adapter.job "$rev" "$i" configs/E11_splade_adapter.toml "$runs/splade"
done
export MATCHED_ROOT="$runs/matched"
sbatch jobs/snellius/E11_splade_adapter_matched243k.job "$MATCHED_ROOT"
```

After the trials succeed, evaluate each selected checkpoint.

```bash
sbatch jobs/snellius/E10_linear_mrl.job "$rev" "$runs/mrl" evaluate
sbatch jobs/snellius/E11_splade_adapter.job "$rev" evaluate configs/E11_splade_adapter.toml "$runs/splade"
```

The original selections were E5 final epoch 128, E10 trial 5 epoch 40 and E11 trial 2 epoch 128. For the expanded evaluation, set [three_models_expanded_k.toml](../configs/three_models_expanded_k.toml) to the audited index including its internal `sha256`, checkpoint paths and file hashes, selected epochs and corresponding `reference_summary` files. The summaries are `csr/evaluation/summary.json`, `mrl/evaluation/summary.json` and `splade/evaluation/best/summary.json` below `$runs`. Commit this configuration before submission.

```bash
rev=$(git rev-parse HEAD)
sbatch jobs/snellius/three_models_expanded_k.job "$rev" "$runs/expanded"
```

After completion collect the sweep and export the three [portable inference heads](reproduction/model_handoff.md).

```bash
uv run --frozen python scripts/collect_expanded_k_results.py --config configs/three_models_expanded_k.toml --root "$runs/expanded"
export CSRV2_HEADS="$SCRATCH_ROOT/handoffs/selected-three-models-20261205"
uv run --frozen python -m csrv2_repro.selected_model_handoff --config configs/three_models_expanded_k.toml --output "$CSRV2_HEADS"
```

## 3. Mixed 1M and MS MARCO

Mixed 1M measures encoding and scoring. Prepare the collection first, finish both encodings, then combine the outputs. Run each scoring command after the join. The two encoder jobs can be resumed from their verified caches. The original dense encoding took about 38.5 GPU hours, longer than a single job allocation.

```bash
sbatch jobs/snellius/E7_paper_corpus.job
# After corpus preparation
sbatch jobs/snellius/E7_performance.job encoding configs/performance/paper/encoding_dense.toml
sbatch jobs/snellius/E7_performance.job encoding configs/performance/paper/encoding_csrv2.toml
# After both encodings
sbatch jobs/snellius/E7_encoding_join.job
# After the join
sbatch jobs/snellius/E7_performance.job reproduce configs/performance/paper/reproduce.toml
sbatch jobs/snellius/E7_performance.job benchmark configs/performance/paper/native_scoring.toml
```

MS MARCO uses a separate manifest, binary relevance judgments and an instruction on queries only. Set `TSV` to the directory containing `collection.tsv`, `queries.dev.small.tsv`, `qrels.dev.small.tsv`, `queries.train.tsv` and `qrels.train.tsv`. Use a new target path. The builder checks coverage and preserves the 6,980 dev queries and their positives.

```bash
art="$SCRATCH_ROOT/predictions/E7/artifacts"
base="$SCRATCH_ROOT/msmarco_train_linear"
uv run --frozen python scripts/prepare_msmarco_corpus.py --source "$TSV" --output "$art/msmarco_1m_inputs"
uv run --frozen python scripts/prepare_msmarco_train_inputs.py --source "$TSV" --output "$base/inputs"
sbatch jobs/snellius/E7_performance.job encoding configs/performance/msmarco/encoding.toml
sbatch jobs/snellius/E10_splade_encoding.job
for i in 0 1; do
    sbatch jobs/snellius/E7_performance.job encoding "configs/performance/msmarco/train_$i.toml"
done
```

Once the matrices are complete, run the scoring control and merge the training shards. The two `*_shard.bin` files store one assignment bit per numerically sorted judged ID. The builder checks both manifest digests before publishing the reconstructed input directory.

```bash
sbatch jobs/snellius/E7_performance.job benchmark configs/performance/msmarco/scoring.toml
uv run --frozen python scripts/prepare_msmarco_training.py --base-dir "$base" \
    --bg-inputs "$art/msmarco_1m_inputs" --bg-docs "$art/msmarco_1m_fp32/dense_document.npy"
```

The seeded split reserves 5,000 judged training queries for validation and retains 497,939 for training. Query identities are disjoint from dev.small. There are 307 shared judged passage IDs across training and development. CSRv2-linear also draws passage rows judged relevant to validation queries. Only training queries supply supervision. Run the following on a GPU with the merged arrays available.

```bash
uv run --frozen python -m csrv2_repro.msmarco_train --base-dir "$base" --model csrv2_linear \
    --batch-size 256 --anneal-epochs 32 --out-dir "$base/runs/csrv2_linear_rowshuffle_bs256_pat50"
for model in linear_mrl linear_splade; do
    uv run --frozen python -m csrv2_repro.msmarco_train --base-dir "$base" --model "$model" \
        --batch-size 128 --out-dir "$base/runs/${model}_bs128_pat50"
done
```

All three runs use seed 1227 and patience 50. The reported selections were epochs 23, 14 and 354 respectively. Check each `metadata.json` and `head.safetensors` before benchmarking. [rq2.py](../src/csrv2_repro/performance/rq2.py) pins the original head and dense array hashes to prevent accidental substitution.

## 4. Search on DAS-6

The original GPU comparison requires an RTX A6000 with 48 GB. CPU jobs require a dedicated EPYC 7402P with 24 physical cores. The checks intentionally enforce these machine identities. Different hardware needs a separate experiment profile. FlashRetrieve uses FP16 passage weights, FP32 queries and its returned rankings. The other GPU curves use the canonical FP32 quality reference. `gpu_rates.csv` retains the host-inclusive clock alongside device throughput.

On the staging machine set `DAS6_ROOT` to an absolute path **on the target machine**. The first script prepares 25 search profiles from [the pinned settings](../configs/performance/das6/). Run the second after exporting the MTEB heads and matched-step checkpoint. It prepares 14 transfer profiles and verifies the matched head against the E11 evaluation summary.

```bash
export DAS6_ROOT="/var/scratch/$USER"
uv run --frozen python scripts/rq2_das6/stage.py
uv run --frozen python scripts/rq2_das6/transfer_stage.py
```

Use a new staging directory for a new run. On DAS-6, place the following inputs under `$DAS6_ROOT`. Preserve directory contents and check file hashes after transfer.

| Location | Required contents |
| --- | --- |
| `csrv2_e11/` | `msmarco_1m_inputs`, `msmarco_1m_fp32`, `msmarco_1m_spladev3_fp32`, `selected-three-models-20261205`, writable `tmp`, and a Git checkout with `uv sync --frozen` under `CSRv2_IR2` |
| `msmarco_train_linear/runs/` | The three in-domain model directories including metadata and weights |
| `rq2_id18/` | Contents of `outputs/rq2_das6`, the GPUSparse checkout under `third_party/GPUSparse` and [FlashRetrieve](https://github.com/seanmacavaney/flash-retr) revision `09c57dbaf3277adbf543a9d6883993f1b75d551e` under `flash/` |
| `rq2_transfer18/` | Contents of `outputs/rq2_transfer`, including the matched-step head |

Install FlashRetrieve together with its optional dependencies on the target machine.
Run this from the checkout on a node with network access before the smoke test.
The target path keeps the optional dependencies separate from the locked project environment.

```bash
uv pip install --python .venv/bin/python --target "$DAS6_ROOT/rq2_id18/flash" \
    -r src/csrv2_repro/performance/flash_retrieve/requirements.txt
```

Save the source revisions from the staging checkout. Run these commands on DAS-6, with `rev` set to the staging Git commit and `upstream` to the CSRv2 submodule commit. Check the smoke job before submitting quality jobs. Complete quality runs before using their FP32 codes for the search jobs. Submit the extra Seismic sweep after the CPU baselines.

```bash
cd "$DAS6_ROOT/rq2_id18"
sha256sum --quiet -c receipts/runtime.sha256
sbatch tools/smoke.job
# After smoke tests
for rep in linear_mrl native_mrl csrv2_linear linear_splade; do
    sbatch tools/gpu.job "${rep}_quality"
done
# After quality checks
bash tools/submit.sh native
bash tools/submit.sh flash
sbatch tools/gpu.job spladev3_flash_k2_b512
for rep in linear_mrl csrv2_linear linear_splade; do
    sbatch tools/cpu.job "$rep"
done
sbatch tools/qwen_flat.job
# After the CPU baselines
bash tools/seismic19_submit.sh "$rev" "$upstream"
cd "$DAS6_ROOT/rq2_transfer18"
bash tools/transfer_submit.sh
```

For remote collection configure your SSH host alias in `DAS6_REMOTE` and the same absolute `DAS6_ROOT`. See the [collection and validation scripts](../scripts/rq2_das6/). The archived CPU sweep also uses the additional 128-dimensional dense measurement. Selection counts are 1,252 distinct settings, 652 above the recall threshold and 134 per-model frontier points. The 85 repeat measurements stay separate from selection.

## 5. Feature analysis and intervention

E12 needs the E1 and E6b caches, evaluation index, E5/E11 heads, their expanded summaries and the MS MARCO matrices. Check all entries of [the sparse analysis profile](../configs/E12_sparse_analysis.toml), including any control heads, and the [transfer profile](../configs/E12_transfer.toml). The preflight creates the released index and compressed task text. Finish the first phase before projection.

```bash
uv run --frozen python scripts/preflight_e12.py --config configs/E12_sparse_analysis.toml
sbatch jobs/snellius/E12_sparse_analysis.job "$rev" "$SCRATCH_ROOT/evaluation/E12-$rev"
# After sparse analysis
projection=$(sbatch --parsable jobs/snellius/E12_project.job "$rev")
transfer=$(sbatch --parsable --dependency="afterok:$projection" jobs/snellius/E12_transfer.job "$rev" "$projection")
# After transfer
uv run --frozen python scripts/collect_e12_transfer.py --config configs/E12_transfer.toml \
    --projection "$SCRATCH_ROOT/evaluation/E12-projection-$projection" \
    --experiment "$SCRATCH_ROOT/evaluation/E12-transfer-$transfer" --dest results/E12/transfer
```

The two FiQA examples come from the within-task distinctive terms for features 7719 and 3983 at k = 2. The archive retains term counts and z-scores. The transfer experiment compares the 20 strongest documents per feature against frequency-matched controls. The intervention replaces frequent features at caps 2, 16 and 64.

## 6. Build a measurement archive

The exporter expects the complete original run layout under `PREDICTIONS`, including timing cases, rankings, lexical codes, manifests and feature summaries. Copy run directories from `results/<experiment>/<run>` to the same relative location under that root, preserving existing records. See [export.py](../src/csrv2_repro/report/export.py), [cpu.py](../src/csrv2_repro/report/cpu.py) and [lexical.py](../src/csrv2_repro/report/lexical.py) for the exact inputs. This is a separate operation from the TA replay.

```bash
uv run --frozen python -m csrv2_repro pack --predictions "$PREDICTIONS" \
    --tables "$MANUSCRIPT/tables" --out outputs/local.json.gz
digest=$(sha256sum outputs/local.json.gz | cut -d' ' -f1)
uv run --frozen python -m csrv2_repro reproduce --bundle outputs/local.json.gz \
    --sha256 "$digest" --out results/report/local
```

The optional `--tables` directory supplies the seven LaTeX target tables. Without it, analysis still runs, but verification against the manuscript and the original-study columns require a bundle with those targets. For a direct comparison use `verify --bundle outputs/local.json.gz --sha256 "$digest"`. A difference from the report is a measurement to investigate. Record changes in data, hardware, precision, seeds, training and timing boundaries with the new results.


### Package the verified submission

From a clean checkout with the verified companion file available, run
`uv run --frozen python scripts/package_submission.py`. This writes
`outputs/CSRv2-submission.zip` from the committed tree, a revision record and the
verified measurement file. The archive excludes local caches and training outputs.
The ZIP's `outputs/revision.json` records the originating commit and both submodule pins.
