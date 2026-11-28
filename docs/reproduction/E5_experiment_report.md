# E5: CSRv2-linear reproduction — two training attempts

**Report date:** 2026-11-19. **Status:** improved results, incomplete reproduction.

We trained a shared linear sparse head on frozen Qwen3-Embedding-4B embeddings for
the eight retrieval datasets in CSRv2. The first attempt used a local interpretation
of the paper's equations and suffered severe feature collapse. The second restored
the released implementation's loss semantics, changed sampling, and matched the
paper's batch size. Retrieval improved at every evaluated sparsity, but remains
below the paper. We have not isolated the cause of the remaining gap.

This report distinguishes measured findings from hypotheses. Several settings changed
between attempts, so their individual contributions cannot be inferred from the
before/after comparison. Historical reports describing the first objective as a
correction of upstream normalization are superseded by decision D-021.

## 1. Objective and common setup

The target is the **CSRv2-linear retrieval column of Table 3**, using the original
Qwen3-Embedding-4B checkpoint. There is **no LoRA or backbone fine-tuning** in either
attempt. One head is shared across ArguAna, NFCorpus, CQADupstackGamingRetrieval,
CQADupstackUnixRetrieval, ClimateFEVERHardNegatives, FiQA2018, SCIDOCS and SciFact.

| Setting | Both attempts |
|---|---|
| Dense input / sparse latent dimensions | 2,560 / 10,240 |
| Architecture | Upstream tied encoder–decoder SAE |
| Epochs | 128 |
| Training k | Linear annealing from 64 to 2 over 70% of optimizer steps; then hold 2 |
| Evaluation k | 2, 4, 16, 64, 2560 on the same final head |
| Optimizer | Adam; learning rate 2e-5; weight decay 1e-4; upstream epsilon |
| Auxiliary k / coefficients | 1024; beta=0.1; gamma=1 |
| Precision / seed | fp32, no AMP or TF32; seed 1227 |
| Training budget | 486,688 row appearances per epoch; 62,296,064 over 128 epochs |
| Checkpoint selection | Final epoch 128; no validation-based selection |
| Hardware / requested limit | One H100; six hours |

The input pool contains 13,756 training queries and 240,884 corpus documents.
Repeated appearances preserve positive-pair frequencies; these are not 62 million
distinct examples. Embeddings use the recorded upstream task prompts on both query
and document sides, maximum sequence length 512, and normalized dense vectors.

Original upstream code remains pinned and unmodified in `third_party/CSRv2`.
Local wrappers reuse its architecture, initialization, optimizer conventions and
annealing function. Large caches and checkpoints remain on scratch.

Sources: [paper targets](targets.md), [training data](training_data.md),
[first configuration](../../configs/E5_linear_h100.toml),
[second configuration](../../configs/E5_author_h100.toml), and
[decisions D-007–D-023](../../ledger/decisions.md).

## 2. Data splits and evaluation protocol

For the five tasks without official training splits—ArguAna, the two CQADupstack
tasks, ClimateFEVERHardNegatives and SCIDOCS—we use a fixed 80/20 query split. It is
reproducible from sorted IDs and seed 42; it is not guaranteed to reproduce the
authors' exact IDs because their code shuffles a list constructed from a set.
NFCorpus, FiQA2018 and SciFact retain their official partitions. Validation queries
and held-out judgments do not enter training supervision. The full corpus remains
available as an unlabeled reconstruction pool.

Each final checkpoint is evaluated in two ways using the **same rankings and full
corpus**:

| Protocol | Queries across eight tasks | Interpretation |
|---|---:|---|
| Protected held-out | 2,487 | Primary generalization result: held-out 20% for fallback tasks; official test for the other three |
| Full test | 7,344 | Diagnostic comparison with the authors' evaluation scope; includes training-query overlap in the five fallback tasks |

Both use cosine similarity, MTEB 1.38.39 exact search, the original graded qrels,
task-specific identical-ID exclusions, and pytrec_eval nDCG@10. Reported scores are
the unweighted mean across the eight tasks, multiplied by 100. Missing judged
documents are not fabricated or silently removed from the judgments.

Full-test evaluation does not recreate the authors' training data or prove exact
paper equivalence. Conversely, the small full-test/held-out difference does not
rule out an effect from differences in **training** supervision.

Sources: [split protocol](splits.md), [manifest](../../results/E3/split_manifest.json),
[evaluator](../../src/csrv2_repro/e5_evaluate.py), decision D-020.

## 3. First attempt: literal-equation objective

### What we trained

The initial implementation treated details absent from the printed equations as
changes to remove from the released code. It used raw-dot-product contrastive
logits without temperature, removed duplicated self-positive views, and used plain
auxiliary MSE instead of variance-normalized auxiliary MSE. Unlabeled items were
excluded from contrastive supervision. Activity counters advanced once per
optimizer step, and positive-pair units were packed into distinct-ID batches.

The H100 configuration specified a batch cap of 512, but the packing constraints
produced actual batches of **357 or 358**, giving **1,363 batches per epoch** and
**174,464 optimizer steps**. This was not the paper's batch size of 256.

### Execution and storage correction

The initial H100 allocation, job `29180698`, was severely slowed by random reads
from shared GPFS-backed memory maps. It was checkpointed at step 309. We added
`--constraint=scratch-node` and checksum-verified copying of embedding shards to
node-local NVMe. Job `29194539` resumed the same training state and completed on
November 13 in **2h39m48s after the resume**. That is not the total runtime including
the earlier slow allocation.

Checkpoint tensor, optimizer, RNG and cursor parity were verified across the
storage migration. Later inspection found collapse already developing at step 309,
so it preceded the storage change. The I/O repair addressed throughput, not the
representation-learning problem.

### Loss and collapse findings

| Epoch | k at epoch end | Total loss | Reconstruction MSE |
|---:|---:|---:|---:|
| 1 | 63 | 1.1446 | 0.036568 |
| 40 | 36 | 0.4983 | 0.015246 |
| 90 | 2 | 0.9450 | 0.012720 |
| 128 | 2 | 0.8553 | 0.013342 |

The total loss decreased again once k was fixed at 2, but final training
reconstruction error was about **34 times worse than predicting the zero vector**.
On normalized 2,560-dimensional inputs, that baseline MSE is approximately 1/2560.

The post-result audit found:

- Only **22 of 10,240 features** had been active in the last 30 training batches.
- On a fixed 256-vector audit sample at k=2, only **19 features** were used across
  all embeddings, and one feature appeared in every vector.
- That dominant coordinate carried approximately **96% of embedding energy**.
- Average off-diagonal cosine similarity was **0.967**.
- Probe reconstruction MSE was approximately **33 times the zero-vector baseline**.

Thus, finite gradients, decreasing total loss and checkpoint integrity were
insufficient acceptance criteria. The resulting head had lost useful distinctions
between inputs. The prior assurance that the implementation was correct for paper
reproduction was too strong.

Sources: [epoch metrics](../../results/E5/linear_h100_fp32/epoch_metrics.csv),
[completion verification](../../results/E5/linear_h100_fp32/verification.json),
[storage migration](../../results/E5/linear_h100_fp32/loader_migration.json),
[audit findings](../../results/E5/post_result_audit/findings.json), and
[checkpoint diagnostics](../../results/E5/post_result_audit/checkpoint_diagnostics.json).

## 4. Correction: restore the released loss semantics

The audit established that cosine normalization, temperature and auxiliary variance
normalization were deliberate choices in the released trainers, not demonstrated
bugs. We withdrew that earlier interpretation and implemented a separate
`author` objective without altering the historical variant or upstream files.

| Component | First attempt | Corrected attempt |
|---|---|---|
| Contrastive similarity | Raw dot product | L2-normalized sparse vectors, temperature 0.2 |
| Views / self-positive | No duplicated self-positive view | Two deterministic views; each item has a self-view positive |
| Auxiliary objective | Plain MSE | Actual upstream variance-normalized MSE and residual convention |
| Unlabeled items | Excluded from contrastive term | Self-view instance discrimination; no invented external positives |
| Activity counter | Target-k forward once per step | All three k / 4k / k forwards, matching released trainer |
| Sampling | Packed positive pairs; distinct IDs per batch | Shuffled row-frequency pool; repeated IDs allowed |
| Batch size | Cap 512; actual 357/358 | 256, with a final batch of 32 |
| Quality monitoring | No epoch-wise retrieval monitor | Official NFCorpus validation plus fixed feature/reconstruction probe each epoch |

The total objective is:

`L = MSE(k) + 0.125 × MSE(4k) + 0.1 × normalized_aux_MSE + contrastive_loss`.

Loss values, parameter gradients and counter behavior were checked against the
actual upstream functions on scalar-label cases. Additional checks covered
singleton and duplicate identities, many-to-many memberships, exact resume, and
monitor isolation. Thirty-nine focused tests passed before submission. The full-data
CPU preflight also verified the updated batch-256 schedule and finite gradients.

We retained the nonmutating TopK repair, explicit positive memberships, protected
splits and a guard against zero-variance auxiliary division. These remain local
choices; passing parity tests does not establish equivalence of the entire data
pipeline to the paper's experiment.

The corrected run started **fresh**, not from the collapsed checkpoint. An initially
queued batch-512 job (`29272641`) was cancelled before starting; it produced no
training result. The final run used batch 256 per the user's request and D-023.

Sources: [author loss](../../src/csrv2_repro/author_sae.py),
[parity tests](../../tests/test_author_sae.py),
[batch-256 preflight](../../results/E5/author_loss_fp32/batch256/preflight.json),
decisions D-021–D-023.

## 5. Corrected training: completion and loss behavior

Job `29272943` completed on November 15 in **2h16m36s**, exit code 0:0. It finished
all **128 epochs and 243,456 optimizer steps**: 1,901 full batches of 256 plus one
batch of 32 per epoch. The checkpoint, configuration, source hashes, finite weights
and Adam states were verified. The evaluation transform matched the training
encoder exactly on the checked inputs at all five k values.

| Epoch | k at epoch end | Total loss | Contrastive | Auxiliary, before ×0.1 | Reconstruction MSE |
|---:|---:|---:|---:|---:|---:|
| 1 | 63 | 1.3096 | 1.2062 | 1.0303 | 0.000315 |
| 40 | 36 | 1.2485 | 1.1469 | 1.0119 | 0.000337 |
| 90 | 2 | 1.2384 | 1.1507 | 0.8732 | 0.000344 |
| 128 | 2 | 1.2239 | 1.1491 | 0.7433 | 0.000377 |

These are epoch means, not the final logged minibatch. Total loss values are **not
directly comparable between attempts**, because the objectives and batches changed.
Within an annealing run, changing k also changes the optimization problem.

The new monitoring probe did not exhibit the previous common-direction collapse:
at the final k=2 checkpoint, 468 features were used across 256 probe vectors,
there were no zero vectors, and average off-diagonal cosine was **0.00121**.
Probe reconstruction error was **1.03 times the zero-vector baseline**. The old
audit and new monitor use different fixed samples, so these are diagnostic
comparisons, not a paired estimate of the size of the improvement.

However, the learning behavior remains concerning. In the final fixed-k phase,
the contrastive term barely improved, the auxiliary term supplied most of the
total-loss reduction, and reconstruction worsened. Official NFCorpus validation
at fixed k=2 peaked at **6.07 in epoch 4** and ended at **4.63**; dense Qwen on those
same validation inputs scores **37.88**. This is one validation dataset, not the
eight-task test average.

**Checkpoint selection stayed fixed at epoch 128.** Validation was monitoring only;
it did not trigger early stopping or choose weights. The trainer overwrote its
rolling checkpoint and did not retain an epoch-4 checkpoint or a separate `best.pth`.
The early peak therefore does not provide an alternative checkpoint we can now evaluate.

Sources: [training summary](../../results/E5/author_loss_fp32/batch256/completion/summary.json),
[epoch losses](../../results/E5/author_loss_fp32/batch256/completion/epoch_metrics.csv),
[monitor history](../../results/E5/author_loss_fp32/batch256/completion/monitor_history.json),
[verification](../../results/E5/author_loss_fp32/batch256/completion/verification.json).

## 6. Retrieval results

Both evaluations use the final epoch-128 checkpoint from their respective training
attempt. Values are eight-task macro nDCG@10 ×100, rounded here to two decimals.

| k | First full-test | First held-out | Corrected full-test | Corrected held-out | Paper CSRv2-linear |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.94 | 0.85 | 12.13 | 11.55 | 18.47 |
| 4 | 2.12 | 2.00 | 17.38 | 16.48 | 24.82 |
| 16 | 5.78 | 5.87 | 26.82 | 26.32 | 39.09 |
| 64 | 18.44 | 18.05 | 31.28 | 30.92 | 53.22 |
| 2560 | 18.43 | 18.04 | 43.47 | 43.02 | 58.74 |

The corrected run improves across every k, but even its full-test scores remain
substantially below the paper. Changing evaluation query selection alone does not
close the gap. The paper column uses its reported protocol, not our protected split.

Corrected **held-out** scores by dataset:

| Dataset | k=2 | k=4 | k=16 | k=64 | k=2560 |
|---|---:|---:|---:|---:|---:|
| ArguAna | 24.07 | 31.53 | 45.11 | 53.83 | 68.33 |
| NFCorpus | 4.41 | 6.97 | 9.65 | 11.26 | 14.82 |
| CQADupstackGamingRetrieval | 8.37 | 13.96 | 28.46 | 32.68 | 51.52 |
| CQADupstackUnixRetrieval | 9.33 | 16.84 | 29.04 | 32.79 | 48.60 |
| ClimateFEVERHardNegatives | 11.85 | 10.73 | 12.03 | 14.77 | 29.55 |
| FiQA2018 | 8.83 | 15.82 | 25.88 | 28.65 | 42.41 |
| SCIDOCS | 6.74 | 8.77 | 12.78 | 13.56 | 21.10 |
| SciFact | 18.82 | 27.25 | 47.58 | 59.85 | 67.82 |

The first evaluation (`29233990`) completed in 51 seconds; the corrected evaluation
(`29279342`) completed in 54 seconds. Each produced 40 rankings (eight tasks × five
k values) and 80 task/protocol scores. Saved predictions were independently rescored
with graded qrels; query coverage, checkpoint/index identity, per-query values and
macro aggregation were checked.

Sources: [first metrics](../../results/E5/linear_h100_dual_fp32/metrics.csv),
[corrected metrics](../../results/E5/author_loss_fp32/batch256/evaluation/metrics.csv),
[comparison](../../results/E5/author_loss_fp32/batch256/evaluation/comparison.json),
[evaluation verification](../../results/E5/author_loss_fp32/batch256/evaluation/verification.json),
[paper targets](targets.md).

## 7. Why might the remaining gap exist?

### A. Training target k versus evaluation k

**Confirmed difference in experimental design:** our entire table comes from one
head trained to target k=2. The released pipeline accepts a training target k,
trains one model, and packages it for evaluation with that same k. The paper also
specifies initialization conditional on the target: 64 for targets below 64,
otherwise 4k.

**Hypothesis:** using the target-2 head at k=16, 64 or 2560 may underperform heads
trained for those targets. We have not established which exact checkpoints produced
every paper row, so this remains a hypothesis rather than a reconstruction of their
undocumented experiment history. It cannot explain the remaining gap at k=2.

**Discriminating test:** a separately trained target-64 head, initialized at k=256,
with the remaining recipe held fixed. The highest-k recipe needs separate resolution:
the appendix lists 4096, while the Qwen retrieval table reports 2560, and the 4k
branch imposes latent-capacity constraints.

Source: [upstream training/evaluation pipeline](../../third_party/CSRv2/text/all_step_pipeline_mteb_evaluation.py),
[paper hyperparameters](targets.md).

### B. Labels, splits and training population

**Confirmed differences:** our repaired data pipeline uses direct shared query
memberships, positive relevance grades and protected training judgments. The upstream
preparer assigns one scalar document label, overwriting it when documents belong to
multiple query groups. It constructs labels from judgments across splits, merges
available validation pairs into training, discards relevance grades when constructing
pairs, and selects singleton corpus rows using all-split pairing information.

Our full-corpus pool, training-only memberships and singleton policy consequently
do not reproduce its exact row population or positive/negative masks. The upstream
`label` versus `labels` key mismatch is another proven defect; blindly running the
unmodified chain would not establish faithful supervision.

**Hypothesis:** these differences may materially change supervision density, task
weighting and the balance between instance discrimination and retrieval relevance.
The loss parity tests use identical supplied labels/masks; they do not validate
equivalence of the labels produced by two different preparation pipelines.

**Discriminating test:** first compare dataset populations and real batch statistics
without training: task frequencies, duplicate identities, positive/negative counts,
query–document versus document–document positives, and singleton exposure. Any
upstream-label control must be explicitly named and keep its leakage implications
separate from the protected primary experiment.

Sources: [upstream retrieval preparer](../../third_party/CSRv2/text/data_preparation/get_embeddings_for_training.py),
[our training data](../../src/csrv2_repro/training_data.py),
[samplers](../../src/csrv2_repro/sae_sampling.py).

### C. Objective reduction is not retrieval improvement

**Observed:** late total-loss reduction mainly comes from the auxiliary term, while
reconstruction worsens and NFCorpus validation does not recover its early peak.
The former feature collapse is absent on the monitored probe, but semantic quality
is still inadequate.

**Hypothesis:** the effective loss balance and supervision may be poorly suited to
our actual data distribution, or final-budget selection may discard a better earlier
representation. Neither explanation has been isolated. One dataset's validation
peak does not prove that epoch 4 would maximize the eight-task score.

**Discriminating test:** inspect component gradient magnitudes and batch supervision;
in a future controlled run, retain final and validation-best checkpoints separately
under a predeclared criterion. This is a proposed protocol change, not something
retroactively applied to the reported results.

### D. Dense baseline and preprocessing must anchor the comparison

**Unresolved control:** this report does not establish an eight-task dense-Qwen
baseline on the exact caches used for these runs that matches the paper's backbone
score. The existing NFCorpus validation control and two-task dense results are not
that full benchmark comparison.

**Hypothesis:** some gap may originate before the SAE, through input text formatting,
prompt handling, truncation, or dataset revisions. Current cache checks establish
internal identity and consistency, not identity with undocumented author artifacts.

**Discriminating test:** evaluate dense Qwen directly from the same audited caches
on all eight tasks and compare per-task results. This separates upstream embedding
quality from degradation introduced by sparse training, without re-encoding inputs.

## 8. Recommended next work

1. Establish the exact-cache eight-task dense baseline and its per-task comparison.
2. Audit actual label masks and sampling distributions against the released preparer.
3. Use those findings to specify a controlled comparison; test a separately trained
   target-64 head to address the shared-checkpoint question.
4. For subsequent runs, retain final and validation-best checkpoints separately,
   with checkpoint selection fixed before evaluating test results.

These are proposals, not submitted jobs. Another unchanged 128-epoch run would not
isolate the source of the gap. Any change to data, loss weights, k targets or selection
protocol requires its own decision entry and clearly identified results.

## 9. Run identity and artifacts

| Item | First attempt | Corrected attempt |
|---|---|---|
| Training jobs | 29180698, resumed as 29194539 | 29272943 |
| Evaluation job | 29233990 | 29279342 |
| Reviewed training launch commit | 394f490 for storage-safe resume | 94bab9f |
| Reviewed evaluation launch commit | 8995289 | a10b68b |
| Result collection commit | 22e1c1f | 8adda92 |

Launch commits above identify reviewed source. Execution provenance may record a
later metadata-only commit; full source/config identities are retained in the linked
JSON artifacts.

- Upstream commit: `3b2d4d27ec1f9d70af943806ece8dfd665b8d28b`.
- Frozen Qwen revision: `5cf2132abc99cad020ac570b19d031efec650f2b`.
- First checkpoint SHA256: `a1299d9b0760e75d265ccf6c5e4265743918cca31d8333b58b64910d0057efe3`.
- Corrected checkpoint SHA256: `10cf3a3eafd2ee74580b49370a2fe7f9883c457ed2cacb72eb7ed23b92158703`.
- First run directory: `/scratch-shared/scur0944/csrv2/sae_training/E5-linear-h100-bs512-20261112/`.
- Corrected run directory: `/scratch-shared/scur0944/csrv2/sae_training/E5-author-h100-bs256-20261115/`.
- Corrected evaluation directory: `/scratch-shared/scur0944/csrv2/evaluation/E5-author-bs256-dual-20261115/`.

The authoritative numeric records are the JSON/CSV files under `results/E5/`, not
the rounded values in this report. The work improved the reproduction substantially,
but the remaining paper gap is unresolved and no single causal explanation has yet
been demonstrated.


## 10. Three-seed repeat of the corrected recipe (D-025)

Seeds 1228 and 1229 completed on 2026-11-17, in jobs 29310394 and
29310395. Both trained all 128 epochs (243,456 optimizer steps), then evaluated
all eight tasks at all five k values. Total allocation times, including evaluation,
were 2h35m53s and 2h34m41s. Each run used a fresh initialization, batch 256,
k64-to-2 annealing, frozen Qwen embeddings, and the same data and author-loss
implementation as seed 1227. Only the seed and run name changed. Every score
below uses the final epoch-128 checkpoint; no seed or checkpoint was selected
using test results.

Scores are nDCG@10 ×100, macro-averaged over eight tasks. SD is the sample
standard deviation across seeds 1227, 1228 and 1229 (ddof=1), not a confidence
interval. The paper uses its reported evaluation protocol; the protected heldout
column uses our D-007 split and is therefore not an identical test population.

| k | Full test, mean ± SD | Protected heldout, mean ± SD | Paper CSRv2-linear |
|---|---:|---:|---:|
| 2 | 12.34 ± 0.31 | 11.53 ± 0.19 | 18.47 |
| 4 | 17.73 ± 0.44 | 16.88 ± 0.76 | 24.82 |
| 16 | 26.69 ± 0.82 | 26.16 ± 0.77 | 39.09 |
| 64 | 31.24 ± 1.44 | 30.99 ± 1.38 | 53.22 |
| 2560 | 43.64 ± 2.37 | 43.13 ± 2.32 | 58.74 |

The three runs do not support training-seed variance alone explaining the paper
gap. At k2, full-test performance is 12.34 ±0.31 against 18.47 in the paper;
at k64 it is 31.24 ±1.44 against 53.22. Variation grows at higher k, but even
the highest-scoring seed remains well below the paper at every k. Three seeds
cannot characterize the full outcome distribution or identify the cause of the
gap. The checkpoint-target, training-data/labels, loss balance and dense-baseline
questions in Sections 7–8 remain open. This repeat changes the evidence for the
variance hypothesis; it does not isolate those other explanations.

Both new runs reduced total training loss from about 1.31 to about 1.23. Their
final monitoring probes reported no zero vectors or warnings; these observations
do not establish retrieval convergence or validate the remaining reproduction
choices. Complete per-epoch losses are saved alongside the training summaries.

Verification independently rescored all 40 saved rankings per new seed with
pytrec_eval, checked every per-query score, all 80 task/protocol scores and all
10 macro scores, and confirmed protected query disjointness. Checkpoint hashes,
training-source hashes, config identity, and the unchanged audited evaluation
data also passed. SLURM records confirm successful training and evaluation.

- [Three-seed summary](../../results/E5/seed_variance/three_seed_summary.json)
- [All individual and aggregate task scores](../../results/E5/seed_variance/three_seed_metrics.csv)
- [Seed 1228 verification](../../results/E5/seed_variance/seed1228/evaluation/verification.json)
- [Seed 1229 verification](../../results/E5/seed_variance/seed1229/evaluation/verification.json)
- [Seed 1228 losses](../../results/E5/seed_variance/seed1228/completion/epochs.csv)
- [Seed 1229 losses](../../results/E5/seed_variance/seed1229/completion/epochs.csv)

## 11. Paper-recipe heads trained separately for each target k

The released pipeline accepts one target `--topk`, trains one checkpoint, and
packages that target k for evaluation. The paper also defines the annealing start
from the current target k. We therefore tested the separate-head interpretation
of Table 3 while retaining the paper's explicit weight decay 1e-4, contrastive
coefficient 1, seed 1227, batch 256 and 128 epochs. The existing target-k=2 run
was reused; fresh heads were trained for k=4,16,64,2560. Each completed 243,456
steps and automatic dual evaluation within its 3h06m allocation.

Scores are nDCG@10 ×100 macro-averaged over the eight retrieval tasks. “Old k2
head” is the earlier diagnostic obtained by changing inference k on the target-k=2
checkpoint. The paper comparison should use full test; protected heldout has a
different query population.

| Target k | Matching head, full test | Matching head, heldout | Old k2 head, full test | Paper CSRv2-linear |
|---:|---:|---:|---:|---:|
| 2 | 12.13 | 11.55 | 12.13 | 18.47 |
| 4 | 17.22 | 16.35 | 17.38 | 24.82 |
| 16 | 29.38 | 28.47 | 26.82 | 39.09 |
| 64 | 29.21 | 27.79 | 31.28 | 53.22 |
| 2560 | 28.78 | 28.10 | 43.47 | 58.74 |

Separate target heads do not explain the reproduction gap. The k16 head gains
2.57 points over the old diagnostic, while k4 is effectively unchanged, k64 loses
2.07 points and k2560 loses 14.69 points. Every matching-head result remains below
the paper. The k2560 checkpoint is almost flat when evaluated at k16 through k2560
(28.70, 28.78 and 28.78 full-test), so additional active coordinates add almost no
retrieval quality in that trained representation.

This is not the severe feature collapse seen in the first attempt. Final fixed
probes have no zero vectors or warnings, reconstruction MSE is 0.88–0.92 times the
zero baseline, and mean off-diagonal cosine is about 0.002. Nevertheless, native
NFCorpus validation remains only 5.35–6.45 across the four matching targets versus
37.88 for the dense embeddings. Training loss falls smoothly, but that objective
does not produce the retrieval quality reported in the paper.

All four jobs completed with exit 0 in 2h19m–2h29m. Verification independently
rescored all 40 rankings per checkpoint, reproduced all 80 task/protocol scores and
10 macros per checkpoint, checked heldout disjointness, and confirmed checkpoint,
source, config, split and evaluation-data identity. The released pipeline structure
still supports one target per invocation, but these results show that separate target
training is not the missing factor that recovers Table 3. The paper/code conflict in
weight decay and contrastive coefficient remains the next controlled question.

- [Matching-head summary](../../results/E5/paper_per_k/matched_head_summary.json)
- [Matching-head metrics](../../results/E5/paper_per_k/matched_head_metrics.csv)
- [k4 verification](../../results/E5/paper_per_k/k4/evaluation/verification.json)
- [k16 verification](../../results/E5/paper_per_k/k16/evaluation/verification.json)
- [k64 verification](../../results/E5/paper_per_k/k64/evaluation/verification.json)
- [k2560 verification](../../results/E5/paper_per_k/k2560/evaluation/verification.json)

## 12. Code-versus-paper weight decay and contrastive coefficient controls

The paper reports weight decay 1e-4 and contrastive coefficient gamma=1. The
released MTEB pipeline does not pass `--wd`, so the trainer uses zero, while the
pipeline and README default to `cl_coef=0.1`. We completed the remaining three
cells of a target-k=2 factorial comparison with seed 1227. All data, sampling,
batch size, k64-to-2 schedule, 128-epoch budget, implementation and checkpoint
selection were identical. Each job trained and evaluated successfully in
2h28m–2h31m.

The primary k2 results are:

| Weight decay | Contrastive gamma | Full test | Protected heldout | Interpretation |
|---:|---:|---:|---:|---|
| 1e-4 | 1.0 | 12.13 | 11.55 | Printed paper setting |
| 0 | 1.0 | **17.89** | **15.90** | Isolated removal of weight decay |
| 1e-4 | 0.1 | 6.00 | 5.93 | Isolated lower contrastive weight |
| 0 | 0.1 | 15.24 | 14.10 | Released pipeline/README combination |

The paper reports 18.47 on its full-test protocol. Removing weight decay while
retaining gamma=1 gains 5.76 points and leaves only a 0.58-point gap. On protected
heldout it gains 4.35 points. Lowering gamma from 1 to 0.1 hurts under both weight
decays: -6.13 points with weight decay and -2.65 without. The factors interact;
the full-test difference-of-differences is +3.48, so neither effect should be
interpreted independently of the other setting.

All-k inference from these target-k=2 checkpoints remains diagnostic, but it
shows the same strong weight-decay effect:

| Inference k | Paper setting | wd0, gamma1 | wd1e-4, gamma0.1 | wd0, gamma0.1 | Paper CSRv2-linear |
|---:|---:|---:|---:|---:|---:|
| 2 | 12.13 | **17.89** | 6.00 | 15.24 | 18.47 |
| 4 | 17.38 | **25.64** | 10.65 | 23.81 | 24.82 |
| 16 | 26.82 | 36.25 | 29.05 | **36.82** | 39.09 |
| 64 | 31.28 | 44.19 | 45.54 | **45.64** | 53.22 |
| 2560 | 43.47 | 52.92 | 53.60 | **53.99** | 58.74 |

The full-test improvement from wd0 is partly larger than heldout because five
fallback tasks contain training-query overlap. It is not solely an overlap effect:
the wd0/gamma1 change gains 9.91 points on official-test SciFact and 1.93 on FiQA,
while losing 0.91 on NFCorpus. Across fallback tasks, heldout improvements remain
positive. Therefore zero weight decay is the strongest supported explanation so
far for the paper/code discrepancy, though exact historical equivalence remains
unproven because training-data construction differs.

These controls retain our repaired many-to-many labels. They do not test the
released `label`/`labels` mismatch, which would make every loaded label zero and
nearly disable the supervised contrastive gradient. The present result instead
isolates optimizer weight decay and the stated contrastive coefficient with valid
supervision.

Verification independently rescored all 40 rankings per new checkpoint,
reproduced all 80 task/protocol scores and 10 macros, and confirmed checkpoint,
source, configuration, split and evaluation-data identities.

- [Factorial summary](../../results/E5/recipe_controls/factorial_summary.json)
- [All factorial metrics](../../results/E5/recipe_controls/factorial_metrics.csv)
- [wd0/gamma1 verification](../../results/E5/recipe_controls/wd0/evaluation/verification.json)
- [wd1e-4/gamma0.1 verification](../../results/E5/recipe_controls/gamma01/evaluation/verification.json)
- [wd0/gamma0.1 verification](../../results/E5/recipe_controls/release/evaluation/verification.json)

## 13. Zero-weight-decay matching heads and k2 seed repeat (D-029)

We extended the strongest target-k=2 control (`weight_decay=0`, `gamma=1`) in
two directions. First, seed-1227 heads were trained separately for target
k=4,16,64,2560. Second, the target-k=2 run was repeated with seeds 1228 and
1229, reusing the completed seed-1227 run as the third point. All six jobs
completed 128 epochs (243,456 optimizer steps) and automatic dual evaluation
with exit code 0 in 2h12m–2h20m.

The matching-head results are nDCG@10 ×100 macro-averaged over eight tasks:

| Target k | Matching head, full test | Protected heldout | k2-head diagnostic, full test | Paper CSRv2-linear | Full-test gap |
|---:|---:|---:|---:|---:|---:|
| 2 | 17.89 | 15.90 | 17.89 | 18.47 | -0.58 |
| 4 | 23.97 | 21.90 | 25.64 | 24.82 | -0.85 |
| 16 | 35.06 | 32.47 | 36.25 | 39.09 | -4.03 |
| 64 | 30.16 | 27.80 | 44.19 | 53.22 | -23.06 |
| 2560 | 29.87 | 28.15 | 52.92 | 58.74 | -28.87 |

Zero weight decay brings the matching k2 and k4 heads within 0.58 and 0.85
points of the paper and improves them by 5.76 and 6.75 points over their
paper-hyperparameter counterparts. It also improves matching k16 by 5.68
points, but 4.03 points remain. For matching k64 and k2560 the improvement over
weight decay 1e-4 is only 0.94 and 1.08 points, leaving very large gaps.

The separately trained large-k heads are substantially worse than changing the
inference k of the target-k=2 head: -14.03 points at k64 and -23.06 at k2560.
The same direction appears, more mildly, at k4 and k16. This evidence favors
the shared target-k=2 checkpoint as our strongest implementation, but does not
by itself establish which checkpoint interpretation produced the paper table.
It does show that separate large-k heads under our current objective and fixed
128-epoch selection are not the missing ingredient.

The three primary k2 full-test results are 17.8917, 17.7925 and 18.1800 for
seeds 1227, 1228 and 1229. Their mean is **17.9547 ± 0.2013** (sample SD),
versus 18.47 in the paper; even the best observed seed remains 0.29 points
below. Protected-heldout performance is 16.2698 ± 0.4264. Observed seed
variance is therefore small relative to the original discrepancy and does not
explain it, although three seeds do not characterize the full outcome
distribution.

Five of the six new loss curves reach their minimum total loss at the final
epoch. The k16 curve is the exception: it reaches 1.2458 at epoch 71 and ends
at 1.3169, slightly above its initial 1.3085. We retain the prespecified final
epoch for every row; selecting epoch 71 after inspecting the test outcome would
change the protocol, and no separate epoch-71 checkpoint was retained. Final
fixed probes show no warnings or severe representation collapse: zero vectors
are 0–1 of 256, reconstruction MSE is 0.74–0.99 of the zero baseline, and mean
off-diagonal cosine is 0.0011–0.0018.

Verification loaded every final checkpoint, confirmed finite model and optimizer
state, exact configuration, source, data and split identities, and protected
query disjointness. It independently rescored all 240 new rankings, all 480
task/protocol scores and all 60 macro scores.

- [Verified overview](../../results/E5/wd0_recipe/summary.json)
- [Matching-head summary](../../results/E5/wd0_recipe/matched_head_summary.json)
- [Matching-head metrics](../../results/E5/wd0_recipe/matched_head_metrics.csv)
- [Three-seed summary](../../results/E5/wd0_recipe/seed_variance/three_seed_summary.json)
- [Three-seed task metrics](../../results/E5/wd0_recipe/seed_variance/three_seed_metrics.csv)
- [k4 verification](../../results/E5/wd0_recipe/per_k/k4/evaluation/verification.json)
- [k16 verification](../../results/E5/wd0_recipe/per_k/k16/evaluation/verification.json)
- [k64 verification](../../results/E5/wd0_recipe/per_k/k64/evaluation/verification.json)
- [k2560 verification](../../results/E5/wd0_recipe/per_k/k2560/evaluation/verification.json)
- [seed-1228 verification](../../results/E5/wd0_recipe/seed_variance/seed1228/evaluation/verification.json)
- [seed-1229 verification](../../results/E5/wd0_recipe/seed_variance/seed1229/evaluation/verification.json)

### Selected reproduction model (D-030)

The primary E5 reproduction is the single seed-1227 target-k=2 checkpoint with
weight decay 0 and contrastive coefficient 1, evaluated at every inference k.
This selects the prespecified seed rather than the best of the three repeats.
The separately trained target-k checkpoints above remain informative ablations
but are not the reported reproduction rows.

| Inference k | Reproduction, full test | Protected heldout | Paper CSRv2-linear | Full-test difference |
|---:|---:|---:|---:|---:|
| 2 | 17.89 | 15.90 | 18.47 | -0.58 |
| 4 | 25.64 | 23.49 | 24.82 | +0.82 |
| 16 | 36.25 | 34.94 | 39.09 | -2.84 |
| 64 | 44.19 | 43.32 | 53.22 | -9.03 |
| 2560 | 52.92 | 52.48 | 58.74 | -5.82 |

We regard k=2,4,16 as broadly comparable to the paper, not exact replications.
The reproduction is within 0.58 points at k2, exceeds the paper by 0.82 at k4,
and is 2.84 points lower at k16. The larger discrepancies at k64 and k2560
remain unresolved and must be reported rather than absorbed into the low-k
conclusion. Full test is the direct paper comparison; protected heldout remains
the corrected secondary evaluation because it is a different query population.

- [Selected reproduction record](../../results/E5/wd0_recipe/selected_reproduction.json)
