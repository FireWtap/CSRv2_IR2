# E12 · Transfer and measured retrieval efficiency

**The topics associated with sparse features carried over from MTEB to MS MARCO more consistently than their frequency rankings did.** Replacing the 100 most common features reduced median search time in all nine model and budget combinations. The index retained its original size. Dropping those features without replacement saved space and reduced MRR@10 in every comparison.

[Transfer measurements](../../results/E12/transfer/transfer.csv) · [Search results](../../results/E12/transfer/retrieval.csv) · [Full summary](../../results/E12/transfer/summary.json) · [Verification](../../results/E12/transfer/verification.json)

## Phase 2 results

We asked whether a feature identified in the eight MTEB corpora still responded to related content in MS MARCO. We compared the 20 strongest documents for each feature across datasets against shuffled features with similar target frequencies. Both similarity measures favored the matching feature across all nine comparisons. The share of features with greater lexical overlap than their own average shuffled control ranged from 97.7% to 99.8% across comparisons.

The table reports Spearman correlation of document frequencies, the number of shared features among each dataset’s top 100, and mean increases in cosine similarity over the shuffled control. We sampled 512 features per row from those with at least 20 documents on each side.

| Model | k | Frequency ρ | Shared hubs | Eligible features | Qwen cosine gain | TF-IDF cosine gain |
|---|---:|---:|---:|---:|---:|---:|
| Released CSRv2 | 2 | 0.725 | 4 | 3,552 | +0.491 | +0.233 |
| Released CSRv2 | 16 | 0.736 | 34 | 7,589 | +0.452 | +0.213 |
| Released CSRv2 | 64 | 0.653 | 36 | 10,239 | +0.375 | +0.171 |
| CSRv2-linear | 2 | 0.106 | 5 | 7,134 | +0.379 | +0.183 |
| CSRv2-linear | 16 | 0.054 | 5 | 9,874 | +0.362 | +0.169 |
| CSRv2-linear | 64 | 0.067 | 3 | 10,125 | +0.364 | +0.175 |
| Latent SPLADE | 2 | 0.805 | 36 | 4,621 | +0.230 | +0.084 |
| Latent SPLADE | 16 | 0.799 | 33 | 9,775 | +0.203 | +0.068 |
| Latent SPLADE | 64 | 0.774 | 32 | 10,214 | +0.212 | +0.071 |

CSRv2-linear illustrates why feature meaning and feature frequency deserve separate tests. At k=16, the frequency correlation was only 0.054 and the corpora shared five of the 100 most common features. Yet the same features’ lexical profiles had mean cosine 0.216 against 0.047 for frequency-matched controls. The model retained topical information even though different features were common in the two collections. A fixed list of MTEB hubs would have missed most MS MARCO hubs. We therefore interpret the Phase 3 intervention as corpus-specific.

The released model at k=2 showed the largest lexical gain. Matched profiles scored 0.278 against 0.045 for shuffled profiles. For the latent SPLADE-style model the same comparison was 0.133 against 0.050. This evidence concerns the strongest documents for sufficiently active features. It does not identify a unique meaning for every coordinate. Exactly one target passage matched a normalized source text and was excluded from the profiles.

## Phase 3 results

![Changes in index bytes, median search time and MRR@10 after hub masking](E12_transfer_effects.svg)

**Replacing hubs.** For released CSRv2 at k=16, a query visited 82,010 postings on average after replacement, down from 345,690. Median search time fell from 1.795 ms to 0.684 ms. The same number of randomly chosen active features gave 1.855 ms. The index stayed at 128,081,928 bytes because replacements kept the number of entries constant. MRR@10 fell from 44.09 to 43.66. The 95% paired interval for the difference includes zero and does not establish equivalence.

The table shows median microseconds per query for the unmasked and replacement indexes. MRR@10 changes are in points. Intervals describe paired differences against the unmasked rankings.

| Model | k | Original µs | Replaced µs | Time change | MRR@10 change | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Released CSRv2 | 2 | 14.8 | 13.7 | -7.9% | +0.55 | [+0.06, +1.04] |
| Released CSRv2 | 16 | 1,794.5 | 684.3 | -61.9% | -0.43 | [-1.02, +0.20] |
| Released CSRv2 | 64 | 5,401.1 | 2,965.6 | -45.1% | -0.55 | [-0.94, -0.17] |
| CSRv2-linear | 2 | 6.8 | 6.7 | -1.8% | +0.17 | [-0.11, +0.46] |
| CSRv2-linear | 16 | 346.3 | 316.8 | -8.5% | +0.33 | [-0.09, +0.72] |
| CSRv2-linear | 64 | 2,527.9 | 2,488.3 | -1.6% | +0.21 | [-0.09, +0.51] |
| Latent SPLADE | 2 | 9.5 | 8.7 | -8.7% | +0.08 | [-0.15, +0.29] |
| Latent SPLADE | 16 | 464.8 | 420.3 | -9.6% | +0.08 | [-0.39, +0.51] |
| Latent SPLADE | 64 | 2,709.5 | 2,658.2 | -1.9% | +0.27 | [-0.06, +0.62] |

The direction of the quality change depended on k. For released CSRv2, replacement increased MRR@10 at k=2 and decreased it at k=64. For the six adapter comparisons, every MRR@10 interval included zero. Changes of a few percent in time deserve caution on shared hardware. These are exploratory comparisons with no multiple-comparison adjustment.

**Dropping hubs.** Removing postings without filling their places reduced index size by 4.8% to 19.5% and lowered MRR@10 by 0.32 to 4.78 points. At k=2 on the released model it left 47,908 passages with no active features and 275 queries with no positive retrieval score. The largest time reduction, 76.3% on released CSRv2 at k=16, coincided with the largest quality loss. No tested condition both shrank the index and retained the unmasked point estimate of MRR@10.

## Verification and provenance

All [three jobs](../../results/E12/transfer/submission.json) exited successfully on Snellius. Job 30614259 projected the codes, 30615121 ran the two experiments on an AMD EPYC 7H12, and 30615361 independently scored the ranked results. Input checks are in [projection.json](../../results/E12/transfer/projection.json). The MTEB dead-feature ratios and top-50 sets matched Phase 1 at each budget for each model.

- Direct exhaustive scoring on two queries per condition checked 90 top-ten outputs against the inverted search. The largest absolute returned-score discrepancy was 2.39 × 10⁻⁷ or less.
- Independent pytrec_eval rescoring of all 314,100 query rankings reproduced every per-query metric. We checked 69,120 measured query times. The maximum absolute baseline difference against the earlier team GPU references was 0.0012 MRR@10 points and 0.00047 nDCG@10 points after rounding up.
- The [CSV](../../results/E12/transfer/retrieval.csv) includes build time, mean postings, p95 latency, both retrieval metrics, their paired intervals and the random controls. The [JSON](../../results/E12/transfer/summary.json) retains the raw-file hashes, feature bootstrap intervals, CPU placement and timing summaries.

## Design

We froze the three primary sparse heads from [E12 Phase 1](E12_sparse_analysis_report.md).
The released CSRv2 model uses its own LoRA-adapted backbone. CSRv2-linear uses the
D-030 seed-1227 head trained with zero weight decay. The SPLADE-style model is a latent
projection trained with the FLOPS penalty, with a weight of 0.01 for both sides. All
have 10,240 coordinates. We evaluate each at k = 2, 16 and 64 without further training.
We checked the checkpoint or portable tensor hashes and the input arrays before use.

The target is the team's fixed MS MARCO v1 passage dev/small subset. It contains all
7,433 unique known relevant passages and 992,567 passages sampled uniformly without
replacement (seed 42). It covers all 6,980 queries and 7,437 positive judgments.
This smaller candidate pool can raise scores relative to the full collection.
It tests transfer outside our own eight-task training set. Prior exposure during
backbone pretraining or released-model development is unknown. The target uses query
instructions with raw passages. In the source cache for our adapters both sides
receive instructions, so document prompting also changes.

### Phase 2 · Do features carry over?

We compared each model with itself across collections. Each document contributes to the
frequency of every surviving positive feature once. We compute Spearman correlation of
document counts across all 10,240 features, including unused ones. Hub overlap counts
common coordinates in the two 100 most frequent sets, breaking frequency ties by lower
coordinate number. The expected intersection for independent uniform sets is 0.98.
The posting share is the fraction of all index entries assigned to those 100 coordinates.

We excluded target passages whose case-folded, whitespace-normalized text matched a
source document from **feature profiles only**. All passages remain in the index.
For each model and budget we sampled up to 512 features uniformly from those active
on at least 20 eligible documents on each side. Each profile uses the 20 strongest
activations, with ties broken by row number. We compared the same coordinate between
collections against 100 shuffles within groups of 16 adjacent features sorted by target
document frequency. Cyclic shifts within groups prevent a feature from matching itself.

- The neural measure is the cosine between mean original, frozen Qwen document vectors.
  These embeddings are also inputs to the two trained heads. This can favor agreement.
- The lexical measure compares concatenated document texts with unigram TF-IDF cosine,
  fit jointly on the two sets of profiles for each model and k. We removed English stop
  words, used sublinear term counts and required a term in two profiles.
- Lift is the difference of the mean matched and shuffled cosines. Feature bootstrap
  intervals describe the sampled profiles. Features can share documents, so these
  intervals do not establish independent semantic categories or broader generalization.
- We also count whether any positive coordinate is shared by a judged query-passage
  pair, compared with five uniform draws of random passages for the same query list.
  A random passage can be relevant. Overlap alone does not establish a good ranking.

### Phase 3 · Does masking speed up retrieval?

For each model and k, we chose the 100 most frequent features from the target passages
without using relevance labels. We applied the same mask on both sides. The five
conditions were unmodified, drop hubs, replace hubs, drop a random set and replace the
same random set. The control draws 100 distinct active features with seed 1227.
Dropping removes masked entries after TopK. Replacement skips them before TopK and
admits the next highest features. Caching the largest 164 activations suffices even
when all 100 masked features are in the initial prefix. We normalize both sparse
autoencoder representations after the mask for cosine search. The SPLADE-style model
uses raw dot products. The control uses one random set per model and budget.

We built an exact inverted index in C++ for each condition. Each posting stores a
32-bit passage row and a float32 weight. The measured byte count includes both arrays
and 10,241 64-bit offsets. It excludes process overhead, workspace, source text and
embeddings. Build time covers both passes and allocation. The search accumulates every
matching posting and selects the ten highest scores. Ties favor lower passage rows,
including zero scores. Sparse queries use a touched-row list. For more than 250,000
visits the same engine scans the score buffer to select the top ten. The timing includes
query masking, normalization, accumulation, top-ten selection and buffer reset. It
excludes backbone and head inference, index construction, Python calls and scoring
against relevance labels.

Each condition uses one pinned CPU thread, 64 warmups and three passes over the same
512 randomly selected queries, permuted per pass. Condition order was randomized within
each model and k. We report the median and 95th percentile of per-query median elapsed
times. A percentage change uses the unmasked median as denominator. The machine is
shared. A difference in wall time may include scheduling or contention effects and
does not measure guaranteed production throughput. Query bootstrap intervals use
1,000 paired resamples for the change in mean time and in all-query MRR@10 and
nDCG@10, both quality metrics on a 0–100 scale. Intervals do not include variation
across training seeds, control masks or hosts.

### Reproduction

From the repository root, with the shared input paths and frozen environment available,
use a clean committed version of the experiment files. The three jobs use two CPU
cores each and run in sequence under D-038. The verification job writes small results
to `results/E12/transfer/`. Large arrays and raw records stay on scratch.

```bash
mkdir -p outputs/slurm
rev=$(git rev-parse HEAD)
projection=$(sbatch --parsable --export=ALL jobs/snellius/E12_project.job "$rev")
transfer=$(sbatch --parsable --export=ALL --dependency="afterok:$projection" \
    --kill-on-invalid-dep=yes jobs/snellius/E12_transfer.job "$rev" "$projection")
sbatch --export=ALL --dependency="afterok:$transfer" --kill-on-invalid-dep=yes \
    jobs/snellius/E12_verify.job "$rev" "$projection" "$transfer"
```

Regenerate the figure with `uv run --frozen python scripts/plot_e12_transfer.py` after verification.
