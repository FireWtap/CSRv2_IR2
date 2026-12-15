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
## D-007 (2026-11-04, Samu / codex) Shared query-held-out training and evaluation
User authorized following the missing-train fallback while evaluating only actual held-out queries.
Preserve official train/dev/test; for the five test-only tasks split sorted query IDs 80/20 with
NumPy RandomState(seed=42), rounding the held-out count up. All judgments for a query stay together.
LoRA and SAE preparation must consume the same frozen manifest; never add held-out query texts or
labels back as singleton training examples. Optional validation comes only from the training pool;
default fraction is 0 (keep the requested 80/20), while existing dev splits remain validation.
Search the full corpus and compare all methods on identical manifest test queries. Full-corpus
unlabeled exposure is transductive; query-disjointness does not guarantee distinct document/text content.
This fixes the released recipe's full-test reuse and intentionally replaces its inconsistent row/query
splits with one deterministic query partition. Held-out scores are a separate protocol, not directly
comparable to paper Table 3 averages. D-006's full-test released-checkpoint reference remains separate;
its training overlap stays unknown even when rescored on our held-out subset. Pin MTEB 1.38.39 dataset
revisions and verify qrel hashes in our loader; upstream remains read-only. Details and commands:
docs/reproduction/splits.md; manifest: results/E3/split_manifest.json. Status: active.

## D-008 (2026-11-05, Samu / codex) Complete the existing dense fp32 query cache
User authorized encoding the missing official train/validation queries for NFCorpus, FiQA2018 and
SciFact. Match the populated E1 cache: pinned Qwen3-Embedding-4B revision 5cf2132, fp32 inference,
left padding, max length 512, batch 16 and upstream task instructions on queries. Query prompts are
identical for E1 both/query modes; encode once, preserve ordered IDs and D-007 manifest provenance.
This completes data extraction for the existing fp32 protocol; it does not settle the broader
D-004/D-005 sensitivity comparisons or authorize training. Status: active.

## D-009 (2026-11-05, Samu / codex) E3 indexed training pool and many-to-many supervision
Complete the user-authorized dataset builder using D-007 query partitions and the existing D-008
dense fp32 cache. The reconstruction pool contains each selected query once and every corpus document
once per task (explicitly transductive). Validation/test queries are absent from the training view;
only training qrels create its supervision. Preserve original grades, with grade > 0 defining positive
query-group membership. A document keeps all its positive query groups; do not overwrite one scalar
label or merge groups transitively. Collation marks distinct items sharing a positive query group;
unjudged/zero-grade relations create no positive membership. Group IDs include the task namespace.
Match the actual MTEB 1.38.39 corpus order (descending string IDs, 50000-row chunks), despite its
misleading length-sort log message. Verify pinned text/model/prompt cache keys and array checksums
before reuse. Epoch sampling and SAE loss implementation remain E4/E5 work. Status: active.

## D-010 (2026-11-10, codex) Preserve queries whose judged documents are absent
The pinned ArguAna corpus is missing the positive documents for five D-007 training queries.
Keep their original judgments and query embeddings in the indexed dataset, and explicitly audit the
missing document IDs. They remain reconstruction examples but have no available supervised positives;
do not fabricate vectors, silently delete judgments, or change the frozen query split. Positive-pair
iteration only emits documents present in the corpus. These queries have empty collator memberships.
The source-coverage check found no such gaps in the other seven tasks or held-out/validation splits.
This refines D-009's handling of incomplete source data; final counts are recorded in the E3 audit.
Status: active.

## D-011 (2026-11-10, Samu / codex) Reuse verified upstream SAE components; distinguish paper from code
User requests CSRv2-linear on frozen original Qwen vectors and maximal upstream reuse after verifying
paper agreement. Import the pinned upstream CSR class and k scheduler directly. Keep its initialization,
tied weights, biases, preprocessing/forward/decoder methods, mean-MSE convention and Adam epsilon.
Repair TopK locally: preserve preactivations, support auxk=0, count dead-feature inactivity once per
target-k training pass and never during inference (threshold 30 and activity cutoff 1e-5 remain upstream).
For the paper-equation core, implement Eq. 7's dot-product log-sum-positive ratio using D-009 memberships,
without upstream's cosine/temperature-0.2 transform or duplicated self-positive views; use ordinary
auxiliary residual MSE without upstream's variance normalization. Preserve a detached reconstruction
target for auxiliary gradients; remove decoder bias from the auxiliary prediction. Unpaired anchors
contribute zero, averaging over the entire batch; reject batches with no positive pair and duplicate item
keys. Other distinct in-batch items act as negatives, not verified nonrelevant documents. These explicit
choices address underspecified edge cases; they are not proof of the authors' historical implementation.
This single-process core changes released-code behavior where it disagrees with the printed recipe;
do not report it as an unchanged upstream run. No LoRA, full-run sampler, epoch budget or highest-k
workaround is selected by this decision; CPU checks use a small head only for correctness. D-003 remains
open for the full-run recipe. Audit and executable checks: docs/reproduction/sae_audit.md. Status: active.

## D-012 (2026-11-10, codex) Enforce reconstruction-only exclusion from contrastive candidates
Second review found that D-011's zero contribution for an unpaired anchor did not prevent gradients
through that item as another anchor's negative. This contradicted D-010's reconstruction-only promise.
Require E3 per-item query-group memberships in supervised batches; items with empty membership are
excluded from both contrastive anchors and candidates, including the five missing-positive ArguAna
queries and unlabeled corpus documents. They still contribute to reconstruction and auxiliary losses.
Other labeled items without an in-batch positive can remain negatives; the contrastive sum is still
divided by the full batch size under D-011. This supersedes only D-011's treatment of empty-membership
items as negatives. This is our explicit incomplete-label convention, not an author-verified recipe.
Regression, finite-difference, independent objective-gradient, dead-feature lifecycle and evaluation
parity checks accompany the repair. Status: active.

## D-013 (2026-11-10, Samu / codex) Pair-frequency sampler and bounded GPU pilots
User authorized finalizing sampling and running a small GPU pilot. Each available positive training
qrel contributes one query and one document appearance; every remaining selected query/corpus item
appears once. Only D-007 training judgments with grade > 0 count; D-010/D-012 remain in force.
Keep pair units together and identities distinct within a batch. Pack frequent IDs first into the
least-filled compatible batches, then fill slots with singletons; seed tie/unit/batch ordering with
1227 and epoch. Preserve every appearance, including residual batches, and audit exact frequencies.
This intentionally changes upstream's row-wise shuffle and its use of all-split/zero-grade judgments;
it preserves corrected per-pair epoch frequency rather than uniformly sampling the E3 index.
No task balancing or replacement sampling is added. Empty-positive batches, if any, use reconstruction
and auxiliary losses only and are explicitly counted, never dropped or assigned synthetic labels.
Pilot two separate targets k=2 and 16, each 256 steps, with identical initialization and batch order;
Qwen dimensions 2560/10240, batch 256, Adam lr 2e-5/wd 1e-4/eps 6.25e-10, auxk 1024, beta .1/gamma 1.
Use original cached fp32 Qwen vectors, one A100, no AMP/TF32 or LoRA. Compress 64-to-target annealing
into 70% of pilot steps to exercise the entire schedule; this is not the full paper schedule or an
accuracy result. Check finite gradients, reconstruction-only exclusion, saved inference at all five
evaluation k values, and exact next-step optimizer-resume parity. Artifacts stay on scratch, small
metrics in results/E5. Full epoch budget and highest-k training policy remain open. Status: active.

## D-014 (2026-11-11, Samu / codex) One full CSRv2-linear head, annealed 64 to 2
User explicitly selected one linear model trained from k=64 to k=2, without backbone fine-tuning.
Train a fresh SAE on the original frozen Qwen3-Embedding-4B fp32 cache; do not resume the compressed
pilot schedule or load LoRA. Use the printed Qwen SAE budget of 128 epochs and batch size 256,
retaining D-013's lr/weight decay/auxk/beta/gamma, D-007 through D-012's data/loss corrections and
pair-frequency sampler. This supersedes D-003's script-default fallback for E5: there is no evidence
that the printed epoch and batch values were swapped, and backbone trainer_state cannot settle SAE
training epochs. Audit all 128 deterministic epoch plans, sum their actual batch counts, then use the
original global-step annealing formula reaching k=2 at 70% of that budget and holding it thereafter.
Evaluate the same final head at k={2,4,16,64,2560} later; no per-k retraining or held-out checkpoint
selection. This is the user's chosen single-head reproduction protocol, not a verified mapping of
the authors' Table 3 rows to checkpoints. Retain upstream imports and documented D-011 repairs.
Use one A100, fp32 without AMP/TF32; reserve 24 hours (a limit, not a runtime prediction), checkpoint
at epoch ends, every 1000 steps or 600 seconds, and before graceful time-limit exit. Save optimizer,
RNG, exact sampler cursor and source/data identities for strict resume; final checkpoint is selected
by fixed budget. Pilot timings were confounded and do not establish full-run throughput. Status: active.

## D-015 (2026-11-11, Samu / codex) Measured runtime plus 25%, replacing the 24-hour reservation
User explicitly rejected D-014's 24-hour limit and requested a good estimate plus 25%. No full job
had been submitted. Calibrate with the first two actual epochs of the 128-epoch schedule (20-minute
bounded timing allocation), retaining that checkpoint for continuation. Estimate remaining steps
from complete second-epoch walltime, including data access/packing/checkpointing; add measured
startup and first-epoch excess to account for a cold continuation node. Use near-initial k throughput
as a conservative proxy, not a claimed exact prediction at later k. Multiply the estimated remaining
runtime by 1.25 and round up to a minute. On successful calibration, automatically submit exactly one
source-guarded continuation with that limit and the saved optimizer/sampler cursor. Scientific recipe
and fixed final checkpoint selection remain D-014; only the reservation plan changes. Status: active.

## D-016 (2026-11-11, Samu / codex) Direct full training with user-selected six-hour limit
User rejected another timing allocation because queue turnaround is slow, then explicitly requested
six hours and immediate scheduling. Cancel pending calibration 29105826 (zero runtime) and submit
E5_linear_full.job directly, fresh, with 06:00:00; no calibration dependency or extra smoke. This
supersedes D-015's two-stage launch and D-014's 24-hour reservation. Existing pilot job 29072175 took
487 seconds overall; each head saw 256x256=65536 row appearances, with training-loop times 427.78s
and 11.58s. Extrapolating the slower rate over one 1902-batch epoch and the warm rate over 127 epochs,
plus 300s overhead, gives approximately four hours; this assumes transient first-use/data-access
costs and is not a validated throughput model. User's six-hour choice overrides the earlier exact
25% margin request. Scientific recipe, 128-epoch schedule, frozen Qwen cache and checkpointing are
unchanged. Status: active.

## D-017 (2026-11-12, codex) Pass batch-launch identity through positional arguments
Full job 29105891 failed before Python because TRAIN_COMMIT was absent in the batch environment.
Pass the reviewed commit, scratch output path and fresh/resume flag as explicit sbatch script
arguments; assign/export them after module initialization, and explicitly use --export=ALL for
sbatch and srun. Remove the unused mandatory TRAIN_TIME_LIMIT environment check: SLURM's time
argument controls the reservation. Locally verify the real batch script with TRAIN_* absent before
resubmission. This changes launch plumbing only; D-016's six hours and scientific recipe remain.
Status: active.

## D-018 (2026-11-12, Samu / codex) Additional H100 linear run with batch-size cap 512
User requested an additional H100 run and a larger batch. Keep A100 job 29175659 intact; use a
separate worktree, config, branch and output directory so additions cannot trip its queued source
guard. On gpu_h100 request one GPU, 16 CPUs and the same six-hour limit; raise batch-size cap from
256 to 512. Preserve pair frequencies and distinct IDs: a frequently repeated item requires at
least 1363 batches per epoch, so the actual average cannot reach 512 without changing sampling.
Audit the actual batch distribution and global schedule. Retain 128 epochs, original frozen Qwen
fp32 vectors, k64-to-2 annealing, lr 2e-5 and all other loss/optimizer settings; no AMP/TF32 or LoRA.
This is a separate batch-size experiment, since the contrastive candidate set and optimizer-step
count change. No additional GPU smoke/calibration job. Use D-017 explicit launch arguments and
local empty-environment launch validation. Status: active.

## D-019 (2026-11-12, Samu / codex) Stage verified embedding shards on node-local NVMe
User authorized SURF's --constraint=scratch-node fix. H100 job requests this constraint and requires
TMPDIR under /scratch-node on a non-GPFS filesystem. Copy each referenced embedding shard once into
that job-local directory, verify its original SHA256/shape/dtype, and mmap the local copy. Keep the
original index, data/manifest identities, sample selection, labels, sampler and optimizer unchanged;
keep checkpoints and schedules on shared scratch because node-local storage is deleted at job end.
Gracefully signal current trainer to checkpoint and exit, then resume the saved state in a new
six-hour H100 allocation with staging. Preserve original checkpoint/schedule backups. Because source
hashes change, explicitly migrate their identity only after checking unchanged non-main training
AST and every other previously hashed file; verify all tensor/optimizer/RNG/cursor contents bitwise.
Do not bypass normal strict resume checks or modify third_party. Source: SURF Snellius filesystems,
https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/85295828/Snellius%2Bfilesystems . Status: active.

## D-020 (2026-11-13, Samu / codex) Paired full-test and protected E5 evaluation
User requested both evaluations of the completed D-018 H100 linear head. Freeze checkpoint SHA256
 a1299d9b0760e75d265ccf6c5e4265743918cca31d8333b58b64910d0057efe3 and evaluate k=2,4,16,64,2560.
Compute full-test rankings once per task/k, then score both original full test and D-007 test queries:
20% held-out for the five fallback tasks; unchanged official test for NFCorpus, FiQA2018 and SciFact.
Keep the full pinned corpus in both. Full-test results include training-query overlap in fallback
tasks and are an authors-scope diagnostic, not an unbiased generalization result or an assertion
of exact paper reproduction. Primary generalization results use the protected query set. Reuse
MTEB 1.38.39 exact search, task-specific identical-ID exclusions and pytrec_eval graded nDCG@10;
preserve original judgments, including absent corpus documents. Report unrounded task means and
8-task macro means x100, retaining MTEB-rounded equivalents. Use the original frozen fp32 Qwen
cache, verified against pinned texts, query/document order and the training corpus fingerprints;
no backbone inference, training or checkpoint selection. Stage verified caches on node-local NVMe.
Save rankings and per-query metrics on scratch, and small provenance/summary files under results/E5.
Use one H100 allocation with a one-hour cap for the 40 cached retrieval runs; no GPU smoke job.
Status: active.

## D-021 (2026-11-15, codex) Qualify D-011 after E5 feature-collapse audit
The completed D-014/D-018 run is a failed literal-equation variant, not a validated reproduction of
the released author's training recipe. Withdraw the interpretation of cosine/temperature and
auxiliary variance normalization as established upstream defects: the printed equations omit details,
while both released text and image trainers deliberately implement these operations. D-011 also
removed duplicated self-positive views; D-012/D-013 changed singleton supervision and sampling.
These are material objective choices, distinct from proven label-key, split leakage and mutation bugs.
The final checkpoint has only 22/10240 features active in its last 30 training batches; same-cache
NFCorpus validation drops from dense 37.88 to head 4.60 at k2 and 10.77 at k2560. Inference parity is
exact and collapse was already evident at step309 before storage migration. Do not treat finite
loss/gradient and checkpoint parity checks as evidence of representation quality or paper fidelity.
Keep historical artifacts and production training code unchanged. A proposed future implementation-
faithful variant should preserve released loss semantics, prove numerical/gradient parity, document
necessary label/split repairs, and use fixed validation plus feature/reconstruction diagnostics;
this audit does not launch or select that experiment. See results/E5/post_result_audit/findings.json.
Status: active; supersedes only D-011's qualification of these normalization choices as defects.

## D-022 (2026-11-15, Samu / codex) New author-loss H100 run after collapse audit
User authorized a new training run with the D-021 corrections. Start a fresh shared linear head from
seed1227 on the same frozen original Qwen3-4B fp32 cache and D-007 manifest; do not resume or overwrite
the collapsed checkpoint. Retain 128 epochs, k64-to-2 over 70% of actual steps, lr2e-5/wd1e-4,
auxk1024/beta0.1/gamma1, no LoRA/AMP/TF32, and the user-requested H100 batch512 and six-hour limit.
Batch512 remains a deviation from the printed batch256 reference.
Use a separately named author objective: normalized sparse vectors, temperature0.2, two deterministic
views with self-positive identity, original positive/negative sum-and-log reduction, and the actual
upstream variance-normalized auxiliary MSE with its pre-bias/stop-gradient behavior. Extend scalar
label equality only to direct shared query-group membership and repeated item identity; do not merge
groups transitively. Unlabeled items, including the five missing-document ArguAna queries, receive
self-view instance discrimination but no fabricated external positives. This supersedes D-012's
reconstruction-only rule for this run only; historical paper-equation code/results remain unchanged.
Restore row-wise shuffling of the same D-013 pair-frequency population; allow repeated item IDs
within batches and count them correctly. No pair packing or forced in-batch qrel mate. Keep the frozen
query split, full corpus pool and multi-membership label repair as explicit deviations from upstream.
Reuse upstream initialization, architecture, scheduler, optimizer epsilon and normalized_mse. Count
activity on all three k/4k/k training forwards, as released; keep TopK nonmutating and pure inference.
Handle exactly zero residual variance before division to prevent the upstream nan-gradient corner.
Validate loss values, parameter gradients and activity counters against actual author functions on
scalar-label batches, plus singleton/duplicate/multi-membership cases and exact resume tests.
Record fixed native NFCorpus validation retrieval and training-probe feature/reconstruction diagnostics
at initialization and each epoch; no test-based tuning or checkpoint selection, final budget unchanged.
Warnings expose low feature diversity or reconstruction >10x zero baseline; finite-gradient guards
remain fatal. CPU-only preflight verifies data, all epoch schedules and initial numeric/validation
behavior. Submit the real job directly with scratch-node NVMe and explicit D-017 arguments, no extra
GPU smoke allocation. Status: active; new variant, not a claim of exact Table3 reproduction.

## D-023 (2026-11-15, Samu / codex) Match author-loss batch size to paper
User explicitly requests batch256. Supersede D-022's retained batch512 for the new author-loss
run; historical D-018 run/results remain unchanged. Cancel pending job29272641 before editing
its guarded configuration (confirmed CANCELLED with zero runtime), and submit a fresh run with
batch256 in a separate scratch directory. Keep 128 epochs, k64-to-2, H100 scratch-node, six-hour
limit and all other D-022 settings. The same 486688 row appearances yield 1902 batches per epoch
(1901x256 plus 32), 243456 optimizer steps total; annealing uses the recomputed total steps.
Recheck the actual full-data schedule and finite first-batch gradients on CPU before submission;
no extra GPU smoke job. Status: active; supersedes D-022 batch size only.

## D-024 (2026-11-16, Samu / codex) Consolidate into one working folder
User explicitly requests merging the extra checkout into the original project directory.
Use /gpfs/home3/scur0944/CSRv2_IR2 as the sole working folder going forward. Consolidate
H100 code/results/report and the earlier E3 checkout's remaining ledger commits; preserve
original uncommitted edits and copy/verify ignored logs and paper files before removing
extra worktrees. Retain Git branches/history and scratch checkpoints/embeddings. No jobs
are active at consolidation. Historical provenance paths remain unchanged as records of
where jobs executed. This supersedes D-018's separate-worktree arrangement; do not create
additional worktrees for future work without the user's explicit request. Status: active.

## D-025 (2026-11-16, Samu / codex) Two prespecified seed repeats of corrected E5
User authorizes two additional seeds to test training variance. Use seeds1228 and1229
alongside the existing seed1227, chosen before observing results. Change only seed and
run_name from configs/E5_author_h100.toml: frozen original Qwen/no LoRA, same D-007
splits, full corpus, author objective, row-shuffle, batch256, 128 epochs, k64-to-2,
optimizer and final-epoch selection. Each run has243456 steps and62296064 appearances.
Keep the fixed monitor probe (seed1227 inside TrainingMonitor) and official validation
identical; initialization and training row order vary. Do not select a winning seed.
Use one H100/scratch-node allocation per repeat, six-hour limit, fresh outputs and no
extra GPU smoke. Run the existing dual evaluator immediately after successful training
within the same allocation, avoiding a second queue wait. Bind the audited evaluation
index to each completed checkpoint only after verifying config, hash and data/split
identity; evaluate all8 tasks at k2/4/16/64/2560 under both D-020 protocols. Keep the
original project folder (D-024), preserve local edits, and retain historical provenance.
Report all three runs and mean/sample standard deviation when results are complete;
three seeds estimate variability but do not by themselves establish a causal explanation
or a statistically secure paper comparison. Status: active; no hyperparameter tuning.

## D-026 (2026-11-18, Samu / codex) Resolve released-code recipe conflicts before per-k heads
The paper's Qwen CSRv2 table specifies weight decay 1e-4 and contrastive coefficient
gamma=1, which is the recipe used by the completed seed1227/1228/1229 runs. The released
MTEB pipeline instead omits `--wd` (so `CSR_training.py` uses its default 0) and defaults
and documents `--cl_coef 0.1`. Use the authors' trainer seed1227 and target k=2 for a
2x2 controlled comparison: retain the existing (1e-4,1) run; add (0,1) to isolate weight
decay, (1e-4,0.1) to isolate the contrastive coefficient, and (0,0.1) to measure the
released settings and their interaction. Keep all other data, model, loss, sampling,
batch, schedule, optimizer, epoch, checkpoint-selection and dual-evaluation choices fixed.
Only the k=2 score is confirmatory; other k values from a target-k=2 head are diagnostics.
The paper's per-target initialization rule and released single-`--topk` train/package/eval
pipeline imply one checkpoint per reported k. After selecting the documented recipe from
the target-k=2 controls, train separate seed1227 heads for k=4,16,64,2560; do not reuse the
k=2 head as the primary result for those rows. The Qwen hyperparameter table's terminal
4096 is inconsistent with its d=2560 and Table 3; use 2560 and record this paper typo.

## D-027 (2026-11-18, Samu / codex) Paper recipe is primary; per-k heads precede code-default ablations
Supersedes D-026's experiment order after user clarification. The reproduction targets
the paper's reported numbers, so retain its weight decay 1e-4 and contrastive coefficient
gamma=1. The released pipeline's effective weight decay 0 and documented `cl_coef=0.1`
remain genuine code/paper discrepancies, but they are secondary ablations rather than the
primary recipe. Resolve the confirmed checkpoint-target mismatch first: reuse the completed
seed1227 target-k=2 run, and train seed1227 heads for target k=4,16,64,2560 with every other
paper setting unchanged. Use the paper initialization rule (64 for k<64, 4k otherwise),
subject to the released trainer's required 4k loss fitting h=10240: initial k is 64, 64, 256,
and 2560 respectively. Evaluate each row primarily with its matching target-k checkpoint.
The all-k evaluation of any one head is diagnostic only. If the matching k=2 row remains
unexplained after the per-k table is complete, revisit the code-default ablations explicitly.

## D-028 (2026-11-19, Samu / codex) Run target-k=2 code/paper recipe controls
After D-027's matching-head experiment failed to recover Table 3, user authorizes the
three remaining cells of the prespecified 2x2 target-k=2 comparison from D-026. Reuse the
completed paper cell (weight decay1e-4, gamma1, seed1227); train (wd0,gamma1) to isolate
weight decay, (wd1e-4,gamma0.1) to isolate contrastive weight, and (wd0,gamma0.1) for the
released pipeline/README combination and interaction. Keep seed1227, frozen Qwen fp32,
D-007 data, author loss, row-shuffle, batch256, k64-to-2, 128 epochs/243456 steps, Adam,
final-epoch selection and both evaluation protocols unchanged. Use 3h06m H100 scratch-node
allocations (observed maximum train+eval2h35m53s plus30m rounded up), automatic evaluation,
and treat k2 as primary; all other inference k values are diagnostic. No extra seed or smoke.

## D-029 (2026-11-19, Samu / codex) Extend the best target-k2 recipe across k and seeds
D-028 identifies weight decay0 and gamma1 as the strongest tested target-k2 recipe, reaching
17.89 full-test versus the paper's 18.47. User authorizes two follow-ups: train seed1227
matching heads for target k=4,16,64,2560, and repeat target k=2 at seeds1228 and1229 while
reusing the completed seed1227 run as the variance baseline. Keep frozen Qwen fp32, D-007
data, repaired many-to-many labels, author loss, row-shuffle, batch256, 128 epochs/243456
steps, Adam, final-epoch selection, gamma1 and both evaluation protocols unchanged. Use
initial k=64,64,256,2560 for targets4,16,64,2560 and k64-to-2 for the seed repeats. Submit
six independent 3h06m H100 scratch-node allocations with automatic evaluation and no smoke.
Matching target k is primary for the per-k table; k2 is primary for the three-seed mean and
sample standard deviation. All nonmatching inference k values remain diagnostic.

## D-030 (2026-11-28, Samu / codex) Select the target-k2 head as the E5 reproduction
Supersedes the checkpoint-primacy parts of D-026, D-027 and D-029 after their prescribed
controls completed. Use the seed1227, weight-decay0, gamma1, k64-to-2 final-epoch head as
the primary CSRv2-linear reproduction model, selected by the prespecified seed and recipe
rather than by the best test result. Evaluate that one frozen checkpoint at inference
k=2,4,16,64,2560. Use full-test scores for the direct Table 3 comparison and retain D-007
protected-heldout scores as the corrected secondary protocol. Treat k=2,4,16 as broadly
comparable to the paper (full-test17.89/25.64/36.25 versus18.47/24.82/39.09), without
claiming exact replication; the k=64 and2560 gaps remain unresolved. Separately trained
target-k heads are ablations, not reproduction rows, because they were weaker at every
nonmatching k and dramatically weaker at k64/2560. This is a reporting/model-selection
decision based on completed runs and requires no new training.

## D-031 (2026-11-28, Samu / codex) Train a linear MRL retrieval adapter and validation search
User authorizes one new model on frozen Qwen embeddings: a shared bias-free2560x2560
identity-initialized projection trained with equal-weight contrastive prefix losses at
k=2,4,16,64,2560. This is E10, a new adapted MRL baseline; native E2 remains the paper
baseline. Use query-to-document multi-positive InfoNCE (mean positive log probability),
temperature-scaled cosine, no CSR loss, reconstruction, auxiliary loss, TopK or annealing.
Deduplicate candidate documents and mark every known positive in the batch using train
qrels only; unjudged in-batch documents act as negatives. Batches are task-local and
sample one available positive per query per epoch. Queries without available positives
cannot contribute. Keep D-007 training queries, seed1227, fp32 and frozen source vectors.
Use128 query pairs/batch (up to256 embeddings; singleton tails merged) and128 query epochs;
this is not the same optimizer-step/row-exposure budget as the E5 reconstruction sampler.
First search is six fixed trials: lr={2e-5,1e-4,5e-4} x temperature={0.05,0.2}, Adam,
weight_decay0. Select the checkpoint/config by mean native-validation nDCG@10 over all
five prefixes, evaluate every8 epochs plus epoch0, retain earlier checkpoint/lower trial
index on ties. Native NFCorpus validation has324 queries and preserves E5 training data.
FiQA's500-query dev shard is referenced by the audited bundle but missing from both scratch
trees; it is excluded explicitly from this initial search. This single-domain validation
limits generalization of tuning; no claim of globally optimal hyperparameters is justified.
Training/search jobs never read test rankings or the test index. A dependent job requires
all six trials complete, freezes the validation winner, then evaluates both full-test and
protected-heldout protocols across eight tasks. Use one-hour H100/scratch-node trials:
rough upper estimate0.1s per query batch plus staging/validation allowance, then30m tolerance;
35m for the dependent selection/evaluation. These are estimates, not measured MRL timings.
No GPU smoke or additional seed jobs. Preserve checkpoint-selection and tuning-budget
differences from E5 in reporting; no statistical method advantage follows from scores alone.

## D-032 (2026-11-29, Samu / codex) Diagnose joint MRL with single-prefix controls
User authorizes k2-only and k4-only controls, retaining joint E10 as the intended model.
Reuse the E10 projector, identity initialization, frozen fp32 embeddings, training split,
query-positive sampling, task-local batches128, seed1227, Adam lr5e-4/temperature0.2/wd0,
128 query epochs and validation every8 epochs. Only the objective prefix set changes to
[2] or [4]; use the ordinary single-prefix loss without an extra1/5 multiplier. This removes
other prefix objectives and their gradients; any improvement is evidence about the joint
objective under these hyperparameters, not proof of gradient conflict specifically.
Primary comparison is fixed final epoch128 for controls AND existing joint trial5, at
matching inference k, avoiding a checkpoint-selection confound. Reuse the saved joint
last.pth and evaluate k2/4 without retraining. Also evaluate each control's native-NFCorpus
validation-best checkpoint separately; those secondary selections use their own k and are
not equivalent to joint all-five-k selection. Record each single-prefix training loss
every epoch and native-validation retrieval every8 epochs; retain existing joint histories.
Use both full-test and protected-heldout protocols, unchanged eight tasks/corpora/metrics.
No new hyperparameter sweep or GPU smoke. Two H100 scratch-node train+dual-checkpoint-eval
jobs request39m (observed max training7m + two evals <=2m +30m tolerance); the existing-joint
final-checkpoint evaluation requests31m (observed eval57s +30m rounded up). CPU checks must
verify config parity, all128 sampling plans, finite prefix gradients, final-checkpoint
selection, and current data/checkpoint identities before submission. No changes to third_party.

## D-033 (2026-11-29, Samu / codex) Bounded MRL diagnostic round and FiQA validation recovery
User authorizes all four proposed checks: untrained identity baseline, tiny-set overfit,
orthogonal initialization, and a larger document-candidate pool. Keep the linear projector
and equal-weight MRL-only objective. The CPU tiny-set diagnostic uses32 distinct SciFact
training query/document pairs, one positive per query, identity active rows, Adam lr5e-4,
temperature0.2/wd0, at most5000 updates per k2/k4; pass requires all32 strict top1 matches
for50 consecutive updates. It is an actual diagnostic, not a GPU smoke. It passed at
142/60 steps. An independent least-squares feasibility check has rank64 and residual<1e-13.
Recover the purged pinned Qwen snapshot5cf2132abc99cad020ac570b19d031efec650f2b into a
separate scratch cache. Re-encode FiQA's500 official validation queries at fp32, max length512,
left padding, original prompt and batch16. Pinned source27a168819829fe9bcd655c2df245fb19452e8e06
texts/IDs must match the old descriptor hashes; compare16 re-encoded training-query canaries
against cached fp32 vectors (min cosine>=0.99999, relative L2 error<=0.001). Save a versioned,
checksummed validation override; never replace the old shard/index or change training IDs,
embeddings, corpora or split identities. Fail closed on any canary/identity mismatch.
Two full joint-MRL configurations only: orthogonal initialization with original128-query
batches, and identity initialization with up to512 unique document candidates per original
128-query batch. Additional candidates come only from the task's training-positive document
pool; mark all known in-batch positives correctly. Preserve the original query/positive sample
order,128 epochs/14208 steps and seed1227, lr5e-4/temp0.2/wd0. The candidate control increases
document exposure and can add known positives; it does not change the query/update budget.
Log loss per prefix every epoch and retain initial/final/validation-best weights. Use both
NFCorpus and recovered FiQA validation every8 epochs for the new best-checkpoint summaries.
Primary comparisons use final epoch128 across original joint and new controls; secondary
best-checkpoint selections have a different validation criterion from the original sweep.
An evaluation-only job measures identity and original joint-final at all five k under both
test protocols, and scores surviving original checkpoints on the two validation tasks.
Submit recovery first; baseline and both training jobs depend afterok on recovery. All jobs
use one H100/scratch-node. Limits include30m tolerance: recovery40m (10m encoding/staging
estimate), baseline33m (3m two evals/validation estimate), orthogonal44m (14m estimate),
candidates51252m (22m estimate); increased validation/candidate costs are estimates, not
measured timings. No new seeds or broader sweep. Never use test scores for selection.

## D-034 (2026-11-29, Samu / codex) Train a SPLADE-style latent sparse adapter
User authorizes training the discussed adapter. E11 uses one shared2560->10240 affine
projection on the unchanged frozen fp32 Qwen pooled embeddings, followed by log1p(ReLU).
The10240 coordinates match E5 encoder output width but are learned latent features, not
vocabulary terms; this is an adapted baseline, not a standard lexical SPLADE reproduction.
Use raw dot-product multi-positive contrastive loss (mean positive log probability, as E10)
plus separate query/document FLOPS penalties sum_j(mean_batch abs(s_j))^2. No cosine,
temperature scaling, reconstruction, MRL prefix loss or training-time TopK. Reuse E10's
D-007 train queries, task-local128-query batches, sampled/deduplicated positive documents,
all-known-positive masks, seed1227,128 epochs/14208 updates, Adam lr5e-4/wd0. In-batch
negatives only; unlike original SPLADE, no additional BM25 hard negatives. Initialize
weights with torch Linear default and bias zero; all trials share identical initialization.
Bounded three-trial search lambda_q=lambda_d in{1e-4,1e-3,1e-2}; quadratically warm up
regularization during first4736 updates (one third of budget), then hold constant. These
are experimental adaptation choices, not claimed optimal SPLADE hyperparameters.
Validate on native NFCorpus and recovered FiQA every8 epochs and epoch0. Select by mean
nDCG@10 across the two tasks and fixed pruning budgets2/4/16/64/2560, earlier epoch/trial
wins ties. Natural unpruned sparsity/metrics are diagnostic and excluded from selection.
Inference pruning retains AT MOST k positive coordinates (zero vectors remain zero),
without normalization. Train all trials to completion before freezing a validation winner;
then evaluate best and final checkpoints of that selected trial at five budgets plus natural
sparsity on both full-test and protected-heldout protocols. Test results cannot select a
trial, epoch or regularization. Log rank/FLOPS/total losses, nnz, zero vectors and validation
curves. Use H100 scratch-node jobs:55m per trial (25m estimated for4x MRL projection width
and expanded validation +30m tolerance),40m selection/two-checkpoint eval (10m estimate+30m).
These are estimates from E10, not measured E11 timings. No additional seed or GPU smoke.

## D-035 (2026-12-05, Samu / codex) Extend inference budgets and freeze three-model handoff
User requests the supervisor's powers-of-two evaluation for all three trained adapters,
and the correct checkpoints for a collaborator. Evaluate k=2,4,8,16,32,64,128,256,512,
1024,2048,2560 (doubling from the existing minimum2, plus the full2560 endpoint).
This extends the paper's five-budget grid; no training, tuning, checkpoint reselection,
new seed or backbone encoding. Freeze E5 D-030 seed1227/wd0/gamma1 final128; E10 original
six-trial winner trial5 validation-best epoch40; E11 trial2/lambda0.01 best epoch128
(verified identical weights to final128). Preserve original checkpoint hashes and recipes.
Use both existing full-test and D-007 protected-heldout protocols, identical eight tasks,
fp32 source caches, exact search and graded nDCG@10. Repeat the original five budgets as
regression anchors alongside seven added budgets. MRL's added prefixes were not explicit
loss targets; report them as inference generalization, not newly trained prefixes.
Keep CSRv2-linear TopK-before-ReLU and cosine, MRL prefix truncation and cosine, and
SPLADE-style log1p-ReLU/positive TopK with raw dot product. The latter is a latent adapter,
not lexical SPLADE. Use a separate evaluation entry point so historical selection and
training configs remain immutable. One H100/scratch-node evaluation-only job has a40m
limit (approximately10m staging/evaluation allowance plus30m tolerance); no GPU smoke.
Package original selected checkpoints, inference-only tensor exports, a standalone loader,
checksums, exact preprocessing/scoring instructions and real-vector all-budget parity
checks. Keep large files on scratch and small provenance under results/model_handoff/;
no external message is sent without a resolved recipient/channel.

## D-036 (2026-12-08, Samu / antigravity) E12 Phase 1 sparse mechanisms and interpretability
Discard E4 (unsupervised CSR) and exclude linear_mrl (dense signed projection without
non-negative sparse activation) from sparse-neuron analyses. Run inference-only Phase 1
analyses on the existing audited fp32 eight-task retrieval caches (240,884 docs, 7,344
test queries; no retraining or backbone encoding):
- Primary models (all modules A/B/C): released Y-Research-Group/CSRv2-retrieval (LoRA
  backbone cache released_ckpt_fp32 + SAE loaded in fp32), E5 selected csrv2_linear
  (D-030 wd0/gamma1 seed1227), and E11 selected linear_splade (D-034 lambda=0.01).
- Diagnostic E5 controls (modules A/B DF-skew only): paper-recipe wd=1e-4 target-k=2
  (seed1228; seed1227 checkpoint purged on scratch), wd=0 target-k=64, and first-attempt
  collapsed E5 head.
- Module A (Dead neurons): document/query dead-neuron ratio, rare-neuron ratios, nnz and
  zero-vector counts across k in {2,4,8,16,32,64,2560} (+ natural unpruned for SPLADE),
  plus per-task dead-neuron counts and saved checkpoint stats_last_nonzero buffers.
- Module B (Most active / hub neurons): DF distribution, Gini, top-1/10/100 posting share,
  expected FLOPS collision cost, 8-task normalized entropy, and causal top-m DF neuron
  masking ablation (m in {1,5,10,20,50,100}, both post-TopK and pre-TopK replacement, plus
  3-seed random-alive controls at m in {10,50}) scored with exact nDCG@10 on both full-test
  and D-007 held-out protocols at k in {2,16,64}.
- Module C (In-domain SAE interpretability): forward quantitative task purity, within-task
  dense coherence lift vs same-task random baseline, positive-pair query-doc co-activation
  lift, and deterministic c-TF-IDF distinctive terms + top-5 doc snippets for stratified
  neurons at k in {2,64}; inverse centroid-to-direction mapping on (1) the 8 MTEB task
  centroids and (2) human-judged qrels micro-clusters (queries with >=5 judged positives).
One H100 scratch-node job (45m limit, ~10m expected + 35m tolerance); verify all 17
released_ckpt_fp32 cache shards and unmasked baseline nDCG@10 anchors.

## D-037 (2026-12-15, Samu / codex) E12 Phase 2 transfer and Phase 3 measured retrieval
User requested both follow-ups. Freeze D-036's three primary heads and compare the eight
MTEB corpora with the team's MS MARCO v1 passage dev/small subset (1M passages including all
7,433 judged positive IDs, 6,980 queries, seed42). Use the existing fp32 E7 caches with
query instructions and raw passages. Document prompting thus differs from the MTEB adapter
cache. No new training or backbone encoding. This tests transfer across datasets, without
assuming MS MARCO was unseen by the authors or during pretraining. Do not mix with Table 3.
Phase 2 compares document frequency ranks, top-100 hub overlap, dead features, and the
semantic alignment of the same feature's highly activating documents across corpora at
k=2,16,64. Compare text profiles to shuffled features of similar frequency, report sample
coverage, and measure judged query-passage coactivation versus random pairs. Check for
duplicate texts. Keep documents, per-query scores and embeddings on scratch.
Phase 3 uses the same fixed budgets and an exact CPU inverted index. Contrast unmasked,
drop after TopK, and replace before TopK using 100 highest MS MARCO document-frequency
features, with size-matched random alive controls. Select masks without query judgments.
Measure actual index bytes, build time, postings, single-thread top-10 latency with warmup
and repeats, and all-query MRR@10 and nDCG@10 x100. Keep zero scores, break ties by lower
passage row, check against independent exact search. Separate projection and index work.
Precompute top 164 features to support exact replacement. Use Snellius Genoa CPU jobs,
source guarded, locked environment, fp32 and no GPU reservation. Status active.

## D-038 (2026-12-15, codex) Run D-037 on interactive CPU allocation
The gpuuva090 account has no genoa or rome batch budget. Use the supported interactive
partition (two CPU cores, shared Rome nodes), bounded-memory projection from the verified
D-035 portable weights and D-036 released weights, and single-thread timing on one pinned
CPU. Randomize timing order, report dispersion and avoid comparisons to dedicated nodes.
Supersedes D-037's Genoa choice only. No GPU or new dependency. Status active.

## D-039 (2026-12-15, Samu / codex) E13 non-retrieval Table 1 extension
User requests the five non-retrieval families in Overleaf 73d8897. Extend D-001 for these
15 new family-level adapters. Preserve retrieval and native E9 MRL. Use the E9 English
task list, MTEB 1.38.39 transformations and pinned datasets, Qwen3-Embedding-4B 5cf2132
fp32, length 512, left padding, batch 16 and task prompts except on reranking candidates.
Rebuild expired caches with checked input hashes. Use official train only in families
where available (classification, STS, reranking). Other tasks in those families contribute
test scores only. Never pool validation with training. Keep every official test row there.
Clustering and pair classification have no native training split. Adapt D-007 by reserving
20% of unique groups (ceil, sorted, RandomState 42) in the transformed test data. Group
clustering by normalized titles with aligned Bio/Med title and abstract IDs, Twitter pairs
by connected component and Sprint by first sentence (one giant candidate component).
Keep entire held-out pairs. Remove boundary rows from training, including reversed pairs
and any overlap with normalized held-out text across tasks of a family. Exclude validation
example identities and remove test queries and candidates even inside reranking lists.
Freeze IDs, prompts, checksums and counts before fitting. No full-test accuracy claims on
fallback families. Their held-out means cannot directly fill the existing E9 comparison.
Same splits for all three heads. Report the E9 metrics at 2/4/16/64/2560, unweighted by task.
Status active.

## D-040 (2026-12-15, codex) Fixed-budget family training for E13
Fresh 128 epochs, seed 1227, no tuning, final epoch for all three methods. Reuse D-030
CSRv2-linear author objective, shuffled rows, 256 batch, 64 to 2, Adam 2e-5, wd0, gamma1.
Use task-specific class labels and full hierarchical label paths, STS raw score >=3 as
upstream, pair label 1 and reranking positive lists. Unpaired items retain self views.
Transfer E10 and E11 selected learning rate 5e-4, temperature .2 for linear MRL, FLOPS
.01 for latent linear SPLADE with quadratic one-third warmup, task-local 128-anchor
batches with one sampled positive and all known batch positives. No retrieval weights
or checkpoint search. Use in-batch negatives. Distinguish E13 fixed-final selection
from E10's original epoch-40 winner. Use E9 metric definitions including cosine for
pair AP, STS Spearman and reranking MAP for every model. E13 extends the retrieval
study and does not create published paper targets. Keep all raw data on private scratch.
Status active.
