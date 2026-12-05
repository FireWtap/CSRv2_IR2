# Three selected frozen-Qwen adapters — portable handoff

These are the existing selected models, with **no retraining**. Use inference budgets
`2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 2560`.
The last value is the full Qwen dimension, not a power of two.

| Directory | Selected checkpoint | Representation | Scoring |
|---|---|---|---|
| `csrv2_linear` | E5 seed1227, wd0, gamma1, final epoch128, k64→2 | 10,240 coordinates; TopK of preactivations, then ReLU | Cosine |
| `linear_mrl` | E10 original joint trial5, lr5e-4, temperature0.2, validation-best epoch40 | 2,560 projected coordinates; first k retained | Cosine after truncation |
| `linear_splade` | E11 trial2, lambda_q=lambda_d0.01, best epoch128 | 10,240 latent coordinates; log1p(ReLU), then positive TopK | Raw dot product; no output normalization |

Each directory contains the exact original `original_checkpoint.pth`, an inference-only
`head.safetensors`, and `metadata.json` binding both to the source result and training
provenance. The original checkpoint is retained for audit; the portable loader needs only
the safetensors and metadata files. E11 best and final have identical model weights.
Do not substitute E10's final128, single-prefix, orthogonal or candidates512 controls.
Do not substitute a separately trained per-k CSRv2 head or the released LoRA model.

## Run from the extracted directory

Use Python3.11, torch2.7.0 and safetensors0.5.3 (already in the reproduction's locked env).
For an independent environment, uv can supply these without changing another project:

```bash
uv run --python 3.11 --with torch==2.7.0 --with safetensors==0.5.3 python verify_bundle.py
```

The verification checks every file hash and real-vector score canaries at every budget.
It does not load the original pickle checkpoints. The canaries contain public benchmark
embedding vectors, not model text prompts or private messages.

```python
import torch
from inference import load_head

head = load_head('csrv2_linear', device='cuda')  # or linear_mrl / linear_splade
# q and d: original Qwen fp32, L2-normalized embeddings of shape [N, 2560].
q = q.to(device='cuda', dtype=torch.float32)
d = d.to(device='cuda', dtype=torch.float32)
with torch.inference_mode():
    q_codes = head.encode(q, k=8)
    d_codes = head.encode(d, k=8)
    scores = head.similarity(q_codes, d_codes)
```

The loader preserves the full coordinate space. Sparse index implementations must store
feature IDs with values: do not compare packed top-k values after discarding their IDs.
MRL outputs are zero-padded to2560 for evaluator compatibility; `codes[:, :k]` is equivalent.
The loader does not silently renormalize input vectors or change output scoring rules.
Use modest batches; a full query×document score matrix can exceed device memory.

## Exact backbone input contract

All three heads consume **original frozen Qwen/Qwen3-Embedding-4B**, revision
`5cf2132abc99cad020ac570b19d031efec650f2b`. They do not consume embeddings from the released
CSRv2 LoRA backbone. Use fp32, last-token pooling, max length512, left padding, and
L2-normalized2560-dimensional output. The original extraction used batch16.
For matching the recorded eight-task results, apply the exact `task_prompts.json`
instruction to BOTH queries and documents. This is the training-cache protocol;
query-only document preprocessing is a different experiment.

Text construction, document order and identical-ID exclusions also matter for exact
MTEB replication: use the audited repository evaluator with mteb1.38.39,
sentence-transformers5.0.0 and transformers4.55.0, or the already-verified cached vectors.
The backbone, embedding caches and large retrieval corpora are not included here.

## What the added budgets mean

No model needs retraining to produce the added k values. E5 uses one target-k2 head
at all inference budgets. E10 was trained with explicit prefix losses at2,4,16,64,2560;
the other prefixes are inference-generalization measurements, not independently
optimized prefix targets. E11 was trained with sparsity regularization and no training-time
TopK; pruning retains at most k positive features. Its features are latent, not vocabulary
terms, so this is a SPLADE-style adapter, not standard lexical SPLADE.

Retain the existing model selection while comparing curves. Training with more MRL
prefix losses would be a separate experiment, not necessary to evaluate these checkpoints.

## Evaluation and provenance

The expanded sweep uses the eight original retrieval tasks, graded nDCG@10 ×100 and
both protocols. Full test has training-query overlap for five tasks and supports the
paper-scope comparison; D-007 protected heldout excludes those training queries and is
the generalization view. All methods search the same full corpora. Do not mix their scores.

`manifest.json` records training configs, source commits, upstream commit, training job
IDs, checkpoint hashes, input-shard hashes and all-budget CPU export parity. `SHA256SUMS`
protects the entire bundle. New evaluation results are recorded separately under each
experiment's `expanded_k/` results directory after completion; they do not alter this
frozen model handoff.
