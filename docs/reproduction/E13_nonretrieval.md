# E13 · Non-retrieval training for Table 1

E13 fits one head per task family on frozen Qwen3-Embedding-4B. Table 1 uses the CSRv2-linear results from this experiment. Dense Qwen, native MRL and released CSRv2 come from E9. The [experiment configuration](../../configs/E13_nonretrieval.toml) sets seed 1227, 128 epochs and fixed final selection. The evaluation budgets are 2, 4, 16, 64 and 2,560.

## What counts as a row

The audit counts rows after the pinned MTEB 1.38.39 transformations and overlap removal. Reranking rows include a query and its candidates. STS and pair classification rows contain sentence pairs. Clustering counts include repeated appearances before MTEB subsampling and bootstrapping.

| Family | Tasks | Training rows | Evaluation rows | Evaluation split | Metric × 100 |
| --- | ---: | ---: | ---: | --- | --- |
| Classification | 10 | 184,788 | 50,610 | Official test | Accuracy |
| Clustering | 8 | 256,977 | 64,140 | Grouped holdout | V-measure |
| STS | 10 | 6,849 | 24,397 | Official test | Cosine Spearman |
| Pair classification | 2 | 47,685 | 30,224 | Grouped holdout | Cosine AP |
| Reranking | 3 | 16,236 | 7,345 | Official test | MAP |

All ten classification tasks, STS12, STSBenchmark, STS22.v2 and StackOverflowDupQuestions supply official training rows. The remaining seven STS tasks and two reranking tasks measure transfer within their family. Classification probes also use the filtered train pool.

Clustering and pair classification lack official training rows. The splitter reserves 20% of unique groups for evaluation with seed 42, rounded up. Clustering groups repeated titles and aligns BioRxiv and MedRxiv abstracts with their titles across tasks. TwitterURLCorpus groups connected pairs by both endpoints. SprintDuplicateQuestions forms one connected component. We group its first sentences and discard training pairs touching held-out text. Of the 6,175 remaining Sprint training pairs, 42 are positive.

The audit checks normalized text across all tasks within each family, including reranking candidates. It cannot rule out semantic duplicates or prior exposure during pretraining. E9 uses the full clustering and pair classification tests. A direct comparison with trained heads on these tasks would require re-scoring the comparators on the same holdouts.

## Prepare and submit

Run [the cluster setup](../experiments.md#requirements-and-conventions) first. Download the pinned model files and datasets on a network-enabled node. Encoding checks each model file against the [reference hashes](../../configs/qwen3_4b_checksums.json).

```bash
source jobs/snellius/env.sh
export E13="$SCRATCH_ROOT/E13" HF_HOME="$SCRATCH_ROOT/E13/hf"
export PYTHONHASHSEED=0
uv run --frozen python - <<'PY'
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

spec = json.loads(Path("configs/qwen3_4b_checksums.json").read_text())
cfg = spec["dense_config"]
snapshot_download(cfg["model"], revision=cfg["revision"],
                  local_dir=Path(os.environ["E13"]) / "qwen",
                  allow_patterns=list(spec["model_snapshot_files"]))
PY
uv run --frozen python -m csrv2_repro.e13_data
uv run --frozen python scripts/audit_e13.py
uv run --frozen python scripts/preflight_e13.py
uv run --frozen pytest -q tests/test_e13.py
```

Check `results/E13/splits.json` for zero training/evaluation overlap and `results/E13/preflight.json` for the three objectives. Each family trains CSRv2-linear with zero weight decay, Linear MRL with the joint prefix loss and SPLADE-linear with a FLOPS penalty. The submitter records each encoding job and schedules the corresponding training jobs with Slurm dependencies. To run a smaller experiment limit the family list. The collector expects the full set.

```bash
rev=$(git rev-parse HEAD)
families=(classification clustering sts pair_classification reranking)
uv run --frozen python scripts/submit_e13.py encode "${families[@]}"
uv run --frozen python scripts/submit_e13.py train "${families[@]}"
# After every training job succeeds
sbatch jobs/snellius/E13_collect.job "$rev"
```

Submission records live under `results/E13/<family>/`. Keep them available for collection. The CPU collector verifies 15 checkpoints, 495 task scores and 75 means, then writes per-family summaries and `results/E13/table1_nonretrieval.csv`. The jobs store model checkpoints under `$E13/runs/`. Source `jobs/snellius/env.sh` again before running other experiments to restore the usual Hugging Face cache.
