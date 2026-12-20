# When Does Ultra-Sparsity Pay Off?
## Reproducing CSRv2 for Neural Retrieval

This UvA Information Retrieval 2 study evaluates [CSRv2](https://arxiv.org/abs/2602.05735) on Qwen3-Embedding-4B. We compare ranking quality, the cost of returning the top ten passages, and what a shared sparse feature tells us about a passage.

**A first result to check** is Table 1. Across eight retrieval tasks, released CSRv2 with two features scores **23.10** nDCG@10 × 100. The first 16 coordinates of Qwen score **14.95** and the full 2,560 dimensions score **55.88**. The first number in the original study was 23.93. The CSV keeps published and reproduced scores in adjacent columns.

## Reproduce the report on a CPU

Use the **submission ZIP** for the shortest path. Extract it, open a terminal in the directory containing this README and install [uv](https://docs.astral.sh/uv/) if needed. The first run downloads Python 3.11 and the locked analysis dependencies as needed. The analysis uses local measurements and needs no GPU, dataset credentials, model download or cluster access.

```bash
uv run --frozen --python 3.11 scripts/replay.py quickstart
uv run --frozen --python 3.11 scripts/replay.py verify
uv run --frozen --python 3.11 scripts/replay.py reproduce
```

1. **Quickstart** runs a small retrieval task on four texts. The first hits should be `d3` and `d1`.
2. **Verify** checks the measurement file's SHA-256, computes **260 values** across seven tables and compares them with the manuscript at its printed precision. It checks three bootstrap intervals and the CPU sweep counts `[1252, 652, 134]`. A failed check exits with an error.
3. **Reproduce** writes **33 files** and `summary.json` under `results/report/replay/`. Open `table1.csv` through `table7.csv` and `figure1.pdf` through `figure5.pdf`. PNGs and supporting CSVs expose the measurements behind the text. The summary records package versions, available Git revisions, input checksum and output hashes.

**Using Git instead of the ZIP** requires the companion `csrv2-v1.json.gz` from the submission. Git tracks code and configurations. Extract `outputs/csrv2-v1.json.gz` from the ZIP into the same path in the checkout, or set `CSRV2_BUNDLE` to the file's absolute path. Quickstart works without it. The expected SHA-256 is `b57f754b549836c59011512b572210902cbd163674cd028848e78b9a49b5c3c2`.

## Find a claim

| Question | Report | Inspect in the notebook | Supporting output |
| --- | --- | --- | --- |
| RQ1. Which scores reproduce and transfer? | Tables 1–3, Figure 1 | [MTEB, Mixed 1M and MS MARCO](notebooks/01_reproduction.ipynb) | `adapter_scores.csv`, `encoding.csv`, `scoring.csv`, `equal_storage.csv`, `intervals.csv` |
| RQ2. When is sparse search faster? | Tables 4, 5 and 7, Figures 2–3 | [GPU throughput, CPU latency and transfer](notebooks/02_efficiency.ipynb) | `gpu_rates.csv`, `cpu_settings.csv`, `cpu_repeats.csv`, `workload.csv` |
| RQ3. What do the features represent? | Table 6, Figures 4–5 | [Feature overlap, inactivity and replacement](notebooks/03_interpretability.ipynb) | `feature_terms.csv`, `overlap.csv`, `lifts.csv`, `transfer.csv`, `inactivity.csv`, `interventions.csv` |

Use one selector at a time. A separate output directory keeps each invocation's summary with its files.

```bash
uv run --frozen --python 3.11 scripts/replay.py reproduce --rq 2 --out outputs/rq2
uv run --frozen --python 3.11 scripts/replay.py reproduce --table 3 --out outputs/table3
uv run --frozen --python 3.11 scripts/replay.py reproduce --figure 4 --out outputs/figure4
```

### What the CPU run establishes

The [analysis code](src/csrv2_repro/report/) averages task scores, resamples paired per-query contributions, aggregates timers, selects CPU operating points and computes intervention effects. The archive contains measurements, aggregate feature terms and separately transcribed targets. It omits texts, model weights and raw embedding matrices. Some quantities survive only as summaries, including mean times for the MS MARCO scoring control. The Mixed 1M and GPU search experiments retain batch timings.

Replaying the analysis cannot measure new hardware or establish that a fresh training run learns identical weights. The [experiment guide](docs/experiments.md) maps each table and figure to the data, configurations, commands, hardware and checkpoints needed to collect new measurements. It also explains the differences between full-test and held-out comparisons.

## Run the notebooks and tests

For development use the Git checkout with its pinned submodules. From the project root on Linux, run the following commands. The full environment includes PyTorch, MTEB, model libraries and notebook support and uses several GB of disk.

```bash
git submodule update --init --recursive
uv sync --frozen
uv run --frozen python -m csrv2_repro verify
uv run --frozen python scripts/check_notebooks.py
uv run --frozen pytest -q
uv run --frozen ruff check src scripts tests
```

Open [00_quickstart](notebooks/00_quickstart.ipynb) in a Jupyter editor using `.venv/bin/python`. It uses local text and handwritten digits. The other three notebooks use the same measurement file as the CLI. The notebook check runs each in a fresh kernel and leaves the files free of execution state. Tests that require unavailable hardware or data report skips. Use `pytest -rs` to see reasons.

## Use another model or collection

The [retrieval API](src/csrv2_repro/retrieval.py) takes two dictionaries of IDs to text and an encoder that returns one vector per text. In the full environment, run this example in a notebook cell or save it as a Python file and run it with `uv run --frozen python`. The first call downloads MiniLM.

```python
from sentence_transformers import SentenceTransformer
from csrv2_repro.retrieval import retrieve

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    device="cpu",
)
queries = {"q1": "What do bees collect?", "q2": "How do I charge my phone?"}
corpus = {
    "a": "Bees gather nectar from flowers.",
    "b": "Connect your phone to a USB charger.",
    "c": "The river flows into the sea.",
}
hits = retrieve(queries, corpus, model.encode, top_n=2)
assert hits["q1"][0] == "a" and hits["q2"][0] == "b"
```

Pass `encode_queries=` for different query instructions. Pass `width=` to test a prefix before cosine normalization. For precomputed matrices, `rank(queries, documents, top_n=10, block_size=8192)` returns document row indices and breaks ties by input order. The trained Qwen adapters require their original 2,560-dimensional inputs. A new encoder needs compatible heads trained on its own embeddings.

## Repository map

| Path | Purpose |
| --- | --- |
| [configs](configs/) | TOML experiment parameters, model checksums and data partitions |
| [src/csrv2_repro](src/csrv2_repro/) | Encoders, training, evaluation, search, feature analysis and report generation |
| [scripts](scripts/) | Data preparation, preflight checks, launchers, collectors and CPU replay |
| [jobs](jobs/) | Slurm jobs for Snellius and DAS-6 |
| [third_party](.gitmodules) | Read-only CSRv2 and GPUSparse submodules, pinned by Git |
| [tests](tests/) | Protocol, numerical and portability checks |
| [docs](docs/experiments.md) | Experiment instructions and detailed methodology |

The numbering above follows **our report**. [Published targets](docs/reproduction/targets.md) use the numbering of Guo et al. The original implementation is maintained by [Y-Research-SBU](https://github.com/Y-Research-SBU/CSRv2).
