# Exact custom blocked-posting scorer

`gpu_blocked` is the single retained custom scorer. Source lives in
`src/csrv2_repro/performance/gpu_inverted/blocked.py` and `blocked.cu`.
The shared `index.py` provides document posting lists and full nonzero query
packing, also used by the GPUSparse adapter.

Preparation accepts documents only. Each feature list is divided into fixed
1024-document tiles, preserving original document IDs. Online queries are packed
without truncation. CUDA blocks accumulate exact matching contributions in shared
memory and write dense query-by-document scores. Allocation, initialization and
accumulation belong inside scoring time. No document matches or query-specific
plans are cached offline. Complete search adds exact top10 and block merging.

```bash
uv run --frozen python -m csrv2_repro.performance.benchmark \
  --config configs/performance/extensions/csrv2_blocked_scoring.toml --preflight-only
sbatch jobs/snellius/E7_performance.job benchmark \
  configs/performance/extensions/csrv2_blocked_scoring.toml
```

The full-sweep config is a runnable future configuration, not a claim that a new
sweep was measured during cleanup. CUDA fixtures retain tile boundaries, partial
last tiles, signed/changed/zero queries and tied scores. Saved pilot measurements
remain in ignored results/shared scratch. Discarded atomic, balanced and gather
implementations and their one-off runners can be recovered from `632b7bf`.
