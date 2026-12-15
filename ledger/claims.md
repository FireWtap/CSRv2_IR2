# Claims — work in progress (edit in place, keep short)

One row per active claim. Add a row BEFORE starting; delete it when done (and append to log.md).
A claim older than 48h without a log entry is stale: ask its owner before taking it over.

| Since (UTC date) | Owner (person/agent) | Exp/area | Paths touched | Branch |
|------------------|----------------------|----------|---------------|--------|
| 2026-12-06 | niccolo/codex | E10 verify completed full GPUSparse sweeps | results/E7/*gpusparse_{scoring,search}/verification.json, outputs/experiments/gpusparse_sweep/verify_results.py, docs/reproduction/gpusparse.md, ledger/ | niccolo/performance-refactor |
| 2026-11-23 | niccolo/codex | E10 checkpoint current work, then NanoMSMARCO transfer diagnostic | ledger/, configs/E10_*, src/csrv2_repro/e10_transfer.py, tests/test_e10_transfer.py, jobs/snellius/E10_transfer.job, docs/reproduction/e10.md | niccolo/E7-profiling -> niccolo/E10-msmarco-transfer |
| 2026-11-07 | francesco/claude | E9 (5 other task types done; open: reranking prompt check, jobs 29111517/21/25) | src/csrv2_repro/{common,encoders,e0_released_ckpt,e1_dense_backbone,e2_mrl}.py, configs/E9_*, jobs/snellius/E9_*, scripts/{submit,prefetch}_E9.*, results/E9/ | main (ledger) / new branch for D-entry |
| 2026-12-01 | francesco/claude | E11 (CPU ANN: Seismic vs FAISS on MS MARCO 1M; + SPLADE-v3) | src/csrv2_repro/e11_cpu_ann.py, scripts/plot_E11.py, configs/E11_*, jobs/snellius/E11_*, pyproject.toml, uv.lock, results/E11/ | francesco/E11-cpu-ann |
| 2026-12-15 | codex | E12 Manim short | scripts/feature_film/, docs, results/E12, outputs/feature-film | codex/E12-feature-film |
| 2026-12-15 | codex (report) | Theory and training setup | outputs/overleaf-results/, Overleaf manuscript, ledger/ | Overleaf Git |
| 2026-12-15 | antigravity | E11 full CPU rerun (DAS-6 48c + linear adapters) | notebooks/E11_cpu_pareto.ipynb | main |
