# Claims — work in progress (edit in place, keep short)

One row per active claim. Add a row BEFORE starting; delete it when done (and append to log.md).
A claim older than 48h without a log entry is stale: ask its owner before taking it over.

| Since (UTC date) | Owner (person/agent) | Exp/area | Paths touched | Branch |
|------------------|----------------------|----------|---------------|--------|
| 2026-11-07 | francesco/claude | E9 (5 other task types done; open: reranking prompt check, jobs 29111517/21/25) | src/csrv2_repro/{common,encoders,e0_released_ckpt,e1_dense_backbone,e2_mrl}.py, configs/E9_*, jobs/snellius/E9_*, scripts/{submit,prefetch}_E9.*, results/E9/ | main (ledger) / new branch for D-entry |
| 2026-12-01 | francesco/claude | E11 (CPU ANN: Seismic vs FAISS on MS MARCO 1M) | src/csrv2_repro/e11_cpu_ann.py, configs/E11_*, jobs/snellius/E11_*, pyproject.toml, uv.lock, results/E11/ | francesco/E11-cpu-ann |
| 2026-12-01 | francesco/claude | E11.2 (two-stage CSRv2: prefix candidates + k=64 rescore) | src/csrv2_repro/e11_2_*.py, configs/E11.2_*, jobs/snellius/E11.2_*, results/E11.2/ | francesco/E11.2-cascade |
