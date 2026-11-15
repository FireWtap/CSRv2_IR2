# Claims — work in progress (edit in place, keep short)

One row per active claim. Add a row BEFORE starting; delete it when done (and append to log.md).
A claim older than 48h without a log entry is stale: ask its owner before taking it over.

| Since (UTC date) | Owner (person/agent) | Exp/area | Paths touched | Branch |
|------------------|----------------------|----------|---------------|--------|
| 2026-11-03 | francesco/claude | E0, E1, E2, E6b | src/csrv2_repro/, configs/E0_*, configs/E1_*, configs/E2_*, configs/E6b_*, jobs/snellius/E0_*, jobs/snellius/E1_*, jobs/snellius/eval8_* | francesco/E0-E1-eval |
| 2026-11-15 | codex | E5 author-loss rerun, replace pending job with batch256 | src/csrv2_repro/author_sae.py, src/csrv2_repro/sae_*, src/csrv2_repro/training_monitor.py, scripts/preflight_e5_author.py, tests/test_author_*, configs/E5_author_*, jobs/snellius/E5_author_*, results/E5/author_loss_fp32/, ledger/ | codex/E5-h100-linear |
