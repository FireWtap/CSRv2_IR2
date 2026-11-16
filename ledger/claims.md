# Claims — work in progress (edit in place, keep short)

One row per active claim. Add a row BEFORE starting; delete it when done (and append to log.md).
A claim older than 48h without a log entry is stale: ask its owner before taking it over.

| Since (UTC date) | Owner (person/agent) | Exp/area | Paths touched | Branch |
|------------------|----------------------|----------|---------------|--------|
| 2026-11-03 | francesco/claude | E0, E1, E2, E6b | src/csrv2_repro/, configs/E0_*, configs/E1_*, configs/E2_*, configs/E6b_*, jobs/snellius/E0_*, jobs/snellius/E1_*, jobs/snellius/eval8_* | francesco/E0-E1-eval |
| 2026-11-16 | codex | E5 two additional seeds and automatic dual eval | configs/E5_author_seed*.toml, jobs/snellius/E5_author_seed.job, src/csrv2_repro/e5_seed_evaluate.py, tests/test_e5_seed_evaluate.py, results/E5/seed_variance/, ledger/ | codex/review-friend-results |
