# Claims — work in progress (edit in place, keep short)

One row per active claim. Add a row BEFORE starting; delete it when done (and append to log.md).
A claim older than 48h without a log entry is stale: ask its owner before taking it over.

| Since (UTC date) | Owner (person/agent) | Exp/area | Paths touched | Branch |
|------------------|----------------------|----------|---------------|--------|
| 2026-11-03 | francesco/claude | E0, E1, E2, E6b | src/csrv2_repro/, configs/E0_*, configs/E1_*, configs/E2_*, configs/E6b_*, jobs/snellius/E0_*, jobs/snellius/E1_*, jobs/snellius/eval8_* | francesco/E0-E1-eval |
| 2026-12-05 | codex | E5/E10/E11 expanded-k evaluation and checkpoint handoff | src/csrv2_repro/*handoff*, src/csrv2_repro/expanded_k_evaluate.py, scripts/*handoff*, scripts/*expanded*, configs/*expanded*, jobs/snellius/*expanded*, tests/test_handoff_inference.py, docs/reproduction/model_handoff.md, results/model_handoff/, ledger/ | codex/E5-E10-E11-expanded-k |
