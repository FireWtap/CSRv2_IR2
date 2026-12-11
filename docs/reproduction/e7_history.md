# E7 history before the performance refactor

Checkpoint **dff3b05** preserves the complete pre-refactor source/configs/jobs.
Use `git show dff3b05:<path>` or a separate worktree to inspect an old diagnostic.
Results, embedding caches and original notebooks were not deleted or rewritten.
Do not run old config files against the new runner: layouts/timing scopes differ.

| Stage | Result directory under results/E7/ | Interpretation |
|---|---|---|
| SciFact encoding smoke | e7_smoke_qscht8pb | 24 documents/8 queries, not 1M encoding |
| Cached pilot | retrieval8_cached_pilot | 240,884 corpus rows |
| Original 1M baseline | retrieval8_repeated_1m | Old document-major selection, scoring + top-10 |
| Distinct/repeated control | retrieval8_duplicate_control | Matched-size duplication comparison |
| Single block / sparse queries | retrieval8_1m_single_block, retrieval8_1m_sparse_queries | Early layout/scorer comparisons |
| Selectors | retrieval8_1m_selector_comparison | Two sorts vs densify vs padded top-10 |
| Initial one-block sweep | retrieval8_1m_single_block_sweep | Incomplete at k64 |
| Main block sweep | retrieval8_1m_main_b{16384,65536,262144,1000000} | 51/52 cases; native sparse; 20 separately profiled batches |
| Native diagnostics | retrieval8_1m_sparse_diagnostics_* | Indices, algorithms, layouts, postings, overlap |
| Buffer / feature / trace controls | retrieval8_1m_spmm_{buffer,inputs,trace} | Scoring only; contiguous RHS/output reuse |
| Sparse duplication control | retrieval8_200k_sparse_duplicate_control | k64, five paired corpora |
| Author reproduction | retrieval8_1m_author_scoring | Job 29610024; 12 complete cases, author internal scoring/preparation |

The new author attachment (D-033) superseded the assumption that stock PyTorch
sparse multiplication reproduces Table 16. That table uses ms per 512-query
batch, one full-corpus multiplication, and excludes query-dependent preparation
and top-10. Preserve the old findings as implementation diagnostics, not failed
measurements of the same kernel. Details remain in the checkpoint's e7.md,
e7_audit.md, e7_latency_sweep.md and append-only ledger.

Current commands and measurement definitions: [E7 guide](e7.md).

## Cleanup checkpoint (D-070)

Git checkpoint `632b7bf` contains the complete code and notebooks before cleanup:
repeated cached corpora, atomic/balanced/gather/vector diagnostics, old SciFact
smokes and paired LoRA timing experiments. Use `git show 632b7bf:<path>` to inspect
those historical implementations. Current executable workflows use explicit
real-corpus manifests; only MS MARCO and original-corpus report notebooks remain.
Saved results, scratch artifacts and frozen submission runtimes were not removed.
Earlier experiments with different timer scopes/layouts are historical evidence,
not interchangeable measurements of the current setup. The LoRA merge check
now lives in the production encoder and its tests; save/resume checks remain.
