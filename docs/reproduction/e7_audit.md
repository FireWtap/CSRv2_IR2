# E7 audit · 18 November 2026

Reviewed all 34 E7 result JSONs from Snellius, the current profiling runner,
cache and SAE paths, diagnostic scripts, and the three new job logs. The 23
previously local result files matched the remote SHA-256 hashes. The other
11 small files were copied locally. The current E7 runner hash matches the
four main-sweep results. The three new diagnostic script hashes match their
saved results and the remote checkout.

All times below are milliseconds per 512-query batch against 1M rows,
with one search block, unless specified. Scoring excludes selection.

The authors clarified that Table 16 reports ms/batch, similarity only, and
one multiplication against the corpus. Their corpus is deduplicated full
retrieval and reranking corpora sampled proportionally. Our workload uses
the eight cached retrieval tasks and repeated rows. The exact checkpoint,
query sample, arithmetic policy, and native expression behind Table 16
remain unverified.

**The new experiments**

| Diagnostic | Result | Interpretation |
|---|---|---|
| 29398542, reusable SpMM output | Native allocation → reused output gives 4.94 → 3.58 at k=2, 10.21 → 8.88 at 16, and 31.23 → 29.89 at 64 | About 1.3 ms and 1.91 GiB saved. Allocation and extra zero-fill explain a fixed cost. |
| 29400395, SpMM supports | At k=64, real / extended / uniform / hot give 29.98 / 29.92 / 31.81 / 16.95 | Different supports influence locality. The uniform support control reduces matching products about eightfold while SpMM time rises about 6%. |
| 29411275, one-block SpGEMM orientation | On nine paired successes, query/document-major medians are 171.47 / 166.21 | Small improvement from reversal. Query-major passes 9/15 batches and document-major 12/15 with both corpus orientations resident. |

The input-control script uses sparse documents times dense query columns.
It evaluates SpMM. SpMM traverses the document nonzeros for the dense query
columns, including zero query values. Matching products count useful nonzero
matches, and need not predict its executed arithmetic.

The earlier overlap experiment uses sparse operands on both sides and
evaluates SpGEMM. With k=16, query-feature permutations reduce median products
from 90.9M to 12.8–13.4M and scoring from 18.94 to 2.71–2.86. At k=64,
permutations reduce scoring from 175.07 on six successful real batches to
39.96–40.43 on eight successes. The changed query features change the scores.
The SpMM control leaves the effect of uniformly distributed supports on
both sides of SpGEMM unmeasured.

**What the earlier experiments establish**

| Experiment | Finding relevant to the gap |
|---|---|
| Encoding smoke, 29104915 | Encoded 8 queries and 24 documents per model from raw text. This checks the encoding and head path on a small workload. |
| Early blocked dense-query search | Full-search timing includes top-10. Its nearly flat MRL curve is dominated by selection. |
| Dense selection layout, 29233435 | At k=64, selecting document-major/query-major scores takes 165.87/12.46 ms. This affects full search. |
| Sparse selector, 29214566 | One-block k=2 padded selection takes about 0.55 ms versus 14.29 for dense materialization and top-10. |
| Full-corpus verification, 29218618 | Three 512-query batches at k=2 match reference top-10 scores within 5.96e-8. Tied document IDs can differ. |
| Main sweep, 29254916/20/21/23 | 51/52 cases completed across 62, 16, 4 and 1 blocks. One-block native sparse-query k=64 failed during preflight. |
| Native index types, 29274288 | Preconverted int32 indices save modest time at low k. High-k sparse scoring remains expensive. |
| Direct default/ALG2, 29274289 | ALG2 passed three memory probes but was slower. Requested compute workspace was almost unchanged on these inputs. |
| Blocked CSR orientation, 29276086 | Reversal gave no general end-to-end improvement. |
| Posting lists, 29298878 | FP32 dense accumulation fits at k=64, but scoring remains much slower than MRL. |
| COO/overlap, 29306008 | Native COO sparse-output scoring is slower than CSR. Overlap affects SpGEMM speed and memory. |
| Split postings and dense head, 29358412 | At k=64, 73.06 → 70.44 with split lists → 52.79 with a 64-feature dense head. |
| Matched duplication, 29386110 | At 200k rows and k=64, averaged repeated-corpus timings differ from distinct-corpus timings by at most 0.6% per paired batch. Product and output counts match exactly in aggregate. |
| Native operands, 29394323 | Contiguous query columns reduce SpMM k=64 from 325.67 to 31.29. COO-dense and dense-CSC are slower on the tested stack. |

The 200k duplication control is direct evidence against a large duplication
penalty at fixed row count and matched work. Corpus composition and checkpoint
can still change the sparse supports. Extra query-feature matches explain our
SpGEMM workspace requirement. They do not directly predict SpMM runtime.

**Code and reporting checks**

- The cache reader checks task/role IDs and text against the manifest and
  reconstructs the MTEB query/corpus order. Model revision, prompt and precision
  participate in the cache key.
- The SAE receives the adapted backbone cache. Inference passes k explicitly,
  applies the head and normalizes the resulting vectors before timing. A fresh
  CPU check on four real SciFact cache rows matched the shared transform at
  k=2,16,64, with exactly those positive nonzero counts and unit norms.
- The main search timer includes scoring, selection and merging. Separate
  20-batch CUDA intervals measure scoring. Direct diagnostics synchronize
  around the multiplication and include native output allocation. The reuse
  diagnostic intentionally allocates its output before timing and uses beta=0.
- Diagnostic medians over 15 batches and main-sweep CUDA means over 20 batches
  are different estimators. Success-only SpGEMM medians are conditional on
  resource success. They need the batch success count alongside them.
- The original default/ALG2 memory probe records total device free memory
  with allocator reservations present. Its compute-buffer requests are a
  stronger indication of algorithm workspace than that free-memory snapshot.
- Paired format/orientation diagnostics retain multiple input layouts.
  Their total peaks describe those resident inputs. The buffer diagnostic
  measures isolated native/reused peaks separately. At k=64 these are about
  4.74/2.83 GiB of PyTorch allocation.
- Both notebooks' paper-comparison cells were stale. They compared our
  full-search ms/query against the paper's raw scoring ms/batch. Corrected
  the comparisons to scoring ms/batch. The report notebook now uses the
  one-block result for Table 16. Both notebooks executed locally.
- Existing comparisons elsewhere in docs/e7.md retain historical
  interpretations of the original ms/query caption. Use this audit and the
  corrected notebook comparison for current unit interpretation.

**An independent arithmetic constraint**

The low-width MRL timings agree fairly closely with Table 16. The full-width
dense control reveals another mismatch. Our width-2560 scoring mean is
136.871 ms, implying about 19.15 TFLOP/s. A full FP32 multiplication of
[512,4096] by [4096,1M] entails 4.194304e12 floating-point operations.
The paper's 68.522 ms implies about 61.21 TFLOP/s. NVIDIA rates conventional
FP32 on A100 at 19.5 TFLOP/s, corresponding to about 215.1 ms for that work.

Under the stated shapes, Table 16 therefore needs arithmetic faster than
conventional FP32, a different effective workload, or a timing difference.
TF32 Tensor Core computation with FP32 storage is one plausible explanation.
The saved E7 runs force highest FP32 precision. The earlier E1p checks concern
encoder BF16 versus FP32 and retrieval quality.

This constraint provides evidence of a benchmark-setting mismatch. It
does not establish which setting the authors used. Enabling TF32 for dense
GEMM does not establish an equivalent acceleration for generic CSR SpGEMM.

**Hypotheses after the audit**

| Hypothesis | Evidence and limits | Discriminating check |
|---|---|---|
| Different arithmetic policy or effective benchmark workload | The full-width dense arithmetic constraint demands an additional explanation. Low-k MRL agreement leaves this open. | Pair strict FP32 and TF32-enabled dense products at width 64 and a synthetic width 4096, recording wall time, CUDA time, shape, dtype and flags. |
| Different SpGEMM support distribution from a different checkpoint/corpus/query mix | Directly supported as a cause of our SpGEMM cost. Author supports remain unknown. SpMM's uniform control addresses a different operation. | Keep native CSR times CSR fixed and compare real supports with uniform supports on both sides at widths 2,16,64. |
| Different timing scope inside sparse multiplication | Symbolic work, numeric computation, output construction, host coordination and allocation all enter our native-call timer. The authors supplied no timed expression. | Trace one successful real k=64 product and the uniform control outside timing. Compare kernel durations, CUDA intervals and synchronized wall time. |
| Remaining SpMM kernel inefficiency | Layout and output allocation improvements are confirmed, and reused-output scoring remains about 29.9 ms. | Use a trace to identify computation versus output initialization before changing kernels again. |
| Different sparse library version | Actual packages match upstream's requirements, including torch 2.7.0 and nvidia-cusparse-cu12 12.5.4.2. The authors' timing environment is unconfirmed. | Obtain or compare exact benchmark environment metadata before a version sweep. |

A bounded next diagnostic can combine the first three checks in one A100
allocation using cached vectors and synthetic supports. It requires no new
backbone encoding. The support control can test whether the native operation
can approach the paper on a different sparsity pattern, while checkpoint
identification remains necessary for a faithful reproduction.

[Main sweep](../../results/E7/retrieval8_1m_main_b1000000/retrieval_cache_repeated.json),
[buffer diagnostic](../../results/E7/retrieval8_1m_spmm_buffer/diagnostic.json),
[input diagnostic](../../results/E7/retrieval8_1m_spmm_inputs/diagnostic.json),
[orientation diagnostic](../../results/E7/retrieval8_1m_spgemm_orientation/diagnostic.json).

Sources for arithmetic and dispatch are the
[paper's Appendix G.1](https://arxiv.org/html/2602.05735v4#A7.SS1),
[A100 specifications](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf),
[PyTorch 2.7 CUDA semantics](https://github.com/pytorch/pytorch/blob/v2.7.0/docs/source/notes/cuda.rst),
and [PyTorch's sparse CUDA implementation](https://github.com/pytorch/pytorch/blob/v2.7.0/aten/src/ATen/native/sparse/cuda/SparseBlasImpl.cpp).
