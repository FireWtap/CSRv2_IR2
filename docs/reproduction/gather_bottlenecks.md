# Exact CSRv2 scorer: static audit, 1 December 2026

Scope: investigate the MRL gap. No GPU job submitted, production scorer or
notebook changed. A CUDA prototype was compiled for sm80 on a login node;
its speed and GPU numerical correctness remain unmeasured.

## Confirmed findings

Current 1M scoring is 1.783 ms/batch at k2 and 22.823 at k64. Saved MRL:
1.466 and 3.761 ms/batch. Both use FP32, 512 queries, exhaustive scores and
no timed top-10. Baselines come from different allocations.

The compiled Triton layout is:

```text
sizePerThread=[1,1], threadsPerWarp=[1,32], warpsPerCTA=[1,4]
```

For a 4x128 tile, the 128 threads span query columns and each thread handles
four document rows. SASS confirms scalar `LDG.E`/`STG.E` instructions. The
Original CSRv2 `highk.cuh` fallback instead assigns a warp to one document;
each lane reads four adjacent query coefficients and holds four accumulators.
Equal logical tile shapes therefore do not imply equal execution layouts.

The isolated padded-document CUDA prototype emits `LDG.E.128` and `STG.E.128`.
Current and prototype kernels both use 32 registers/thread, with zero
stack/shared/local memory. Register spilling is absent in the audited current
kernel and is not introduced by the prototype. The 128-bit access preserves
four FP32 values; it is not reduced precision or quantization.

Vectorization is a candidate improvement, not a measured explanation for
the entire gap. Warp mapping, compiler instruction scheduling, read-only cache
loads and loop unrolling also differ. Scalar warp accesses can already coalesce:
128-bit instructions do not imply four times the effective memory bandwidth.

## Other candidates

- The launch contains `(1M/4)*(512/128) = 1M` GPU work groups. These belong
  to one kernel launch, not one million Python/CUDA launches. Coarser document
  tiles can reduce scheduling overhead, with occupancy/resource tradeoffs.
- The feature loop performs dependent indexed reads. Explicit loop pipelining
  and independent accumulators may hide latency; their benefit is unmeasured.
- Dense output streaming can compete with query reuse in caches. Query-load
  caching, streaming output stores, and work-group ordering deserve separate
  controlled comparisons rather than being combined into an unexplained fix.
- Document-only ordering or a blocked inverted index could share query values
  or skip zero products exactly. Original document IDs must be restored online;
  every new query-dependent matching/preparation step must remain timed.

## Limits and target

- The dense FP32 output is 2.048 GB. At A100 40GB's rated 1555 GB/s,
  writing it alone has an optimistic 1.317 ms bandwidth floor. Actual attainable
  bandwidth is lower. MRL k2 at 1.466 ms leaves little room for a large low-k win.
- At k64, `2*N*B*k / 3.761 ms` is about 17.4 TFLOP/s for MRL against the
  nominal 19.5 TFLOP/s FP32 peak. Gather reaches about 2.87 TFLOP/s under
  that arithmetic count, which includes products with zero query coefficients.
- Gather requests `N*B*k*4 = 131.072 GB` of logical query values at k64.
  This is not measured HBM traffic: cache and broadcast reuse reduce physical
  reads. Its query tensor occupies 20 MiB versus 128 KiB for MRL k64.
- To beat an already efficient dense baseline, we likely need materially better
  query reuse or exact zero-product avoidance. Small launch changes alone
  should not be assumed sufficient for the sixfold high-k gap.

## Recommended next diagnostic

Compare current Triton, the warp-per-document CUDA prototype, and MRL on the
same allocation and identical query batches. Start with the original real 1M
corpus, all six k, batch512, five warmups and 20 rotated-order diagnostic
rounds. Validate padded/zero/signed/changed-query fixtures and full-corpus
sampled rankings before timing. Use the same FP32 policy, full output and
allocation scope. The CUDA wrapper must require contiguous FP32 queries with
exactly 512 columns and valid padded document coordinates.

Record one separate k64 Nsight profile if performance-counter access permits;
do not use profiler timings as headline benchmark observations. Inspect cache
traffic, issue stalls and occupancy. Then test larger document blocks or
cache controls only if supported by that evidence. A 15-minute A100 cap is
appropriate for this diagnostic. It has not been submitted, and the prototype
is not registered as a production backend.

## Artifacts and sources

Local static evidence/prototype: `outputs/msmarco_analysis/gather_static_audit/`.
Archive: `results/E10/gather_static_audit_20261201/` and shared
`predictions/E10/gather_static_audit_20261201/`.

- [Triton matmul tutorial, pinned v3.3.0](https://github.com/triton-lang/triton/blob/v3.3.0/python/tutorials/03-matrix-multiplication.py)
- [Triton range: loop pipelining](https://triton-lang.org/main/python-api/generated/triton.language.range.html)
- [Triton load cache controls](https://triton-lang.org/main/python-api/generated/triton.language.load.html)
- [Triton store cache controls](https://triton-lang.org/main/python-api/generated/triton.language.store.html)
- [NVIDIA A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf)

No dot/Tensor Core instructions appear in the current kernel. Generic compiler
default-dot precision metadata does not imply TF32 is used here.

## Authorized full sweep (D-049, reduced by D-050)

`gpu_inverted/gather_vector.py` lazily builds the isolated `gather_vector.cu`.
The host wrapper validates shapes/dtypes/device/contiguity/alignment and launches
on the current PyTorch stream. It does not import the Original CSRv2 operator.
The old Triton kernel remains unchanged. This candidate uses one warp per
document and four adjacent queries per lane at every width, with FP32 `fmaf`.

```bash
mkdir -p outputs/slurm
sbatch --job-name=E7_vector_only_sweep --time=00:30:00 \
  jobs/snellius/E7_performance.job benchmark configs/E7_msmarco_1m_vector_scoring.toml
```

Six cases: new CUDA candidate only, k=2,4,8,16,32,64. Reuse saved MRL and
current Triton results; do not rerun baselines. Comparisons therefore span
different allocations. Job 29974247 was cancelled during preflight at the
user's request to remove baseline reruns; retain its partial checks. Frozen
real MS MARCO1M, one document block, FP32/highest, 512 queries, 100 warmups,
2000 measurements and all-round scoring markers/calibration. Query formatting
and correctness top-10 are untimed, output allocation and computation are timed.
All full-size preflights must pass before any long timing loop. Candidate GPU
fixtures also exercise a non-default stream. Results and partial failures stay
in `results/E7/msmarco_1m_vector_only_scoring/` and shared `predictions/E7/`.
Compilation and local tests alone establish no GPU speedup; inspect saved
GPU correctness gates, marker overhead and raw samples before drawing conclusions.
