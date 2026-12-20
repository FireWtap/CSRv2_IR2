#!/bin/bash
# Submit the ten MS MARCO adapter evaluations independently of the native MRL diagnostic.
# Head directories live under $SCRATCH_ROOT/rq2/heads/<run>/head.safetensors.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
tag=${1:?pass the tag used by scripts/rq2_prepare.py}
[[ "$tag" =~ ^[a-z0-9_]+$ ]]
runtime=$(realpath "outputs/rq2_$tag")
source jobs/snellius/env.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
export PYTHONPATH="$runtime/src"
unset VIRTUAL_ENV
heads="$SCRATCH_ROOT/rq2/heads"
job="$runtime/jobs/snellius/RQ2_a100.job"
(cd "$runtime" && sha256sum --quiet -c SHA256SUMS)
bash -n "$job"
test -x outputs/experiments/flashretrieve/.venv/bin/python
# Independent byte check against the DAS-6 receipt, excluding cancelled job 78770.
receipt="$SCRATCH_ROOT/predictions/E11/msmarco_in_domain_das6_20261217/sha256.txt"
for run in linear_mrl_bs128_pat50 linear_splade_bs128_pat50 csrv2_linear_rowshuffle_bs256_pat50; do
    path="$heads/$run/head.safetensors"
    expected=$(awk -v path="runs/$run/head.safetensors" '$2==path {print $1}' "$receipt")
    [[ "$expected" =~ ^[0-9a-f]{64}$ ]]
    printf '%s  %s\n' "$expected" "$path" | sha256sum --check
done
# Check epochs, dimensions, parameter names, metadata and every prior benchmark parameter.
uv run --project "$runtime" --frozen --no-sync python scripts/rq2_prepare.py \
    --tag "$tag" --heads "$heads" --check-heads --check-inputs
(cd "$runtime" && sha256sum --quiet -c SHA256SUMS)
tasks=(linear_mrl_quality linear_splade_quality csrv2_linear_quality linear_mrl_gemm
       {csrv2_linear,linear_splade}_{spgemm,gpusparse,flash})
for task in "${tasks[@]}"; do
    test -f "$runtime/configs/$task.toml"
    exp=E7
    if [[ "$task" == *_flash ]]; then exp=E10; fi
    run="rq2_${tag}_$task"
    test ! -e "results/$exp/$run"
    test ! -e "$SCRATCH_ROOT/predictions/$exp/$run"
done
jobs="$runtime/adapter_jobs.tsv"
# Refuse to re-submit even after partial success. An operator can inspect the receipt.
(set -o noclobber; printf 'task\tjob_id\n' > "$jobs")
for task in "${tasks[@]}"; do
    limit=01:30:00
    case "$task" in
        *_quality) limit=00:40:00 ;;
        *_flash) limit=01:00:00 ;;
    esac
    id=$(sbatch --parsable --job-name="rq2_$task" --time="$limit" "$job" "$runtime" "$task")
    printf '%s\t%s\n' "$task" "${id%%;*}" | tee -a "$jobs"
done
squeue --jobs="$(tail -n +2 "$jobs" | cut -f2 | paste -sd, -)" --format='%.18i %.15P %.40j %.8T %R'
