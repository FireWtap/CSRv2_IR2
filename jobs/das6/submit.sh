#!/bin/bash
# Run from the isolated scratch workspace. Receipts make retries safe.
set -euo pipefail
mode=$1
case $mode in
  flash) tasks=(configs/*_flash_b*.toml);;
  native) tasks=(configs/*_{gemm,spgemm,gpusparse,spmm}_b*.toml);;
  *) exit 2;;
esac
for config in "${tasks[@]}"; do
  test -f "$config"
  task=$(basename "$config" .toml)
  if [[ -f receipts/timing.tsv ]] && grep -q "^$task[[:space:]]" receipts/timing.tsv; then continue; fi
  test ! -e results/E7/rq2_das6_"$task"
  test ! -e results/E10/rq2_das6_"$task"
  id=$(sbatch --parsable -J rq2_"$task" tools/gpu.job "$task")
  printf '%s\t%s\n' "$task" "$id" |tee -a receipts/timing.tsv
done
