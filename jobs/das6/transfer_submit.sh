#!/bin/bash
# Run in rq2_transfer18 after uploading the staged directory.
set -euo pipefail
test "$PWD" = "${DAS6_ROOT:-/var/scratch/$USER}/rq2_transfer18"
mkdir -p logs indexes cache codes results receipts
exec 9>receipts/submit.lock
flock -n 9
for item in third_party flash; do
    test -d "$item" || ln -s "../rq2_id18/$item" "$item"
    test -d "$item"
done
sha256sum --quiet -c receipts/heads.sha256
if [[ ! -s receipts/runtime.sha256 ]]; then
    find configs src tools/env.sh tools/gpu.job uv.lock pyproject.toml -type f -print0 |
        sort -z | xargs -0 sha256sum > receipts/runtime.sha256
fi
sha256sum --quiet -c receipts/runtime.sha256
touch receipts/jobs.tsv
declare -A quality
tasks=(configs/*_quality.toml configs/*_b512.toml)
test "${#tasks[@]}" -eq 14
for file in "${tasks[@]}"; do
    task=$(basename "$file" .toml)
    id=$(awk -v task="$task" '$1==task {print $2}' receipts/jobs.tsv)
    if [[ -z "$id" ]]; then
        test ! -e "results/E7/transfer18_$task"
        test ! -e "results/E10/transfer18_$task"
        opts=()
        if [[ $task != *_quality ]]; then
            variant=${task%_*_b512}
            opts+=(--dependency="afterok:${quality[$variant]}" --kill-on-invalid-dep=yes)
        fi
        id=$(sbatch --parsable -J "tx_$task" "${opts[@]}" tools/gpu.job "$task")
        [[ $id =~ ^[0-9]+$ ]]
        printf '%s\t%s\n' "$task" "$id" | tee -a receipts/jobs.tsv
    fi
    if [[ $task == *_quality ]]; then quality[${task%_quality}]=$id; fi
done
# This job only reads saved representations. It does not time the CPU.
if [[ ! -s receipts/features.tsv ]]; then
    deps="${quality[csrv2_linear]}:${quality[linear_splade]}:${quality[linear_splade_matched]}"
    sha256sum tools/transfer_features.{job,py} > receipts/features.sha256
    id=$(sbatch --parsable -J tx_features --dependency="afterok:$deps" --kill-on-invalid-dep=yes tools/transfer_features.job)
    printf 'features\t%s\n' "$id" | tee receipts/features.tsv
fi
