#!/bin/bash
# Single allocation per model, including its refinement and confirmation runs.
set -euo pipefail
commit=${1:?missing runner commit}
upstream=${2:?missing upstream commit}
sha256sum -c receipts/runtime.sha256
receipt=receipts/seismic19c.tsv
set -C
printf 'model\tphase\tjob\n' > "$receipt"
for rep in csrv2_linear linear_splade; do
    id=$(sbatch --parsable --time=01:00:00 --no-requeue --nodes=1 --job-name="s19c_${rep}" tools/seismic19.job "$rep" "$commit" "$upstream")
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]]
    for stage in initial refine confirm; do
        printf '%s\t%s\t%s\n' "$rep" "$stage" "$id" >> "$receipt"
    done
done
cat "$receipt"
