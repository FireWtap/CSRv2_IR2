#!/bin/bash
# Run from the Snellius checkout. Optional --follow stops when all jobs leave Slurm.
set -euo pipefail
remote="${DAS6_REMOTE:?Set DAS6_REMOTE to your SSH destination}"
: "${DAS6_ROOT:?Set DAS6_ROOT to the remote scratch directory}"
: "${SCRATCH_ROOT:?Set SCRATCH_ROOT to local scratch}"
export SCRATCH_ROOT
root=${DAS6_ROOT}/rq2_transfer18
opts=(-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes)
localdir=outputs/rq2_transfer
exec 8>"$localdir/collect.lock"
flock -n 8
rsync -a -e "ssh ${opts[*]}" "$remote:$root/receipts/" "$localdir/receipts/"
(cd "$localdir" && sha256sum --quiet -c receipts/{runtime,features}.sha256)
previous=-1
for iteration in {1..360}; do
    if ! report=$(ssh "${opts[@]}" "$remote" "cd $root && "'set -e
      squeue -h -u "$USER" -o "%i %j" | awk '\''$2 ~ /^tx_/ {print "active", $1}'\''
      cd results
      for f in E{7,10,11}/transfer18_*/summary.json; do
        test -f "$f" && grep -q "^  \"status\": \"complete\"" "$f" || continue
        if [[ $f == E10/* ]]; then grep -q "^  \"status\": \"complete\"" "${f%/*}/quality.json" || continue; fi
        echo "${f%/*}/"
      done'); then
        [[ ${1:-} == --follow ]] || exit 1
        sleep 120
        continue
    fi
    mapfile -t list < <(grep '^E' <<< "$report" | sort)
    if (( ${#list[@]} > previous && ${#list[@]} > 0 )); then
        if ! printf '%s\n' "${list[@]}" | rsync -ar --files-from=- -e "ssh ${opts[*]}" "$remote:$root/results/" results/; then
            [[ ${1:-} == --follow ]] || exit 1
            sleep 120
            continue
        fi
        env -u VIRTUAL_ENV uv run --frozen --no-sync python scripts/rq2_das6/transfer_check.py "${list[@]}"
        previous=${#list[@]}
    fi
    echo "$(date -Is)  ${#list[@]}/15 complete"
    [[ ${1:-} == --follow ]] || exit 0
    (( previous < 15 )) || exit 0
    if ! grep -q '^active' <<< "$report"; then
        test "${#list[@]}" -eq 15
        exit
    fi
    sleep 120
done
exit 1
