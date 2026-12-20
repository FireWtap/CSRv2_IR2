#!/bin/bash
# Sync only finished DAS-6 runs. Verify local contents before copying to shared scratch.
set -euo pipefail
remote="${DAS6_REMOTE:?Set DAS6_REMOTE to your SSH destination}"
: "${DAS6_ROOT:?Set DAS6_ROOT to the remote scratch directory}"
: "${SCRATCH_ROOT:?Set SCRATCH_ROOT to local scratch}"
export SCRATCH_ROOT
root=${DAS6_ROOT}/rq2_id18
opts=(-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes)
list=$(ssh "${opts[@]}" "$remote" "cd $root/results && "'for f in E{7,10,11}/rq2_das6_*/summary.json; do
  test -f "$f" && grep -q "^  \"status\": \"complete\"" "$f" || continue
  if [[ $f == E10/* ]]; then test -s "${f%/*}/quality.json" || continue; fi
  echo "${f%/*}/"
done')
[[ -n $list ]] || exit 0
printf '%s\n' "$list" |rsync -ar --files-from=- -e "ssh ${opts[*]}" "$remote:$root/results/" results/
env -u VIRTUAL_ENV uv run --frozen --no-sync python scripts/rq2_das6/check.py $list
