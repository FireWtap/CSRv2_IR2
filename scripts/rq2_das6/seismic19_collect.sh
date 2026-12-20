#!/bin/bash
# From the Snellius checkout. Only collect complete stages listed on the receipt.
set -euo pipefail
remote="${DAS6_REMOTE:?Set DAS6_REMOTE to your SSH destination}"
: "${DAS6_ROOT:?Set DAS6_ROOT to the remote scratch directory}"
: "${SCRATCH_ROOT:?Set SCRATCH_ROOT to local scratch}"
export SCRATCH_ROOT
root=${DAS6_ROOT}/rq2_id18
opts=(-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes)
localdir=outputs/seismic19c
mkdir -p "$localdir" results/E11
exec 8>"$localdir/collect.lock"
flock -n 8
ssh "${opts[@]}" "$remote" "cat $root/receipts/seismic19c.tsv" > "$localdir/current.tsv"
if [[ -f $localdir/jobs.tsv ]]; then
    cmp "$localdir/current.tsv" "$localdir/jobs.tsv"
else
    cp "$localdir/current.tsv" "$localdir/jobs.tsv"
fi

for iteration in {1..720}; do
    if ! report=$(ssh "${opts[@]}" "$remote" "cd $root && bash -se" <<'REMOTE'
squeue -h -u "$USER" -o "%i %j %T %R" | awk '$2 ~ /^s19c_/ {print "active", $0}'
for path in results/E11/rq2_seismic19c_*/summary.json; do
    if [[ -f $path ]] && grep -q '^{"status": "complete"' "$path"; then
        basename "${path%/*}"
    fi
done
REMOTE
    ); then
        [[ ${1:-} == --follow ]] || exit 1
        sleep 120
        continue
    fi
    count=0
    while read -r rep stage id dep; do
        [[ $rep != model ]] || continue
        [[ $rep =~ ^(csrv2_linear|linear_splade)$ && $stage =~ ^(initial|refine|confirm)$ && $id =~ ^[0-9]+$ ]]
        run=rq2_seismic19c_${rep}_${stage}
        grep -Fxq "$run" <<< "$report" || continue
        if [[ ! -f $localdir/${id}_$stage.collected ]]; then
            rsync -a -e "ssh ${opts[*]}" "$remote:$root/results/E11/$run/" "results/E11/$run/"
            env -u VIRTUAL_ENV uv run --frozen --no-sync python - "$run" "$id" <<'PY'
import hashlib, json, sys
from pathlib import Path
path = Path("results/E11") / sys.argv[1]
state = json.loads((path / "summary.json").read_text())
assert state["status"] == "complete" and str(state["provenance"]["slurm_job_id"]) == sys.argv[2]
assert state["script_sha256"] == hashlib.sha256(Path("scripts/rq2_das6/seismic19.py").read_bytes()).hexdigest()
cfg = state["provenance"]["config"]
grid = cfg["seismic"]["grid"]
assert sorted([[r[f] for f in cfg["seismic"]["fields"]] for r in state["points"]]) == sorted(grid)
assert len(grid) == len({r["name"] for r in state["points"]})
for r in state["points"]:
    name = r["name"]
    assert (path / "rankings" / (name + ".npy")).stat().st_size >= 6980 * 10 * 4
    assert (path / (name + "_ms.npy")).stat().st_size >= 1000 * 8
print(path, len(grid), "settings verified")
PY
            dest=${SCRATCH_ROOT}/predictions/E11/$run
            mkdir -p "$dest"
            cp -r "results/E11/$run/." "$dest/"
            touch "$localdir/${id}_$stage.collected"
        fi
        ((count+=1))
    done < "$localdir/jobs.tsv"
    echo "$(date -Is) $count/6 collected"
    echo "$report"
    if [[ ${1:-} != --follow || $count == 6 ]]; then exit 0; fi
    grep -q '^active' <<< "$report" || exit 1
    if grep -q 'DependencyNeverSatisfied' <<< "$report"; then exit 1; fi
    sleep 120
done
exit 1
