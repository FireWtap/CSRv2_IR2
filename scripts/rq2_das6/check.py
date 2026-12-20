"""Publish only the finished, validated DAS-6 runs in this invocation."""

import hashlib
import json
from pathlib import Path
from csrv2_repro.paths import scratch_root
import subprocess
import sys

shared = scratch_root() / "predictions"
for item in sys.argv[1:]:
    path = Path("results") / item
    assert path.parent.name in ("E7", "E10", "E11") and path.name.startswith("rq2_das6_")
    state = json.loads((path / "summary.json").read_text())
    assert state["status"] == "complete"
    if path.name.endswith("_quality"):
        expected = 7 if "linear_mrl" in path.name else 6
        assert len(state["quality"]) == expected
        for row in state["quality"].values():
            p = path / "rankings" / Path(row["rankings"]).name
            assert hashlib.sha256(p.read_bytes()).hexdigest() == row["rankings_sha256"]
            assert row["queries"] == 6980 and row["documents"] == 1000000
    elif path.parent.name == "E11":
        assert len(state["points"]) == (112 if "linear_mrl" in path.name else 132)
        assert all(len(r["qps_repeats"]) == 3 for r in state["points"])
    else:
        cases = sorted(path.glob("case_*.json"))
        assert len(cases) == (1 if "spladev3" in path.name else 6)
        for f in cases:
            row = json.loads(f.read_text())
            assert row["status"] == "complete" and len(row["samples"]) == 2000
            assert row["query_batch_size"] == int(path.name.split("_b")[-1])
        if path.parent.name == "E10":
            assert json.loads((path / "quality.json").read_text())["status"] == "complete"
    dest = shared / path.parent.name / path.name
    if not dest.exists():
        subprocess.run(["cp", "-R", str(path), str(dest.parent)], check=True)
    subprocess.run(["diff", "-qr", str(path), str(dest)], check=True)
    print("Verified", dest)
