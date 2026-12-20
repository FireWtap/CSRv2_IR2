"""Verify completed appendix runs and copy only checked data to shared scratch."""

import csv
import hashlib
import json
from pathlib import Path
from csrv2_repro.paths import scratch_root
import subprocess
import sys
import tomllib

SHARED = scratch_root() / "predictions"
STAGE = Path("outputs/rq2_transfer")
KS = [2, 4, 8, 16, 32, 64]


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate(path, jobs):
    state = read(path / "summary.json")
    assert state["status"] == "complete" and path.name.startswith("transfer18_")
    task = path.name.removeprefix("transfer18_")
    if task == "features":
        assert str(state["slurm_job_id"]) == jobs[task] and path.parent.name == "E11"
        assert state["script_sha256"] == sha(STAGE / "tools/transfer_features.py")
        assert len(state["runs"]) == 5
        for run in state["runs"].values():
            assert [r["k"] for r in run["points"]] == KS
            assert sha(path / run["frequencies"]) == run["frequencies_sha256"]
            for row in run["points"]:
                assert 0 <= row["fraction_sharing_feature"] <= 1
                assert all(0 <= row[r]["mean_active"] <= row["k"] for r in ["query", "document"])
        return
    cfg = tomllib.loads((STAGE / f"configs/{task}.toml").read_text())
    assert cfg == state["provenance"]["config"] and cfg["ks"] == KS
    assert str(state["provenance"]["slurm_job_id"]) == jobs[task]
    assert "RTX A6000" in state["provenance"]["gpu"]
    assert cfg["training_domain"] == "MTEB" and cfg["rq2_transfer"]
    head = cfg["linear"]["sha256"]
    if task.endswith("_quality"):
        assert path.parent.name == "E7" and len(state["quality"]) == 6
        for k in KS:
            r = state["quality"][f"{cfg['representation']}_k{k}"]
            assert r["head"]["inference_sha256"] == head
            assert (r["queries"], r["documents"], r["top_n"]) == (6980, 1000000, 10)
            assert sha(path / "rankings" / Path(r["rankings"]).name) == r["rankings_sha256"]
            assert r["qrels_sha256"] == cfg["qrels_sha256"]
        return
    flash = "_flash_" in task
    assert path.parent.name == ("E10" if flash else "E7")
    if flash:
        quality = read(path / "quality.json")
        assert quality["status"] == "complete" and quality["document_dtype"] == "float16"
    keys = []
    for f in path.glob("case_*.json"):
        r = read(f)
        assert r["status"] == "complete" and len(r["samples"]) == 2000
        assert (r["queries"], r["documents"], r["query_batch_size"]) == (6980, 1000000, 512)
        assert r["provenance"]["config"]["linear"]["sha256"] == head
        assert r["queries_per_second"] > 0
        if flash:
            k = r["k"]
            assert (
                sha(path / r["rankings"]["file"]) == quality["quality"][str(k)]["rankings_sha256"]
            )
        else:
            k = r["case"]["k"]
            assert r["linear_head"]["inference_sha256"] == head
        keys.append(k)
    assert sorted(keys) == KS


def comparisons():
    """Only join complete sweeps. Retain the distinct precision of FlashRetrieve."""
    rows = []
    features = read(SHARED / "E11/transfer18_features/summary.json")["runs"]
    for domain, prefix, names in [
        ("MS_MARCO", "rq2_das6_", ["csrv2_linear", "linear_splade", "linear_mrl"]),
        (
            "MTEB",
            "transfer18_",
            ["csrv2_linear", "linear_splade", "linear_mrl", "linear_splade_matched"],
        ),
    ]:
        for name in names:
            run = prefix + name
            quality = read(SHARED / f"E7/{run}_quality/summary.json")
            cfg = quality["protocol"]
            for method in ["gemm"] if name == "linear_mrl" else ["spgemm", "gpusparse", "flash"]:
                flash = method == "flash"
                folder = SHARED / ("E10" if flash else "E7") / f"{run}_{method}_b512"
                for f in sorted(folder.glob("case_*.json")):
                    r = read(f)
                    k = r["k"] if flash else r["case"]["k"]
                    if k not in KS:
                        continue
                    q = quality["quality"][f"{cfg['representation']}_k{k}"]
                    assert (
                        r["provenance"]["config"]["linear"]["sha256"]
                        == q["head"]["inference_sha256"]
                    )
                    row = dict(
                        domain=domain,
                        variant=name,
                        epoch=cfg["linear"]["epoch"],
                        method=method,
                        k=k,
                        fp32_mrr10=q["metrics"]["mrr_at_10"],
                        flash_mrr10=read(folder / "quality.json")["quality"][str(k)]["metrics"][
                            "mrr_at_10"
                        ]
                        if flash
                        else "",
                        qps=r["queries_per_second"],
                        backend_document_bytes=r["index_bytes" if flash else "corpus_bytes"],
                    )
                    if name != "linear_mrl":
                        point = features[domain + "_" + name]["points"][KS.index(k)]
                        assert point["code_sha256"] == r["source_paths" if flash else "input_files"]
                        row.update(
                            query_active=point["query"]["mean_active"],
                            document_active=point["document"]["mean_active"],
                            csr_document_bytes=point["document"]["csr_bytes"],
                            mean_visits=point["mean_posting_visits"],
                            shared_fraction=point["fraction_sharing_feature"],
                        )
                    rows.append(row)
    assert len(rows) == 102
    target = STAGE / "comparison.csv"
    with target.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Verified", target)


if __name__ == "__main__":
    jobs = dict(
        line.split()
        for name in ("jobs", "features")
        for line in (STAGE / f"receipts/{name}.tsv").read_text().splitlines()
    )
    for item in sys.argv[1:]:
        path = Path("results") / item
        validate(path, jobs)
        dest = SHARED / path.parent.name / path.name
        if not dest.exists():
            subprocess.run(["cp", "-R", str(path), str(dest.parent)], check=True)
            print("Verified", dest)
        subprocess.run(["diff", "-qr", str(path), str(dest)], check=True)
    if len(sys.argv) == 16:
        comparisons()
