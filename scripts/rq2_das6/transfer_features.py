"""Measure support and exact query-document overlap in frozen FP32 codes."""

import csv
import hashlib
import json
import os
import tomllib
from pathlib import Path

import numpy as np
from csrv2_repro.performance.codes import load_codes


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlaps(q, d):
    """Count each document once per query even when several features match."""
    csc = d.tocsc()
    # One bit per passage. Keep only features in use by the query set.
    masks = {}
    for f in np.unique(q.indices):
        ids = csc.indices[csc.indptr[f] : csc.indptr[f + 1]]
        packed = np.zeros((d.shape[0] + 7) // 8, dtype=np.uint8)
        np.bitwise_or.at(packed, ids >> 3, np.left_shift(1, ids & 7).astype(np.uint8))
        masks[f] = int.from_bytes(packed, "little")
    counts = []
    for a, b in zip(q.indptr[:-1], q.indptr[1:]):
        mask = 0
        for f in q.indices[a:b]:
            mask |= masks[f]
        counts.append(mask.bit_count())
    return np.array(counts, dtype=np.int64)


def describe(matrix):
    nnz = np.diff(matrix.indptr)
    return dict(
        mean_active=float(nnz.mean()),
        empty=int((nnz == 0).sum()),
        csr_bytes=matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
        value_bytes=matrix.data.itemsize,
        id_bytes=matrix.indices.itemsize,
        offset_bytes=matrix.indptr.itemsize,
    )


def measure(q, d, k, writer):
    for a in (q, d):
        assert np.isfinite(a.data).all() and (a.data > 0).all()
        assert a.has_canonical_format and np.diff(a.indptr).max() <= k
    qf, df = (np.bincount(a.indices, minlength=a.shape[1]) for a in (q, d))
    support = q.astype(np.int64)
    support.data.fill(1)
    visits = support @ df
    assert visits.sum() == qf @ df
    hits = overlaps(q, d)
    assert (hits <= visits).all() and (hits <= d.shape[0]).all()
    # Independently compute the union for a small slice with sparse multiplication.
    ref = (support[:4] @ d.T).getnnz(axis=1)
    assert np.array_equal(hits[:4], ref)
    writer.writerows((k, i, nq, nd) for i, (nq, nd) in enumerate(zip(qf, df)))
    return dict(
        k=k,
        query=describe(q),
        document=describe(d),
        query_features_used=int((qf > 0).sum()),
        document_features_used=int((df > 0).sum()),
        document_frequency_percentiles=dict(
            zip(["p50", "p90", "p99", "max"], np.percentile(df, [50, 90, 99, 100]).tolist())
        ),
        mean_posting_visits=float(visits.mean()),
        matched_pairs=int(hits.sum()),
        fraction_sharing_feature=float(hits.mean() / d.shape[0]),
    )


def main():
    root = Path.cwd()
    dest = root / "results/E11/transfer18_features"
    dest.mkdir(parents=True, exist_ok=True)
    state = dict(
        status="running",
        slurm_job_id=os.environ["SLURM_JOB_ID"],
        script_sha256=digest(Path(__file__)),
        runs={},
    )
    summary = dest / "summary.json"
    reference = None
    for domain, folder, variants in [
        ("MS MARCO", root.parent / "rq2_id18", ["linear_splade", "csrv2_linear"]),
        ("MTEB", root, ["linear_splade", "csrv2_linear", "linear_splade_matched"]),
    ]:
        for name in variants:
            cfgpath = folder / f"configs/{name}_quality.toml"
            cfg = tomllib.loads(cfgpath.read_text())
            assert cfg["ks"] == [2, 4, 8, 16, 32, 64] and cfg["dtype"] == "float32"
            assert (cfg.get("rq2_in_domain") is True) == (domain == "MS MARCO")
            key = domain.replace(" ", "_") + "_" + name
            identity = [cfg[x] for x in ("manifest_sha256", "qrels_sha256", "artifact_dir")]
            if reference is None:
                reference = identity
            assert reference == identity
            table = dest / f"{key}.csv"
            run = dict(
                training_domain=domain,
                config=cfg,
                config_sha256=digest(cfgpath),
                source_commit=cfg["source_commit"],
                points=[],
                frequencies=table.name,
            )
            state["runs"][key] = run
            with table.open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(["k", "feature", "query_frequency", "document_frequency"])
                for k in cfg["ks"]:
                    q, d, receipt = load_codes(cfg, k)
                    row = measure(q, d, k, writer)
                    row["code_sha256"] = receipt["files"]
                    run["points"].append(row)
                    del q, d
                    print(key, k, row["fraction_sharing_feature"], flush=True)
            run["frequencies_sha256"] = digest(table)
            summary.write_text(json.dumps(state, indent=2) + "\n")
    state["status"] = "complete"
    summary.write_text(json.dumps(state, indent=2) + "\n")


if __name__ == "__main__":
    main()
