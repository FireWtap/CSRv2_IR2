"""Prepare immutable RQ2 configs from the seven previously completed GPU protocols."""

import argparse
import json
from pathlib import Path
from csrv2_repro.paths import scratch_root
import re
import tomllib

from csrv2_repro.performance import benchmark, data, quality, rq2
from csrv2_repro.performance.flash_retrieve.__main__ import validate_config as check_flash

ROOT = scratch_root() / "predictions"
AUDIT = ROOT / "E11/msmarco_in_domain_das6_20261217/runs"
STEMS = {
    "csrv2_linear": "csrv2_linear",
    "linear_mrl": "mrl_linear",
    "linear_splade": "splade_linear",
}
GRID = {
    "native_mrl": ["quality"],
    "linear_mrl": ["quality", "gemm"],
    "linear_splade": ["quality", "spgemm", "gpusparse", "flash"],
    "csrv2_linear": ["quality", "spgemm", "gpusparse", "flash"],
}


def prior(rep, mode):
    if mode == "quality":
        rep, mode = "linear_mrl", "gemm"
    name = STEMS[rep]
    suffix = {
        "gemm": "search",
        "spgemm": "spgemm_search",
        "gpusparse": "gpusparse_search",
        "flash": "flashretrieve_sweep",
    }[mode]
    exp = "E10" if mode == "flash" else "E7"
    path = ROOT / exp / f"msmarco_1m_{name}_{suffix}" / "summary.json"
    previous = json.loads(path.read_text())
    c = previous["provenance"]["config"]
    assert c["representation"] == rep and previous["status"] == "complete"
    assert previous["provenance"]["gpu"] == "NVIDIA A100-SXM4-40GB"
    if exp == "E7":
        assert previous["protocol"] == c
        assert (
            sorted(row["case"]["k"] for row in previous["cases"] if row["status"] == "complete")
            == rq2.KS
        )
    return c, path


def config(rep, mode, heads, tag):
    old, source = prior(rep, mode)
    cfg = {k: v for k, v in old.items() if k not in ("quality_reference", "linear", "index_root")}
    run = f"rq2_{tag}_{rep}_{mode}"
    cfg.update(
        run_name=run,
        representation=rep,
        rq2_in_domain=True,
        reference_protocol=str(source),
        reference_sha256=data.digest(source),
    )
    if rep in rq2.HEADS:
        folder, epoch, digest = rq2.HEADS[rep]
        metadata = AUDIT / folder / "metadata.json"
        m = json.loads(metadata.read_text())
        s = json.loads((metadata.parent / "summary.json").read_text())
        assert m["inference_sha256"] == digest and m["epoch"] == epoch == s["best_epoch"]
        assert s["status"] == "complete" and m["name"] == rep
        cfg["linear"] = dict(
            head_dir=str(heads / folder),
            metadata=str(metadata),
            metadata_sha256=data.digest(metadata),
            sha256=digest,
            epoch=epoch,
            hidden_dim=m["output_dim"],
        )
    if mode == "quality":
        for key in (
            "methods",
            "selection_methods",
            "search_warmup",
            "search_rounds",
            "always_mark",
            "marker_pairs",
            "marker_overhead_limit",
            "profile_rounds",
            "preflight_batches",
        ):
            del cfg[key]
        cfg.update(
            scope="quality",
            quality_batch_size=32,
            qrels=str(Path(cfg["manifest"]).with_name("qrels.json")),
            qrels_sha256=rq2.QRELS,
            rankings_dir=str(ROOT / "E7" / run / "rankings"),
        )
    elif mode == "flash":
        cfg["index_root"] = str(ROOT / "E10/flashretrieve_indexes" / run)
    return cfg


def verify(cfg, mode):
    rq2.check_data(cfg)
    assert cfg["embedding_source"] == "encoded" and cfg["embedding_dim"] == 2560
    assert cfg["prepare_batch_size"] == 16384 and cfg["top_n"] == 10
    assert cfg["dense"]["revision"] == "5cf2132abc99cad020ac570b19d031efec650f2b"
    assert cfg["prompt_mode"] == "query" and cfg["document_prompt"] == ""
    if mode in ("quality", "flash"):
        assert cfg["qrels_sha256"] == rq2.QRELS
    if mode == "quality":
        assert cfg["quality_batch_size"] == 32
        return
    old, _ = prior(cfg["representation"], mode)
    changed = {k for k in old if old[k] != cfg.get(k)}
    assert changed <= {"run_name", "linear", "quality_reference", "index_root"}, changed
    assert "quality_reference" not in cfg
    assert [
        cfg[k]
        for k in (
            "scope",
            "query_batch_size",
            "search_warmup",
            "search_rounds",
            "marker_pairs",
            "marker_overhead_limit",
            "profile_rounds",
        )
    ] == ["search", 512, 100, 2000, 10, 0.02, 20]
    if mode == "flash":
        check_flash(cfg)
    else:
        benchmark.validate_config(cfg)
        assert cfg["require_a100_40gb"] and cfg["corpus_block_sizes"] == [1000000]
        method, selector = {
            "gemm": ("mrl", "dense_topk"),
            "spgemm": ("native_spgemm", "padded_row"),
            "gpusparse": ("gpusparse", "dense_topk"),
        }[mode]
        assert benchmark.cases(cfg) == [
            dict(method=method, k=k, selector=selector, block_size=1000000) for k in rq2.KS
        ]


def write_cfg(path, cfg):
    # These protocols contain scalar fields, lists and one level of TOML tables.
    lines = [f"{k} = {json.dumps(v)}" for k, v in cfg.items() if not isinstance(v, dict)]
    for name, val in cfg.items():
        if isinstance(val, dict):
            lines.append(f"[{name}]")
            lines.extend(f"{k} = {json.dumps(v)}" for k, v in val.items())
    text = "\n".join(lines) + "\n"
    assert tomllib.loads(text) == cfg
    if path.exists() and path.read_text() != text:
        raise FileExistsError(path)
    if not path.exists():
        path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--heads", required=True, type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--check-heads", action="store_true")
    args = parser.parse_args()
    assert re.fullmatch("[a-z0-9_]+", args.tag)
    dest = Path("outputs") / f"rq2_{args.tag}" / "configs"
    dest.mkdir(parents=True, exist_ok=True)
    for rep, modes in GRID.items():
        for mode in modes:
            cfg = config(rep, mode, args.heads.resolve(), args.tag)
            path = dest / f"{rep}_{mode}.toml"
            write_cfg(path, cfg)
            verify(data.load_config(path), mode)
            print("Protocol verified", path, flush=True)
            if args.check_inputs and rep == "native_mrl":
                rows = data.load_rows(cfg)
                qids, pids, _ = quality.load_labels(cfg, rows)
                assert (len(qids), len(pids)) == (6980, 1000000)
                vec, _ = data.load_vectors(cfg, rows, ("dense",))
                rq2.linear.check_inputs(vec)
                print("Verified frozen inputs and labels", flush=True)
            if args.check_heads and mode == "quality" and rep in rq2.HEADS:
                import torch

                _, meta = rq2.load_head(cfg, torch.device("cpu"))
                print(rep, meta["inference_sha256"], flush=True)
