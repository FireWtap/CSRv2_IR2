"""Run a small retrieval example or regenerate the paper."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("quickstart", help="Run a local TF-IDF retrieval example")
    pack = commands.add_parser("pack", help="Export anonymized measurements from the run archive")
    pack.add_argument("--predictions", type=Path, required=True)
    pack.add_argument("--tables", type=Path, help="Directory with the seven manuscript .tex tables")
    pack.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("verify", help="Compare computed values to the typeset tables")
    replay = commands.add_parser(
        "reproduce", help="Write tables, plots and supporting measurements"
    )
    group = replay.add_mutually_exclusive_group()
    group.add_argument("--rq", type=int, choices=(1, 2, 3))
    group.add_argument("--table", type=int, choices=range(1, 8))
    group.add_argument("--figure", type=int, choices=range(1, 6))
    replay.add_argument("--out", type=Path, default=Path("results/report/replay"))
    for cmd in (check, replay):
        cmd.add_argument(
            "--bundle",
            type=Path,
            help="Measurement file (defaults to CSRV2_BUNDLE or outputs/csrv2-v1.json.gz)",
        )
        cmd.add_argument("--sha256", help="Expected digest for a separately exported bundle")
    args = parser.parse_args()
    try:
        if args.action == "quickstart":
            from .retrieval import demo

            print(json.dumps(demo(), indent=2))
            return
        if args.action == "pack":
            from .report.export import export

            print(export(args.predictions, args.out, args.tables), args.out)
            return
        from .report import run

        digest = args.sha256 or run.SHA256
        data = run.measurements(args.bundle, digest)
        if args.action == "verify":
            from .report.validation import verify

            if "targets" not in data:
                parser.error("Verification needs a bundle packed with --tables")
            print(json.dumps(verify(data), indent=2))
            return
        products = run.reproduce(
            data, args.out, rq=args.rq, table_number=args.table, figure=args.figure
        )
        run.record(args.out, products, digest)
        noun = "file" if len(products) == 1 else "files"
        print(f"Wrote {len(products)} {noun} and summary.json to {args.out}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
