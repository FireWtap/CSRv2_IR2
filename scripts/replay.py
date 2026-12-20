# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib==3.10.3",
#     "numpy==2.2.6",
#     "pandas==2.3.0",
#     "scikit-learn==1.7.0",
#     "scipy==1.16.0",
# ]
# ///
"""CPU-only entry point for the submission archive, usable from an extracted zip."""

from pathlib import Path
import sys

# PEP 723 runs in an isolated environment without installing the GPU package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from csrv2_repro.__main__ import main  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] not in (
        "verify",
        "reproduce",
        "quickstart",
        "-h",
        "--help",
    ):
        sys.exit("Use the full project environment for exporting new archives.")
    main()
