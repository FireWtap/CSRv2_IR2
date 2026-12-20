"""Bundle committed sources and the single verified data file for CPU replay."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from csrv2_repro.report import archive, run


def git(*args):
    return subprocess.check_output(["git", *args], cwd=run.ROOT, text=True).strip()


def main():
    """Package the selected commit without collecting untracked files or local caches."""
    if git("status", "--porcelain"):
        raise SystemExit("Package from a clean checkout so HEAD matches the analysis code.")
    source = Path(os.environ.get("CSRV2_BUNDLE", run.ROOT / "outputs/csrv2-v1.json.gz"))
    if archive.digest(source) != run.SHA256:
        raise SystemExit("The measurement file differs from the verified submission.")
    commit = git("rev-parse", "HEAD")
    revision = dict(
        git_commit=commit,
        upstream_commit=git("rev-parse", f"{commit}:third_party/CSRv2"),
        gpusparse_commit=git("rev-parse", f"{commit}:third_party/GPUSparse"),
    )
    output = run.ROOT / "outputs/CSRv2-submission.zip"
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        git("archive", "--format=zip", "-o", str(path), commit)
        with ZipFile(path, "a") as z:
            z.write(source, "outputs/csrv2-v1.json.gz")
            z.writestr("outputs/revision.json", json.dumps(revision, indent=2))
        with ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError("Invalid submission ZIP")
        path.replace(output)
    print(archive.digest(output), output)


if __name__ == "__main__":
    main()
