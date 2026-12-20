"""Execute each tracked analysis notebook in a separate clean Python kernel."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from jupyter_client import KernelManager


def check(path: Path):
    notebook = json.loads(path.read_text())
    manager = KernelManager(kernel_name="python3", transport="tcp", ip="127.0.0.1")
    manager.kernel_spec.argv[0] = sys.executable
    env = dict(os.environ, MPLBACKEND="Agg")
    manager.start_kernel(cwd=str(path.parent), env=env)
    client = manager.blocking_client()
    client.start_channels()
    plots = 0
    try:
        client.wait_for_ready(timeout=90)
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            if cell["outputs"] or cell["execution_count"] is not None:
                raise ValueError(f"{path}: clear saved outputs before committing")
            code = "".join(cell["source"])
            message_id = client.execute(code, allow_stdin=False)
            deadline = time.monotonic() + 180
            while True:
                message = client.get_iopub_msg(timeout=max(0.1, deadline - time.monotonic()))
                if message["parent_header"].get("msg_id") != message_id:
                    continue
                content = message["content"]
                kind = message["msg_type"]
                if kind == "error":
                    raise RuntimeError(f"{path} {cell['id']}\n" + "\n".join(content["traceback"]))
                if kind in ("display_data", "execute_result") and "image/png" in content["data"]:
                    plots += 1
                if kind == "status" and content["execution_state"] == "idle":
                    break
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
    expected = (0, 1, 2, 2)[int(path.name[:2])]
    if plots != expected:
        raise ValueError(f"{path}: expected {expected} figures, got {plots}")
    print(f"{path.name} passed ({plots} figures)", flush=True)


if __name__ == "__main__":
    for notebook in sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb")):
        check(notebook)
