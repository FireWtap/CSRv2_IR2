"""Run from the extracted portable bundle: uv run python verify_bundle.py."""

import hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file
from inference import load_head


def main():
    root = Path(__file__).resolve().parent
    torch.set_num_threads(4)
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        with (root / name).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum failed: {name}")
    samples = load_file(root / "canaries.safetensors")
    x = samples["inputs"]
    for kind in ["csrv2_linear", "linear_mrl", "linear_splade"]:
        model = load_head(root / kind)
        for key, expected in samples.items():
            if not key.startswith(kind + "_k"):
                continue
            k = int(key.removeprefix(kind + "_k").removesuffix("_scores"))
            z = model.encode(x, k)
            actual = model.similarity(z[:8], z[8:])
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        print(kind + ": checksums and all-budget score canaries passed")


if __name__ == "__main__":
    main()
