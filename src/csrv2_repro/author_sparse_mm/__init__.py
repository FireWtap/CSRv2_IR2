"""Register the prepared FP32 CSR implementation of torch.sparse.mm."""
import torch

from . import _build

__all__ = ["last_timing"]


def last_timing():
    """Read GPU event intervals for the last supported call; wait outside timing."""
    prepare, score, total = torch.ops.csr_mm_diagnostics.last_timing()
    if total < 0:
        raise RuntimeError("Phase timing is only available for the optimized CSR x CSR path.")
    return {
        "prepare_gpu_ms": prepare,
        "score_gpu_ms": score,
        "operator_gpu_ms": total,
    }
