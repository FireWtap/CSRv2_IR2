"""Reproduce paper scoring: one 1M block, dense/MRL/custom CSRv2, 512/100/2000.

Compare CSRv2 score_gpu_ms with dense/MRL backend_ms. The former excludes
query-dependent preparation. Complete operator and wall times are also saved.
The 2560-wide Qwen baseline is distinct from the paper's 4096-wide Mistral.
"""

from .benchmark import cli

if __name__ == "__main__":
    cli(reproduction=True)
