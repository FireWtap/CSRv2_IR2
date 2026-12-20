#!/bin/bash
set -euo pipefail
export ROOT=${DAS6_ROOT:-/var/scratch/$USER}/rq2_id18
cd "$ROOT"
export E11=${DAS6_ROOT:-/var/scratch/$USER}/csrv2_e11
export PATH="/cm/local/apps/cuda-driver/libs/current/bin:$E11/bin:$PATH"
export UV_CACHE_DIR="$E11/uv_cache" UV_PYTHON_INSTALL_DIR="$E11/uv_python"
export TMPDIR="$E11/tmp" HF_HOME="$E11/hf" WANDB_MODE=offline HF_HUB_OFFLINE=1
export UV_PROJECT_ENVIRONMENT="$E11/CSRv2_IR2/.venv"
export XDG_CACHE_HOME="$ROOT/cache" PYTHONPATH="$ROOT/src"
export CUDA_HOME=/cm/shared/apps/cuda12.6/toolkit/12.6
export LD_LIBRARY_PATH="/cm/local/apps/cuda-driver/libs/current/lib64:$CUDA_HOME/lib64:$UV_PROJECT_ENVIRONMENT/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.6 FLASH_RETR_BACKEND=cuda
export FLASH_RETR_CUDA_CACHE="$ROOT/cache/flash_$SLURM_JOB_ID" TRITON_CACHE_DIR="$ROOT/cache/triton_$SLURM_JOB_ID"
export NUMBA_CACHE_DIR="$ROOT/cache/numba_$SLURM_JOB_ID" PYTHONHASHSEED=0
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
runpy() { uv run --frozen --no-sync python "$@"; }
