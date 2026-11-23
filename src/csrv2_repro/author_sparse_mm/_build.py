from pathlib import Path

from torch.utils.cpp_extension import load

load(
    name="csr_sparse_mm_custom_extended",
    sources=[str(Path(__file__).with_name("backend.cu"))],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-lineinfo", "-std=c++17"],
    is_python_module=False,
    verbose=False,
)
