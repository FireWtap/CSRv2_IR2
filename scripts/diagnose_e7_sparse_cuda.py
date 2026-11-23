"""Direct CUDA 12.6 cuSPARSE calls for the standalone E7 memory diagnostic."""

import ctypes as c
from contextlib import ExitStack
from pathlib import Path

import torch

P = c.c_void_p
I64 = c.c_int64
Size = c.c_size_t
Int = c.c_int
INDEX32, BASE_ZERO, FP32, NO_TRANSPOSE = 2, 0, 0, 0
ALGORITHMS = {"default": 0, "alg2": 4}


class SpGemmError(RuntimeError):
    """A failed cuSPARSE operation and its native status."""

    def __init__(self, operation: str, status: int) -> None:
        """Preserve the operation name and status for the diagnostic."""
        super().__init__(f"cuSPARSE {operation} returned status {status}")
        self.status = status


class SpGemm:
    """Multiply FP32 CSR matrices with the same call sequence for each algorithm."""

    def __init__(self, variant: str) -> None:
        """Bind only the pinned PyTorch environment's cuSPARSE entry points."""
        self.algorithm = ALGORITHMS[variant]
        library = Path(torch.__file__).resolve().parent.parent / "nvidia/cusparse/lib/libcusparse.so.12"
        self.lib = c.CDLL(str(library))
        self.handle = P()
        self.lib.cusparseCreate.argtypes = [c.POINTER(P)]
        self.lib.cusparseDestroy.argtypes = [P]
        self.lib.cusparseSetStream.argtypes = [P, P]
        self.lib.cusparseCreateCsr.argtypes = [
            c.POINTER(P), I64, I64, I64, P, P, P, Int, Int, Int, Int,
        ]
        self.lib.cusparseDestroySpMat.argtypes = [P]
        self.lib.cusparseCsrSetPointers.argtypes = [P, P, P, P]
        self.lib.cusparseSpMatGetSize.argtypes = [P, c.POINTER(I64), c.POINTER(I64), c.POINTER(I64)]
        self.lib.cusparseSpGEMM_createDescr.argtypes = [c.POINTER(P)]
        self.lib.cusparseSpGEMM_destroyDescr.argtypes = [P]
        self.lib.cusparseSpGEMM_getNumProducts.argtypes = [P, c.POINTER(I64)]
        args = [P, Int, Int, P, P, P, P, P, Int, Int, P]
        self.lib.cusparseSpGEMM_workEstimation.argtypes = [*args, c.POINTER(Size), P]
        self.lib.cusparseSpGEMM_estimateMemory.argtypes = [
            *args, c.c_float, c.POINTER(Size), P, c.POINTER(Size),
        ]
        self.lib.cusparseSpGEMM_compute.argtypes = [*args, c.POINTER(Size), P]
        self.lib.cusparseSpGEMM_copy.argtypes = args

    def call(self, name: str, *args) -> None:
        """Interpret cuSPARSE's integer return code."""
        status = getattr(self.lib, "cusparse" + name)(*args)
        if status != 0:
            raise SpGemmError(name, status)

    def __enter__(self) -> "SpGemm":
        """Create a handle on the same CUDA stream used by PyTorch."""
        self.call("Create", c.byref(self.handle))
        try:
            self.call("SetStream", self.handle, torch.cuda.current_stream().cuda_stream)
        except SpGemmError:
            self.lib.cusparseDestroy(self.handle)
            raise
        return self

    def __exit__(self, *_exc) -> None:
        """Release the library handle."""
        self.lib.cusparseDestroy(self.handle)

    def csr_descriptor(
        self, stack: ExitStack, shape: torch.Size | tuple[int, int],
        offsets: torch.Tensor, columns: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
    ) -> P:
        """Describe existing tensor storage, or the initial empty output."""
        descriptor = P()
        self.call(
            "CreateCsr", c.byref(descriptor), *shape, 0 if values is None else values.numel(),
            offsets.data_ptr(), None if columns is None else columns.data_ptr(),
            None if values is None else values.data_ptr(), INDEX32, INDEX32, BASE_ZERO, FP32,
        )
        stack.callback(self.lib.cusparseDestroySpMat, descriptor)
        return descriptor

    def __call__(self, query: torch.Tensor, corpus: torch.Tensor, sizes: dict) -> torch.Tensor:
        """Return exact CSR scores [queries, documents] and record requested buffers."""
        for tensor in (query, corpus):
            if (
                tensor.layout != torch.sparse_csr or tensor.dtype != torch.float32
                or tensor.crow_indices().dtype != torch.int32
                or tensor.col_indices().dtype != torch.int32
                or not tensor.is_cuda
            ):
                raise ValueError("Expected CUDA FP32 CSR with int32 indices")
        device = query.device
        shape = query.shape[0], corpus.shape[1]
        offsets = torch.empty(shape[0] + 1, device=device, dtype=torch.int32)
        alpha, beta = c.c_float(1), c.c_float(0)
        with ExitStack() as stack:
            q, d = [
                self.csr_descriptor(stack, t.shape, t.crow_indices(), t.col_indices(), t.values())
                for t in (query, corpus)
            ]
            out = self.csr_descriptor(stack, shape, offsets)
            operation = P()
            self.call("SpGEMM_createDescr", c.byref(operation))
            stack.callback(self.lib.cusparseSpGEMM_destroyDescr, operation)
            args = (
                self.handle, NO_TRANSPOSE, NO_TRANSPOSE, c.byref(alpha), q, d, c.byref(beta),
                out, FP32, self.algorithm, operation,
            )
            work, compute = Size(), Size()
            self.call("SpGEMM_workEstimation", *args, c.byref(work), None)
            sizes["work_estimation"] = work.value
            work_buffer = torch.empty(work.value, dtype=torch.uint8, device=device)
            self.call("SpGEMM_workEstimation", *args, c.byref(work), work_buffer.data_ptr())
            products = I64()
            self.call("SpGEMM_getNumProducts", operation, c.byref(products))
            sizes["intermediate_products"] = products.value

            if self.algorithm == ALGORITHMS["alg2"]:
                estimate = Size()
                est_args = (*args, c.c_float(0), c.byref(estimate))
                self.call("SpGEMM_estimateMemory", *est_args, None, c.byref(compute))
                sizes["memory_estimation"] = estimate.value
                estimate_buffer = torch.empty(estimate.value, dtype=torch.uint8, device=device)
                self.call(
                    "SpGEMM_estimateMemory", *est_args, estimate_buffer.data_ptr(),
                    c.byref(compute),
                )
                del estimate_buffer
            else:
                self.call("SpGEMM_compute", *args, c.byref(compute), None)
            sizes["compute"] = compute.value
            compute_buffer = torch.empty(compute.value, dtype=torch.uint8, device=device)
            self.call("SpGEMM_compute", *args, c.byref(compute), compute_buffer.data_ptr())

            rows, cols, nnz = I64(), I64(), I64()
            self.call("SpMatGetSize", out, c.byref(rows), c.byref(cols), c.byref(nnz))
            if (rows.value, cols.value) != shape:
                raise RuntimeError("Unexpected cuSPARSE score shape")
            columns = torch.empty(nnz.value, device=device, dtype=torch.int32)
            values = torch.empty(nnz.value, device=device, dtype=torch.float32)
            self.call("CsrSetPointers", out, offsets.data_ptr(), columns.data_ptr(), values.data_ptr())
            self.call("SpGEMM_copy", *args)
        return torch.sparse_csr_tensor(offsets, columns, values, size=shape)
