// Document-only padded rows; no query-dependent matching plan or result cache.
// Warp-per-document register accumulation, inspired by Original CSRv2 highk.cuh.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cstdint>

// Each lane owns four adjacent queries, each warp owns one document.
__global__ void vector_gather(
    const int* __restrict__ features,
    const float* __restrict__ weights,
    const float* __restrict__ queries,
    float* __restrict__ scores,
    int document_count,
    int slots) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int query = blockIdx.y * 128 + (threadIdx.x % 32) * 4;
    if (row >= document_count) return;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int slot = 0; slot < slots; ++slot) {
        const int feature = __ldg(features + int64_t(row) * slots + slot);
        if (feature < 0) continue;  // Padding represents no feature, including empty rows.
        const float weight = __ldg(weights + int64_t(row) * slots + slot);
        const float4 q = __ldg(reinterpret_cast<const float4*>(queries + int64_t(feature) * 512 + query));
        sum.x = fmaf(weight, q.x, sum.x);
        sum.y = fmaf(weight, q.y, sum.y);
        sum.z = fmaf(weight, q.z, sum.z);
        sum.w = fmaf(weight, q.w, sum.w);
    }
    *reinterpret_cast<float4*>(scores + int64_t(row) * 512 + query) = sum;
}

// Validate metadata without device synchronization; IDs come from checked CSR packing.
torch::Tensor score(torch::Tensor ids, torch::Tensor weights, torch::Tensor queries) {
    TORCH_CHECK(ids.is_cuda() && weights.is_cuda() && queries.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(ids.device() == weights.device() && ids.device() == queries.device(), "Device mismatch");
    TORCH_CHECK(ids.scalar_type() == torch::kInt32, "Expected int32 document features");
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32 && queries.scalar_type() == torch::kFloat32,
                "FP32 values required");
    TORCH_CHECK(ids.dim() == 2 && weights.sizes() == ids.sizes(), "Expected [N,L] document arrays");
    TORCH_CHECK(queries.dim() == 2 && queries.size(1) == 512, "Expected [H,512] queries");
    TORCH_CHECK(ids.is_contiguous() && weights.is_contiguous() && queries.is_contiguous(),
                "Contiguous tensors required");
    TORCH_CHECK(ids.size(0) > 0 && ids.size(0) <= INT_MAX && ids.size(1) > 0 && ids.size(1) <= INT_MAX,
                "Unsupported document dimensions");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(queries.data_ptr<float>()) % 16 == 0,
                "Queries require 16-byte alignment for float4 loads");
    const c10::cuda::CUDAGuard guard(queries.device());
    auto output = torch::empty({ids.size(0), 512}, queries.options());
    const dim3 grid((ids.size(0) + 3) / 4, 4);
    vector_gather<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int>(), weights.data_ptr<float>(), queries.data_ptr<float>(),
        output.data_ptr<float>(), ids.size(0), ids.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("score", &score, "Exact document-owned vectorized FP32 scoring");
}
