// One CTA owns one query and 1024 documents. Only document tile offsets are offline.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

constexpr int TILE = 1024;
constexpr int THREADS = 128;

// Every output cell is initialized locally and written once; no global atomic updates.
__global__ void blocked_scores(
    const int* __restrict__ ranges,
    const int* __restrict__ ids,
    const float* __restrict__ weights,
    const int* __restrict__ query_ids,
    const float* __restrict__ query_weights,
    float* __restrict__ output,
    int documents, int features, int tiles, int slots) {
    __shared__ float sums[TILE];
    const int tile = blockIdx.x;
    const int query = blockIdx.y;
    const int doc_start = tile * TILE;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    for (int d = threadIdx.x; d < TILE; d += THREADS) sums[d] = 0.f;
    __syncthreads();
    // Four warps visit disjoint live query slots. All matches stay online.
    for (int slot = warp; slot < slots; slot += THREADS / 32) {
        const int feature = query_ids[int64_t(query) * slots + slot];
        if (feature < 0 || feature >= features) continue;
        const float q = query_weights[int64_t(query) * slots + slot];
        const int64_t address = int64_t(feature) * (tiles + 1) + tile;
        const int begin = ranges[address];
        const int end = ranges[address + 1];
        for (int64_t p = int64_t(begin) + lane; p < end; p += 32) {
            atomicAdd(sums + ids[p] - doc_start, q * weights[p]);
        }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < TILE && doc_start + d < documents; d += THREADS) {
        output[int64_t(query) * documents + doc_start + d] = sums[d];
    }
}

// Metadata validation is host-only; checked document packing guarantees posting bounds.
torch::Tensor score(torch::Tensor ranges, torch::Tensor ids, torch::Tensor weights,
                    torch::Tensor query_ids, torch::Tensor query_weights, int64_t documents) {
    TORCH_CHECK(documents > 0 && documents < INT_MAX, "Invalid document count");
    const int64_t tiles = (documents + TILE - 1) / TILE;
    TORCH_CHECK(ranges.dim() == 2 && ranges.size(0) > 0 && ranges.size(1) == tiles + 1,
                "Invalid feature/tile ranges");
    TORCH_CHECK(ids.dim() == 1 && weights.sizes() == ids.sizes(), "Invalid postings");
    TORCH_CHECK(query_ids.dim() == 2 && query_weights.sizes() == query_ids.sizes(),
                "Invalid packed queries");
    TORCH_CHECK(query_ids.size(0) > 0 && query_ids.size(0) <= 65535 && query_ids.size(1) > 0 &&
                query_ids.size(1) <= INT_MAX, "Invalid query dimensions");
    TORCH_CHECK(ranges.scalar_type() == torch::kInt32 && ids.scalar_type() == torch::kInt32 &&
                query_ids.scalar_type() == torch::kInt32, "Expected int32 coordinates");
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32 && query_weights.scalar_type() == torch::kFloat32,
                "Expected FP32 weights");
    for (const auto& tensor : {ranges, ids, weights, query_ids, query_weights}) {
        TORCH_CHECK(tensor.is_cuda() && tensor.device() == ids.device() && tensor.is_contiguous(),
                    "Expected contiguous tensors on one CUDA device");
    }
    const c10::cuda::CUDAGuard guard(ids.device());
    auto output = torch::empty({query_ids.size(0), documents}, weights.options());
    blocked_scores<<<dim3(tiles, query_ids.size(0)), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        ranges.data_ptr<int>(), ids.data_ptr<int>(), weights.data_ptr<float>(),
        query_ids.data_ptr<int>(), query_weights.data_ptr<float>(), output.data_ptr<float>(),
        documents, ranges.size(0), tiles, query_ids.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("score", &score, "Exact blocked postings with shared-memory accumulation");
}
