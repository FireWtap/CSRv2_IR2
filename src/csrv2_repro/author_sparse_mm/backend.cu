#define AT_PER_OPERATOR_HEADERS
#include <ATen/TensorOperators.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/argsort.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/cumsum.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/floor_divide.h>
#include <ATen/ops/full.h>
#include <ATen/ops/nonzero.h>
#include <ATen/ops/sparse_coo_tensor.h>
#include <ATen/ops/sparse_csr_tensor.h>
#include <ATen/ops/tensor.h>
#include <ATen/ops/topk.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#include <algorithm>

#include <ATen/ops/mm.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <climits>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <vector>

namespace {
#include "highk.cuh"
constexpr int kWorkerStreams = 8;

__host__ __device__ constexpr int slot_bits(int feature_count) {
    return feature_count == 2    ? 1
           : feature_count == 4  ? 2
           : feature_count == 8  ? 3
           : feature_count == 16 ? 4
           : feature_count == 32 ? 5
                                 : 6;
}

// Buffers consumed by this invocation's score phase.
struct ExecutionPlan {
    at::Tensor documents, query_columns;
    at::Tensor group_offsets, coordinates, hot_only_heads;
    at::Tensor packed_terms, degree_term_offsets, cold_heads;
    at::Tensor query_gather_offsets, query_values;
    at::Tensor document_hot_masks, hot_document_values;
    at::Tensor hot_query_gather_offsets, hot_query_values;
    at::Tensor query_mask_bases, tile_query_bases, uniform_document_tiles;
    at::Tensor tail_groups;
    std::vector<at::Tensor> degree_groups;
    std::vector<int64_t> degree_output_counts;
    int document_count = 0, features_per_document = 0, hot_feature_count = 0;
    int output_count = 0, threads = 256, document_tile_count = 0, groups_per_degree = 0;
} plan;

// Records are needed only to form the lossless coefficient plan and COO indices.
struct PreparationScratch {
    at::Tensor hot_document_slots, feature_query_offsets;
    at::Tensor record_offsets, records, tail_offsets, tail_codes, tail_heads;
    std::vector<int64_t> degree_term_starts;
    int tail_output_start = 0;
};

struct ExecutionStreams {
    std::vector<cudaStream_t> workers;
    std::vector<cudaEvent_t> completion;
    cudaEvent_t inputs_ready = nullptr;
    cudaStream_t last_caller = nullptr;
    int device = -1;
    bool previous = false, have_caller = false;

    void synchronize() {
        if (device < 0) {
            return;
        }
        c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, device));
        for (auto worker : workers) {
            C10_CUDA_CHECK(cudaStreamSynchronize(worker));
        }
        if (have_caller) {
            C10_CUDA_CHECK(cudaStreamSynchronize(last_caller));
        }
    }

    void close() noexcept {
        if (device < 0) {
            return;
        }
        int previous_device = -1;
        cudaGetDevice(&previous_device);
        cudaSetDevice(device);
        for (auto worker : workers) {
            cudaStreamSynchronize(worker);
        }
        if (have_caller) {
            cudaStreamSynchronize(last_caller);
        }
        for (auto event : completion) {
            cudaEventDestroy(event);
        }
        if (inputs_ready) {
            cudaEventDestroy(inputs_ready);
        }
        for (auto worker : workers) {
            cudaStreamDestroy(worker);
        }
        workers.clear();
        completion.clear();
        inputs_ready = nullptr;
        previous = false;
        have_caller = false;
        last_caller = nullptr;
        device = -1;
        if (previous_device >= 0) {
            cudaSetDevice(previous_device);
        }
    }

    void ensure(int target) {
        constexpr int count = kWorkerStreams;
        if (device == target && int(workers.size()) == count) {
            return;
        }
        close();
        device = target;
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&inputs_ready, cudaEventDisableTiming));
        for (int i = 0; i < count; ++i) {
            cudaStream_t worker = nullptr;
            cudaEvent_t event = nullptr;
            C10_CUDA_CHECK(cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking));
            workers.push_back(worker);
            C10_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            completion.push_back(event);
        }
    }

    ~ExecutionStreams() {
        close();
    }
} execution_streams;

unsigned *u32(const at::Tensor &tensor) {
    return reinterpret_cast<unsigned *>(tensor.data_ptr<int>());
}

unsigned short *u16(const at::Tensor &tensor) {
    return reinterpret_cast<unsigned short *>(tensor.data_ptr<int16_t>());
}

bool inputs_compatible(const at::Tensor &a, const at::Tensor &b) {
    if (a.layout() != at::kSparseCsr || b.layout() != at::kSparseCsr || !a.is_cuda() ||
        !b.is_cuda() || a.device() != b.device() || a.requires_grad() || b.requires_grad()) {
        return false;
    }
    if (a.dim() != 2 || b.dim() != 2 || a.size(1) != b.size(0) || b.size(1) != 512 || !a.size(0) ||
        a.size(1) > INT_MAX / 512 || a.scalar_type() != at::kFloat ||
        b.scalar_type() != at::kFloat) {
        return false;
    }
    auto ap = a.crow_indices(), ac = a.col_indices(), av = a.values(), bp = b.crow_indices(),
         bc = b.col_indices(), bv = b.values();
    if (ap.scalar_type() != at::kInt || ac.scalar_type() != at::kInt ||
        bp.scalar_type() != at::kInt || bc.scalar_type() != at::kInt) {
        return false;
    }
    if (av.dim() != 1 || bv.dim() != 1 || !ap.is_contiguous() || !ac.is_contiguous() ||
        !av.is_contiguous() || !bp.is_contiguous() || !bc.is_contiguous() || !bv.is_contiguous()) {
        return false;
    }
    int64_t n = a.size(0), nz = ac.numel();
    if (nz % n) {
        return false;
    }
    int64_t k = nz / n;
    if ((k != 2 && k != 4 && k != 8 && k != 16 && k != 32 && k != 64) || n > INT_MAX / 512 ||
        n > INT_MAX / (k + 1) || nz > INT_MAX || bc.numel() > 65536 || av.numel() != nz ||
        bv.numel() != bc.numel()) {
        return false;
    }
    return ap.numel() == n + 1 && bp.numel() == b.size(0) + 1;
}

__global__ void validate_csr(const int *p, const int *c, int rows, int cols, int nnz, int fixed,
                             int *bad) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r == 0 && (p[0] != 0 || p[rows] != nnz)) {
        atomicExch(bad, 1);
    }
    if (r >= rows) {
        return;
    }
    int s = p[r], e = p[r + 1];
    if (s < 0 || e < s || e > nnz || (fixed >= 0 && e - s != fixed)) {
        atomicExch(bad, 1);
        return;
    }
    int prev = -1;
    for (int j = s; j < e; ++j) {
        int q = c[j];
        if (q < 0 || q >= cols || q <= prev) {
            atomicExch(bad, 1);
        }
        prev = q;
    }
}

__global__ void build_query_slot_map(const int *ptr, const int *cols, signed char *map,
                                     int *offsets, int *slots, int *hbad, int h, int k) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= h) {
        return;
    }
    for (int p = ptr[f]; p < ptr[f + 1]; ++p) {
        int q = cols[p], s = atomicAdd(slots + q, 1);
        if (s >= k) {
            atomicExch(hbad, 1);
            continue;
        }
        map[(long long)f * 512 + q] = s;
        offsets[q * k + s] = p;
    }
}

__global__ void mark_hot_features(const int *hot, unsigned char *is_hot, const int *qp,
                                  const int *qc, int *offsets, int hot_feature_count) {
    int t = threadIdx.x;
    if (t >= hot_feature_count) {
        return;
    }
    int f = hot[t];
    is_hot[f] = 1;
    for (int p = qp[f]; p < qp[f + 1]; ++p) {
        offsets[t * 512 + qc[p]] = p;
    }
}

__global__ void count_output_groups(const int *di, const signed char *map,
                                    const unsigned char *is_hot, const int *hot,
                                    unsigned char *hot_slots, unsigned *hot_masks,
                                    unsigned char *cold, int *counts, int n, int k,
                                    int hot_feature_count, int document_tiles) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= n) {
        return;
    }
    int hs = 255;
    if (lane < hot_feature_count) {
        int f = hot[lane];
        for (int j = 0; j < k; ++j) {
            if (di[(long long)row * k + j] == f) {
                hs = j;
            }
        }
    }
    unsigned hm = __ballot_sync(0xffffffff, lane < hot_feature_count && hs != 255);
    if (lane == 0) {
        hot_masks[row] = hm;
    }
    int hc = __popc(hm);
    if (lane < hot_feature_count && hs != 255) {
        int r = __popc(hm & ((1u << lane) - 1));
        hot_slots[(long long)row * hot_feature_count + r] = hs;
    }
    for (int qbase = 0; qbase < 512; qbase += 32) {
        int q = qbase + lane, total = 0, d = 0;
        for (int j = 0; j < k; ++j) {
            int f = di[(long long)row * k + j];
            bool live = map[(long long)f * 512 + q] >= 0;
            total += live;
            d += live && !is_hot[f];
        }
        int degree = total ? d : 255;
        cold[(long long)row * 512 + q] = degree;
        unsigned peers = __match_any_sync(0xffffffff, degree);
        if (total && lane == __ffs(peers) - 1) {
            atomicAdd(counts + ((long long)d * (hot_feature_count + 1) + hc) * document_tiles +
                          row / 32,
                      __popc(peers));
        }
    }
}

__global__ void count_record_words(const int *counts, int *sizes, int groups_per_degree, int bits) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= 9 * groups_per_degree) {
        return;
    }
    int d = g / groups_per_degree, need = (14 + d * bits + 31) / 32,
        words = need <= 1   ? 1
                : need <= 2 ? 2
                            : 4;
    sizes[g] = d ? ((counts[g] * words + 3) / 4) * 4 : 0;
}

__global__ void count_tail_codes(const int *counts, int *sizes, int groups, int groups_per_degree) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < groups) {
        sizes[g] = (g / groups_per_degree) > 8 ? counts[g] * (g / groups_per_degree) : 0;
    }
}

__global__ void
build_output_structure(const int *di, const signed char *map, const unsigned char *is_hot,
                       const unsigned char *cold, const unsigned *hot_masks, const int *counts,
                       const int *group_offsets, const int *record_offsets, const int *tail_offsets,
                       int *cursor, unsigned *records, unsigned short *qzero, unsigned short *qtail,
                       unsigned short *tailcodes, int64_t *coords, int n, int k, int nnz,
                       int tail_output_start, int bits, int hot_feature_count, int document_tiles) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= n) {
        return;
    }
    for (int qb = 0; qb < 512; qb += 32) {
        int q = qb + lane, d = cold[(long long)row * 512 + q];
        bool valid = d != 255;
        unsigned peers = __match_any_sync(0xffffffff, d);
        int leader = __ffs(peers) - 1, first = 0;
        int hc = __popc(hot_masks[row]),
            g = (d * (hot_feature_count + 1) + hc) * document_tiles + row / 32;
        if (valid && lane == leader) {
            first = atomicAdd(cursor + g, __popc(peers));
        }
        first = __shfl_sync(0xffffffff, first, leader);
        if (valid) {
            int pos = first + __popc(peers & ((1u << lane) - 1)), out = group_offsets[g] + pos,
                size = counts[g];
            coords[out] = row;
            coords[(long long)nnz + out] = q;
            unsigned head = (row % 32) | (q << 5);
            if (d == 0) {
                qzero[out] = head;
                continue;
            }
            unsigned r[4] = {head, 0, 0, 0};
            int term = 0, tailbase = tail_offsets[g];
            if (d > 8) {
                qtail[out - tail_output_start] = head;
            }
            for (int j = 0; j < k; ++j) {
                int f = di[(long long)row * k + j], qs = map[(long long)f * 512 + q];
                if (qs >= 0 && !is_hot[f]) {
                    unsigned code = j | (qs << (bits / 2));
                    if (d <= 8) {
                        int bit = 14 + term * bits, w = bit / 32, s = bit % 32;
                        r[w] |= code << s;
                        if (s + bits > 32) {
                            r[w + 1] |= code >> (32 - s);
                        }
                    } else {
                        tailcodes[tailbase + term * size + pos] = code;
                    }
                    ++term;
                }
            }
            if (d <= 8) {
                int need = (14 + d * bits + 31) / 32, words = need <= 1 ? 1 : need <= 2 ? 2 : 4;
                for (int w = 0; w < words; ++w) {
                    records[record_offsets[g] + pos * words + w] = r[w];
                }
            }
        }
    }
}

__global__ void gather_query_values(const float *input, const int *offsets, float *output,
                                    int count) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < count) {
        int source = offsets[p];
        output[p] = source >= 0 ? input[source] : 0;
    }
}

__global__ void copy_hot_document_values(const float *input, const unsigned char *slots,
                                         float *output, int n, int k, int hot_feature_count) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n * hot_feature_count) {
        int row = p / hot_feature_count, slot = slots[p];
        output[p] = slot == 255 ? 0 : input[(long long)row * k + slot];
    }
}

__global__ void build_hot_query_gather_offsets(const int *hot_offsets, const int *bases,
                                               int *offsets) {
    int mask = blockIdx.x, hc = __popc(unsigned(mask));
    if (!hc) {
        return;
    }
    int P = hc <= 1 ? 1 : hc <= 2 ? 2 : hc <= 4 ? 4 : 8, base = bases[mask];
    for (int index = threadIdx.x; index < 512 * P; index += blockDim.x) {
        int q = index / P, ordinal = index % P, source = -1;
        if (ordinal < hc) {
            unsigned remaining = mask;
            for (int j = 0; j < ordinal; ++j) {
                remaining &= remaining - 1;
            }
            int rank = __ffs(remaining) - 1;
            source = hot_offsets[rank * 512 + q];
        }
        offsets[base + index] = source;
    }
}

__global__ void build_tile_query_bases(const unsigned *masks, const int *bases, int *output,
                                       int n) {
    int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile * 32 < n) {
        output[tile] = bases[masks[tile * 32]];
    }
}

template <int P>
__device__ __forceinline__ float hot_dot(const float *document, const float *query) {
    float score = 0;
    if constexpr (P == 1) {
        return fmaf(__ldg(document), __ldg(query), score);
    } else if constexpr (P == 2) {
        float2 d = __ldg(reinterpret_cast<const float2 *>(document)),
               q = __ldg(reinterpret_cast<const float2 *>(query));
        score = fmaf(d.x, q.x, score);
        return fmaf(d.y, q.y, score);
    } else {
        float4 d = __ldg(reinterpret_cast<const float4 *>(document)),
               q = __ldg(reinterpret_cast<const float4 *>(query));
        score = fmaf(d.x, q.x, score);
        score = fmaf(d.y, q.y, score);
        score = fmaf(d.z, q.z, score);
        score = fmaf(d.w, q.w, score);
        if constexpr (P == 8) {
            d = __ldg(reinterpret_cast<const float4 *>(document + 4));
            q = __ldg(reinterpret_cast<const float4 *>(query + 4));
            score = fmaf(d.x, q.x, score);
            score = fmaf(d.y, q.y, score);
            score = fmaf(d.z, q.z, score);
            score = fmaf(d.w, q.w, score);
        }
        return score;
    }
}

template <int ILP, int P>
__device__ __forceinline__ void
apply_hot_prefix(float (&score)[ILP], const int (&row)[ILP], const int (&q)[ILP],
                 const bool (&valid)[ILP], const float *hot_document_values,
                 const float *hot_query_values, const unsigned *masks, const int *bases,
                 bool uniform, int tilebase, int hot_feature_count) {
#pragma unroll
    for (int u = 0; u < ILP; ++u) {
        if (valid[u]) {
            int base = uniform ? tilebase : __ldg(bases + __ldg(masks + row[u]));
            score[u] = hot_dot<P>(hot_document_values + (long long)row[u] * hot_feature_count,
                                  hot_query_values + base + q[u] * P);
        }
    }
}

template <int ILP>
__device__ __forceinline__ void
add_hot_prefix(float (&score)[ILP], const int (&row)[ILP], const int (&q)[ILP],
               const bool (&valid)[ILP], const float *hot_document_values,
               const float *hot_query_values, const unsigned *masks, const int *bases, bool uniform,
               int tilebase, int hot_feature_count, int hc) {
// HC is CTA-uniform; branch selects a fixed-size vector dot for every record.
#define DOT(P)                                                                                     \
    apply_hot_prefix<ILP, P>(score, row, q, valid, hot_document_values, hot_query_values, masks,   \
                             bases, uniform, tilebase, hot_feature_count)
    if (hc == 0) {
        return;
    }
    if (hc == 1) {
        DOT(1);
    } else if (hc == 2) {
        DOT(2);
    } else if (hc <= 4) {
        DOT(4);
    } else {
        DOT(8);
    }
#undef DOT
}

__global__ void find_uniform_document_tiles(const unsigned *masks, unsigned char *uniform, int n) {
    int tile = blockIdx.x * blockDim.x + threadIdx.x, base = tile * 32;
    if (base >= n) {
        return;
    }
    unsigned mask = masks[base];
    bool same = true;
    for (int row = base + 1; row < min(base + 32, n); ++row) {
        if (masks[row] != mask) {
            same = false;
        }
    }
    uniform[tile] = same;
}

__global__ void pack_cold_document_values(const float *document_values, const int *group_offsets,
                                          const int *record_offsets, const unsigned *records,
                                          const int *tail_offsets, const unsigned short *tc,
                                          const unsigned short *qt, const int *degree_term_offsets,
                                          unsigned *out, unsigned short *cold_heads,
                                          int hot_only_outputs, int groups_per_degree,
                                          int document_tiles, int k, int sb,
                                          int tail_output_start) {
    int g = blockIdx.x, d = g / groups_per_degree, size = group_offsets[g + 1] - group_offsets[g],
        tile = (g % groups_per_degree) % document_tiles;
    if (!d || !size) {
        return;
    }
    int degreeStart = group_offsets[d * groups_per_degree],
        degreeTotal = group_offsets[(d + 1) * groups_per_degree] - degreeStart,
        termBase = degree_term_offsets[d], globalStart = group_offsets[g] - degreeStart,
        pitch = (degreeTotal + 31) & ~31;
    if (d <= 8) {
        int need = (14 + d * sb * 2 + 31) / 32, words = need <= 1 ? 1 : need <= 2 ? 2 : 4;
        for (int i = threadIdx.x; i < size; i += blockDim.x) {
            unsigned r[4] = {};
            for (int w = 0; w < words; ++w) {
                r[w] = records[record_offsets[g] + i * words + w];
            }
            int row = tile * 32 + (r[0] & 31), q = (r[0] >> 5) & 511;
            cold_heads[group_offsets[g] + i - hot_only_outputs] = r[0] & 16383;
            for (int j = 0; j < d; ++j) {
                int bit = 14 + j * 2 * sb, w = bit / 32, sh = bit % 32;
                unsigned c = r[w] >> sh;
                if (sh + 2 * sb > 32) {
                    c |= r[w + 1] << (32 - sh);
                }
                c &= (1u << (2 * sb)) - 1;
                unsigned bits =
                    __float_as_uint(__ldg(document_values + (long long)row * k + (c & (k - 1))));
                out[termBase + j * pitch + globalStart + i] =
                    (bits & 0x03ffffffu) | ((c >> sb) << 26);
            }
        }
    } else {
        for (int i = threadIdx.x; i < size; i += blockDim.x) {
            unsigned h = qt[group_offsets[g] + i - tail_output_start];
            int row = tile * 32 + (h & 31), q = h >> 5;
            cold_heads[group_offsets[g] + i - hot_only_outputs] = h;
            for (int j = 0; j < d; ++j) {
                unsigned c = tc[tail_offsets[g] + j * size + i];
                unsigned bits =
                    __float_as_uint(__ldg(document_values + (long long)row * k + (c & (k - 1))));
                out[termBase + j * pitch + globalStart + i] =
                    (bits & 0x03ffffffu) | ((c >> sb) << 26);
            }
        }
    }
}

__global__ void validate_lossless_document_values(const float *values, int n, int *bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool invalid = i < n && ((__float_as_uint(__ldg(values + i)) & 0xfc000000u) != 0x3c000000u);
    if (__any_sync(0xffffffffu, invalid) && (threadIdx.x & 31) == 0) {
        atomicExch(bad, 1);
    }
}

__device__ __forceinline__ unsigned load_word_cg(const unsigned *p) {
    unsigned v;
    asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned load_qid_cg(const unsigned short *p) {
    unsigned short v;
    asm volatile("ld.global.cg.u16 %0,[%1];" : "=h"(v) : "l"(p));
    return unsigned(v);
}

__device__ __forceinline__ float load_query_last(const float *p) {
    float v;
    asm volatile("ld.global.L1::evict_last.f32 %0,[%1];" : "=f"(v) : "l"(p));
    return v;
}

void copy_document_operands(const PreparationScratch &scratch, cudaStream_t stream) {
    pack_cold_document_values<<<(plan.features_per_document + 1) * plan.groups_per_degree, 128, 0,
                                stream>>>(
        plan.documents.values().data_ptr<float>(), plan.group_offsets.data_ptr<int>(),
        scratch.record_offsets.data_ptr<int>(),
        reinterpret_cast<unsigned *>(scratch.records.data_ptr<int>()),
        scratch.tail_offsets.data_ptr<int>(),
        reinterpret_cast<unsigned short *>(scratch.tail_codes.data_ptr<int16_t>()),
        reinterpret_cast<unsigned short *>(scratch.tail_heads.data_ptr<int16_t>()),
        plan.degree_term_offsets.data_ptr<int>(),
        reinterpret_cast<unsigned *>(plan.packed_terms.data_ptr<int>()),
        reinterpret_cast<unsigned short *>(plan.cold_heads.data_ptr<int16_t>()),
        plan.degree_output_counts[0], plan.groups_per_degree, plan.document_tile_count,
        plan.features_per_document, slot_bits(plan.features_per_document),
        scratch.tail_output_start);
    copy_hot_document_values<<<((int64_t)plan.document_count * plan.hot_feature_count + 255) / 256,
                               256, 0, stream>>>(
        plan.documents.values().data_ptr<float>(),
        scratch.hot_document_slots.data_ptr<unsigned char>(),
        plan.hot_document_values.data_ptr<float>(), plan.document_count, plan.features_per_document,
        plan.hot_feature_count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K>
__global__ void
score_hot_only(const float *__restrict__ hot_document_values, const int *__restrict__ active_groups,
               const int *__restrict__ group_offsets, const unsigned short *__restrict__ qzero,
               float *__restrict__ output_values, int document_tiles, int hot_feature_count,
               const unsigned *document_hot_masks, const int *query_mask_bases,
               const int *tile_query_bases, const unsigned char *uniform_document_tiles,
               const float *hot_query_values) {
    constexpr int ILP = 4;
    int local_group = active_groups[blockIdx.x], document_tile = local_group % document_tiles,
        hot_count = local_group / document_tiles;
    int output_begin = group_offsets[local_group],
        group_size = group_offsets[local_group + 1] - output_begin;
    bool uniform = __ldg(uniform_document_tiles + document_tile) != 0;
    int tilebase = __ldg(tile_query_bases + document_tile);
    for (int base = threadIdx.x; base < group_size; base += blockDim.x * ILP) {
        int document_rows[ILP], query_ids[ILP];
        float scores[ILP] = {};
        bool valid[ILP];
#pragma unroll
        for (int u = 0; u < ILP; ++u) {
            int p = base + u * blockDim.x;
            valid[u] = p < group_size;
            unsigned head = valid[u] ? __ldg(qzero + output_begin + p) : 0;
            document_rows[u] = document_tile * 32 + (head & 31);
            query_ids[u] = (head >> 5) & 511;
        }
        add_hot_prefix<ILP>(scores, document_rows, query_ids, valid, hot_document_values,
                            hot_query_values, document_hot_masks, query_mask_bases, uniform,
                            tilebase, hot_feature_count, hot_count);
#pragma unroll
        for (int u = 0; u < ILP; ++u) {
            if (base + u * blockDim.x < group_size) {
                output_values[output_begin + base + u * blockDim.x] = scores[u];
            }
        }
    }
}

template <int K, int D>
__global__ void score_fixed_degree(
    const unsigned *__restrict__ packed_terms, const float *__restrict__ query_values,
    const unsigned short *__restrict__ cold_heads, const int *__restrict__ degree_term_offsets,
    const int *__restrict__ group_offsets, const int *__restrict__ active_groups,
    float *__restrict__ output_values, int document_tiles, int hot_feature_count,
    int hot_only_outputs, const float *__restrict__ hot_document_values,
    const unsigned *__restrict__ document_hot_masks, const int *__restrict__ query_mask_bases,
    const int *__restrict__ tile_query_bases,
    const unsigned char *__restrict__ uniform_document_tiles,
    const float *__restrict__ hot_query_values) {
    constexpr int ILP = 4;
    int local_group = active_groups[blockIdx.x],
        groups_per_degree = (hot_feature_count + 1) * document_tiles,
        g = D * groups_per_degree + local_group, output_begin = group_offsets[g],
        group_size = group_offsets[g + 1] - output_begin;
    int degree_begin = group_offsets[D * groups_per_degree],
        total = group_offsets[(D + 1) * groups_per_degree] - degree_begin,
        term_begin = degree_term_offsets[D], group_position = output_begin - degree_begin,
        degree_stride = (total + 31) & ~31;
    for (int base = threadIdx.x; base < group_size; base += blockDim.x * ILP) {
        float scores[ILP] = {};
        int query_ids[ILP] = {};

        {
            int document_rows[ILP];
            bool valid[ILP];
            int document_tile = local_group % document_tiles,
                hot_count = local_group / document_tiles;
#pragma unroll
            for (int u = 0; u < ILP; ++u) {
                int i = base + u * blockDim.x;
                valid[u] = i < group_size;
                unsigned head =
                    valid[u] ? load_qid_cg(cold_heads + output_begin + i - hot_only_outputs) : 0;
                document_rows[u] = document_tile * 32 + (head & 31);
                query_ids[u] = (head >> 5) & 511;
            }
            bool uniform = __ldg(uniform_document_tiles + document_tile) != 0;
            int tile_query_begin = __ldg(tile_query_bases + document_tile);
            add_hot_prefix<ILP>(scores, document_rows, query_ids, valid, hot_document_values,
                                hot_query_values, document_hot_masks, query_mask_bases, uniform,
                                tile_query_begin, hot_feature_count, hot_count);
        }
        {
#pragma unroll
            for (int j = 0; j < D; ++j) {
#pragma unroll
                for (int u = 0; u < ILP; ++u) {
                    int i = base + u * blockDim.x;
                    if (i < group_size) {
                        unsigned word = load_word_cg(packed_terms + term_begin + j * degree_stride +
                                                     group_position + i);
                        float doc = __uint_as_float((word & 0x03ffffffu) | 0x3c000000u);
                        scores[u] = fmaf(
                            doc, load_query_last(query_values + query_ids[u] * K + (word >> 26)),
                            scores[u]);
                    }
                }
            }
        }
#pragma unroll
        for (int u = 0; u < ILP; ++u) {
            int i = base + u * blockDim.x;
            if (i < group_size) {
                output_values[output_begin + i] = scores[u];
            }
        }
    }
}

__global__ void score_runtime_degree(
    const unsigned *__restrict__ packed_terms, const float *__restrict__ query_values,
    const unsigned short *__restrict__ cold_heads, const int *__restrict__ degree_term_offsets,
    const int *__restrict__ group_offsets, const int *__restrict__ active_groups,
    float *__restrict__ output_values, int document_tiles, int hot_feature_count,
    int hot_only_outputs, int k, const float *__restrict__ hot_document_values,
    const unsigned *__restrict__ document_hot_masks, const int *__restrict__ query_mask_bases,
    const int *__restrict__ tile_query_bases,
    const unsigned char *__restrict__ uniform_document_tiles,
    const float *__restrict__ hot_query_values) {
    constexpr int ILP = 4;
    int groups_per_degree = (hot_feature_count + 1) * document_tiles, g, degree, local_group;
    g = active_groups[blockIdx.x];
    degree = g / groups_per_degree;
    local_group = g % groups_per_degree;
    int output_begin = group_offsets[g], group_size = group_offsets[g + 1] - output_begin;
    int degree_begin = group_offsets[degree * groups_per_degree],
        total = group_offsets[(degree + 1) * groups_per_degree] - degree_begin,
        term_begin = degree_term_offsets[degree], group_position = output_begin - degree_begin,
        degree_stride = (total + 31) & ~31;
    for (int base = threadIdx.x; base < group_size; base += blockDim.x * ILP) {
        float scores[ILP] = {};
        int query_ids[ILP] = {};

        {
            int document_rows[ILP];
            bool valid[ILP];
            int document_tile = local_group % document_tiles,
                hot_count = local_group / document_tiles;
#pragma unroll
            for (int u = 0; u < ILP; ++u) {
                int i = base + u * blockDim.x;
                valid[u] = i < group_size;
                unsigned head =
                    valid[u] ? load_qid_cg(cold_heads + output_begin + i - hot_only_outputs) : 0;
                document_rows[u] = document_tile * 32 + (head & 31);
                query_ids[u] = head >> 5;
            }
            bool uniform = __ldg(uniform_document_tiles + document_tile) != 0;
            int tile_query_begin = __ldg(tile_query_bases + document_tile);
            add_hot_prefix<ILP>(scores, document_rows, query_ids, valid, hot_document_values,
                                hot_query_values, document_hot_masks, query_mask_bases, uniform,
                                tile_query_begin, hot_feature_count, hot_count);
        }
        {
            for (int j = 0; j < degree; ++j) {
#pragma unroll
                for (int u = 0; u < ILP; ++u) {
                    int i = base + u * blockDim.x;
                    if (i < group_size) {
                        unsigned word = load_word_cg(packed_terms + term_begin + j * degree_stride +
                                                     group_position + i);
                        float doc = __uint_as_float((word & 0x03ffffffu) | 0x3c000000u);
                        scores[u] = fmaf(
                            doc, load_query_last(query_values + query_ids[u] * k + (word >> 26)),
                            scores[u]);
                    }
                }
            }
        }
#pragma unroll
        for (int u = 0; u < ILP; ++u) {
            int i = base + u * blockDim.x;
            if (i < group_size) {
                output_values[output_begin + i] = scores[u];
            }
        }
    }
}

template <int K, int D>
void launch_fixed_degree(cudaStream_t stream, float *output_values, const at::Tensor &groups) {
    score_fixed_degree<K, D><<<groups.numel(), plan.threads, 0, stream>>>(
        u32(plan.packed_terms), plan.query_values.data_ptr<float>(), u16(plan.cold_heads),
        plan.degree_term_offsets.data_ptr<int>(), plan.group_offsets.data_ptr<int>(),
        groups.data_ptr<int>(), output_values, plan.document_tile_count, plan.hot_feature_count,
        plan.degree_output_counts[0], plan.hot_document_values.data_ptr<float>(),
        u32(plan.document_hot_masks), plan.query_mask_bases.data_ptr<int>(),
        plan.tile_query_bases.data_ptr<int>(),
        plan.uniform_document_tiles.data_ptr<unsigned char>(),
        plan.hot_query_values.data_ptr<float>());
}

template <int K> void launch_scores(cudaStream_t caller, float *output_values) {
    for (int degree = 0; degree <= std::min(K, 8); ++degree) {
        if (plan.degree_output_counts[degree]) {
            auto groups = plan.degree_groups[degree];
            auto stream = execution_streams.workers[degree % execution_streams.workers.size()];
            switch (degree) {
            case 0:
                score_hot_only<K><<<groups.numel(), plan.threads, 0, stream>>>(
                    plan.hot_document_values.data_ptr<float>(), groups.data_ptr<int>(),
                    plan.group_offsets.data_ptr<int>(), u16(plan.hot_only_heads), output_values,
                    plan.document_tile_count, plan.hot_feature_count, u32(plan.document_hot_masks),
                    plan.query_mask_bases.data_ptr<int>(), plan.tile_query_bases.data_ptr<int>(),
                    plan.uniform_document_tiles.data_ptr<unsigned char>(),
                    plan.hot_query_values.data_ptr<float>());
                break;
#define DEGREE_CASE(D)                                                                             \
    case D:                                                                                        \
        launch_fixed_degree<K, D>(stream, output_values, groups);                                  \
        break
                DEGREE_CASE(1);
                DEGREE_CASE(2);
                DEGREE_CASE(3);
                DEGREE_CASE(4);
                DEGREE_CASE(5);
                DEGREE_CASE(6);
                DEGREE_CASE(7);
                DEGREE_CASE(8);
#undef DEGREE_CASE
            }
        }
    }
    if (plan.tail_groups.numel()) {
        auto stream = execution_streams.workers[9 % execution_streams.workers.size()];
        score_runtime_degree<<<plan.tail_groups.numel(), plan.threads, 0, stream>>>(
            u32(plan.packed_terms), plan.query_values.data_ptr<float>(), u16(plan.cold_heads),
            plan.degree_term_offsets.data_ptr<int>(), plan.group_offsets.data_ptr<int>(),
            plan.tail_groups.data_ptr<int>(), output_values, plan.document_tile_count,
            plan.hot_feature_count, plan.degree_output_counts[0], plan.features_per_document,
            plan.hot_document_values.data_ptr<float>(), u32(plan.document_hot_masks),
            plan.query_mask_bases.data_ptr<int>(), plan.tile_query_bases.data_ptr<int>(),
            plan.uniform_document_tiles.data_ptr<unsigned char>(),
            plan.hot_query_values.data_ptr<float>());
    }
}

template <class Kernel> void configure_l1(Kernel kernel) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 0));
    C10_CUDA_CHECK(cudaFuncSetCacheConfig(kernel, cudaFuncCachePreferL1));
}

template <int K> void configure_kernels() {
#define CONFIGURE_DEGREE(D) configure_l1(score_fixed_degree<K, D>)
    CONFIGURE_DEGREE(1);
    CONFIGURE_DEGREE(2);
    CONFIGURE_DEGREE(3);
    CONFIGURE_DEGREE(4);
    CONFIGURE_DEGREE(5);
    CONFIGURE_DEGREE(6);
    CONFIGURE_DEGREE(7);
    CONFIGURE_DEGREE(8);
#undef CONFIGURE_DEGREE
    configure_l1(score_hot_only<K>);
}

void configure_score_cache() {
    execution_streams.synchronize();
    c10::cuda::CUDAGuard guard(plan.documents.device());
    switch (plan.features_per_document) {
    case 2:
        configure_kernels<2>();
        break;
    case 4:
        configure_kernels<4>();
        break;
    case 8:
        configure_kernels<8>();
        break;
    case 16:
        configure_kernels<16>();
        break;
    case 32:
        configure_kernels<32>();
        break;
    case 64:
        configure_kernels<64>();
        break;
    }
    configure_l1(score_runtime_degree);
}

at::Tensor exclusive_offsets(const at::Tensor &x) {
    auto p = at::zeros({x.numel() + 1}, x.options());
    p.slice(0, 1).copy_(at::cumsum(x, 0, at::kInt));
    return p;
}

void prepare(const at::Tensor &documents, const at::Tensor &query_columns,
             const at::Tensor &hot_features) {
    execution_streams.synchronize();
    execution_streams.previous = false;
    execution_streams.have_caller = false;
    c10::cuda::CUDAGuard guard(documents.device());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    int document_count = documents.size(0),
        feature_count = documents.values().numel() / document_count,
        feature_dimension = documents.size(1), hot_feature_count = hot_features.numel();
    auto io = documents.crow_indices().options();
    auto invalid_input = at::zeros({}, io);
    int threads = feature_count == 64 ? 128 : 64;
    plan = ExecutionPlan{};
    PreparationScratch scratch;
    plan.threads = threads;
    plan.documents = documents;
    plan.query_columns = query_columns;
    plan.document_count = document_count;
    plan.features_per_document = feature_count;
    plan.hot_feature_count = hot_feature_count;
    plan.document_tile_count = (document_count + 31) / 32;
    plan.groups_per_degree = (hot_feature_count + 1) * plan.document_tile_count;
    int document_tiles = plan.document_tile_count, groups_per_degree = plan.groups_per_degree,
        actualGroups = (feature_count + 1) * groups_per_degree,
        groups = std::max(actualGroups, 9 * groups_per_degree);
    auto query_slot_map = at::full({(int64_t)feature_dimension * 512}, -1, io.dtype(at::kChar)),
         query_slot_counts = at::zeros({512}, io);
    plan.query_gather_offsets = at::full({512 * feature_count}, -1, io);
    build_query_slot_map<<<(feature_dimension + 255) / 256, 256, 0, stream>>>(
        query_columns.crow_indices().data_ptr<int>(), query_columns.col_indices().data_ptr<int>(),
        query_slot_map.data_ptr<signed char>(), plan.query_gather_offsets.data_ptr<int>(),
        query_slot_counts.data_ptr<int>(), invalid_input.data_ptr<int>(), feature_dimension,
        feature_count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto is_hot_feature = at::zeros({feature_dimension}, io.dtype(at::kByte));
    scratch.feature_query_offsets = at::full({hot_feature_count * 512}, -1, io);
    mark_hot_features<<<1, 32, 0, stream>>>(
        hot_features.data_ptr<int>(), is_hot_feature.data_ptr<unsigned char>(),
        query_columns.crow_indices().data_ptr<int>(), query_columns.col_indices().data_ptr<int>(),
        scratch.feature_query_offsets.data_ptr<int>(), hot_feature_count);
    scratch.hot_document_slots =
        at::full({(int64_t)document_count * hot_feature_count}, 255, io.dtype(at::kByte));
    plan.document_hot_masks = at::empty({document_count}, io);
    auto cold_degrees = at::empty({(int64_t)document_count * 512}, io.dtype(at::kByte)),
         group_counts = at::zeros({groups}, io), tail_sizes = at::empty({groups}, io);
    count_output_groups<<<(document_count + 7) / 8, 256, 0, stream>>>(
        documents.col_indices().data_ptr<int>(), query_slot_map.data_ptr<signed char>(),
        is_hot_feature.data_ptr<unsigned char>(), hot_features.data_ptr<int>(),
        scratch.hot_document_slots.data_ptr<unsigned char>(),
        reinterpret_cast<unsigned *>(plan.document_hot_masks.data_ptr<int>()),
        cold_degrees.data_ptr<unsigned char>(), group_counts.data_ptr<int>(), document_count,
        feature_count, hot_feature_count, document_tiles);
    plan.group_offsets = exclusive_offsets(group_counts);
    plan.output_count = plan.group_offsets[-1].item<int>();
    scratch.tail_output_start = plan.group_offsets[9 * groups_per_degree].item<int>();
    auto degree_totals = group_counts.slice(0, 0, actualGroups)
                             .reshape({feature_count + 1, groups_per_degree})
                             .sum(1)
                             .to(at::kCPU);
    int64_t tail_term_count = 0;
    for (int d = 0; d <= feature_count; ++d) {
        int64_t total = degree_totals[d].item<int64_t>();
        plan.degree_output_counts.push_back(total);
        if (d > 8) {
            tail_term_count += d * total;
        }
    }
    TORCH_CHECK(tail_term_count <= INT_MAX, "hottile tail plan exceeds int32 capacity");
    {
        int64_t term = 0;
        for (int d = 0; d <= feature_count; ++d) {
            scratch.degree_term_starts.push_back(term);
            term += d * ((plan.degree_output_counts[d] + 31) & ~int64_t(31));
        }
    }
    plan.degree_groups.resize(feature_count + 1);
    for (int d = 0; d <= feature_count; ++d) {
        if (plan.degree_output_counts[d]) {
            plan.degree_groups[d] = at::nonzero(group_counts.slice(0, d * groups_per_degree,
                                                                   (d + 1) * groups_per_degree))
                                        .flatten()
                                        .to(at::kInt)
                                        .contiguous();
        }
    }
    std::vector<at::Tensor> tail_groups;
    for (int d = 9; d <= feature_count; ++d) {
        if (plan.degree_output_counts[d]) {
            tail_groups.push_back(plan.degree_groups[d] + d * groups_per_degree);
        }
    }
    plan.tail_groups = tail_groups.empty() ? at::empty({0}, io) : at::cat(tail_groups).contiguous();
    count_tail_codes<<<(groups + 255) / 256, 256, 0, stream>>>(
        group_counts.data_ptr<int>(), tail_sizes.data_ptr<int>(), groups, groups_per_degree);
    scratch.tail_offsets = exclusive_offsets(tail_sizes);
    int code_bits = (slot_bits(feature_count)) * 2;
    auto record_sizes = at::empty({9 * groups_per_degree}, io);
    count_record_words<<<(9 * groups_per_degree + 255) / 256, 256, 0, stream>>>(
        group_counts.data_ptr<int>(), record_sizes.data_ptr<int>(), groups_per_degree, code_bits);
    scratch.record_offsets = exclusive_offsets(record_sizes);
    scratch.records = at::empty({scratch.record_offsets[-1].item<int>()}, io);
    plan.hot_only_heads =
        at::empty({plan.group_offsets[groups_per_degree].item<int>()}, io.dtype(at::kShort));
    scratch.tail_heads =
        at::empty({plan.output_count - scratch.tail_output_start}, io.dtype(at::kShort));
    scratch.tail_codes = at::empty({tail_term_count}, io.dtype(at::kShort));
    plan.coordinates = at::empty({2, (int64_t)plan.output_count}, io.dtype(at::kLong));
    auto cursor = at::zeros_like(group_counts);
    build_output_structure<<<(document_count + 7) / 8, 256, 0, stream>>>(
        documents.col_indices().data_ptr<int>(), query_slot_map.data_ptr<signed char>(),
        is_hot_feature.data_ptr<unsigned char>(), cold_degrees.data_ptr<unsigned char>(),
        reinterpret_cast<unsigned *>(plan.document_hot_masks.data_ptr<int>()),
        group_counts.data_ptr<int>(), plan.group_offsets.data_ptr<int>(),
        scratch.record_offsets.data_ptr<int>(), scratch.tail_offsets.data_ptr<int>(),
        cursor.data_ptr<int>(), reinterpret_cast<unsigned *>(scratch.records.data_ptr<int>()),
        reinterpret_cast<unsigned short *>(plan.hot_only_heads.data_ptr<int16_t>()),
        reinterpret_cast<unsigned short *>(scratch.tail_heads.data_ptr<int16_t>()),
        reinterpret_cast<unsigned short *>(scratch.tail_codes.data_ptr<int16_t>()),
        plan.coordinates.data_ptr<int64_t>(), document_count, feature_count, plan.output_count,
        scratch.tail_output_start, code_bits, hot_feature_count, document_tiles);
    plan.query_values = at::empty({512 * feature_count}, documents.values().options());
    plan.hot_document_values =
        at::empty({(int64_t)document_count * hot_feature_count}, documents.values().options());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    plan.uniform_document_tiles = at::empty({plan.document_tile_count}, io.dtype(at::kByte));
    find_uniform_document_tiles<<<(plan.document_tile_count + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<unsigned *>(plan.document_hot_masks.data_ptr<int>()),
        plan.uniform_document_tiles.data_ptr<unsigned char>(), document_count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int masks = 1 << hot_feature_count, total = 0;
    std::vector<int> bases(masks);
    for (int mask = 0; mask < masks; ++mask) {
        bases[mask] = total;
        int hc = __builtin_popcount(unsigned(mask));
        int P = hc == 0 ? 0 : hc <= 1 ? 1 : hc <= 2 ? 2 : hc <= 4 ? 4 : 8;
        total += 512 * P;
    }
    plan.query_mask_bases = at::tensor(bases, io.device(at::kCPU)).to(documents.device());
    plan.hot_query_gather_offsets = at::empty({total}, io);
    plan.hot_query_values = at::empty({total}, documents.values().options());
    plan.tile_query_bases = at::empty({plan.document_tile_count}, io);
    build_hot_query_gather_offsets<<<masks, 256, 0, stream>>>(
        scratch.feature_query_offsets.data_ptr<int>(), plan.query_mask_bases.data_ptr<int>(),
        plan.hot_query_gather_offsets.data_ptr<int>());
    build_tile_query_bases<<<(plan.document_tile_count + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<unsigned *>(plan.document_hot_masks.data_ptr<int>()),
        plan.query_mask_bases.data_ptr<int>(), plan.tile_query_bases.data_ptr<int>(),
        document_count);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    std::vector<int> operandBases(scratch.degree_term_starts.begin(),
                                  scratch.degree_term_starts.end());
    plan.degree_term_offsets = at::tensor(operandBases, io.device(at::kCPU)).to(documents.device());
    int64_t terms = scratch.degree_term_starts.back() +
                    feature_count * ((plan.degree_output_counts.back() + 31) & ~int64_t(31));
    TORCH_CHECK(terms <= INT_MAX, "lossless staged word plan exceeds int32 range");
    plan.packed_terms = at::empty({terms}, io);
    plan.cold_heads =
        at::empty({plan.output_count - plan.degree_output_counts[0]}, io.dtype(at::kShort));

    copy_document_operands(scratch, stream);
    execution_streams.device = documents.get_device();
    execution_streams.last_caller = stream;
    execution_streams.have_caller = true;
}

at::Tensor compute_scores(const at::Tensor &documents, const at::Tensor &query_columns) {
    c10::cuda::CUDAGuard guard(documents.device());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();

    {
        execution_streams.ensure(documents.get_device());
        // Finish the previous call before overwriting any shared numerical staging.
        if (execution_streams.previous) {
            for (auto event : execution_streams.completion) {
                C10_CUDA_CHECK(cudaStreamWaitEvent(stream, event, 0));
            }
        } else if (execution_streams.have_caller && execution_streams.last_caller != stream) {
            C10_CUDA_CHECK(cudaStreamSynchronize(execution_streams.last_caller));
        }
    }
    auto values = at::empty({plan.output_count}, documents.values().options());
    gather_query_values<<<(plan.query_gather_offsets.numel() + 255) / 256, 256, 0, stream>>>(
        query_columns.values().data_ptr<float>(), plan.query_gather_offsets.data_ptr<int>(),
        plan.query_values.data_ptr<float>(), plan.query_gather_offsets.numel());
    gather_query_values<<<(plan.hot_query_gather_offsets.numel() + 255) / 256, 256, 0, stream>>>(
        query_columns.values().data_ptr<float>(), plan.hot_query_gather_offsets.data_ptr<int>(),
        plan.hot_query_values.data_ptr<float>(), plan.hot_query_gather_offsets.numel());
    {
        C10_CUDA_CHECK(cudaEventRecord(execution_streams.inputs_ready, stream));
        for (auto worker : execution_streams.workers) {
            C10_CUDA_CHECK(cudaStreamWaitEvent(worker, execution_streams.inputs_ready, 0));
        }
    }
    switch (plan.features_per_document) {
    case 2:
        launch_scores<2>(stream, values.data_ptr<float>());
        break;
    case 4:
        launch_scores<4>(stream, values.data_ptr<float>());
        break;
    case 8:
        launch_scores<8>(stream, values.data_ptr<float>());
        break;
    case 16:
        launch_scores<16>(stream, values.data_ptr<float>());
        break;
    case 32:
        launch_scores<32>(stream, values.data_ptr<float>());
        break;
    case 64:
        launch_scores<64>(stream, values.data_ptr<float>());
        break;
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    {
        for (size_t i = 0; i < execution_streams.workers.size(); ++i) {
            C10_CUDA_CHECK(
                cudaEventRecord(execution_streams.completion[i], execution_streams.workers[i]));
            C10_CUDA_CHECK(cudaStreamWaitEvent(stream, execution_streams.completion[i], 0));
        }
        execution_streams.previous = true;
    }
    auto result =
        at::sparse_coo_tensor(plan.coordinates, values, {(int64_t)plan.document_count, 512},
                              documents.options().layout(at::kSparse));
    execution_streams.device = documents.get_device();
    execution_streams.last_caller = stream;
    execution_streams.have_caller = true;
    return result;
}

__global__ void count_document_frequency(const int *features, int *frequency, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        atomicAdd(frequency + features[i], 1);
    }
}

__global__ void document_hot_masks_for_order(const int *features, const int *hot_features,
                                             int *masks, int document_count, int feature_count,
                                             int hot_count) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= document_count) {
        return;
    }
    int mask = 0;
    for (int rank = 0; rank < hot_count; ++rank) {
        for (int j = 0; j < feature_count; ++j) {
            if (features[(int64_t)row * feature_count + j] == hot_features[rank]) {
                mask |= 1 << rank;
            }
        }
    }
    masks[row] = mask;
}

struct TimingMetadata {
    cudaEvent_t total_start = nullptr, prepare_end = nullptr, score_start = nullptr,
                score_end = nullptr;
    int device = -1;
    bool valid = false, has_end = false;
    int64_t calls = 0, plan_builds = 0;
    bool last_rebuilt = false;

    void close() noexcept {
        if (device < 0) {
            return;
        }
        int previous = -1;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        if (has_end) {
            cudaEventSynchronize(score_end);
        }
        for (auto event : {total_start, prepare_end, score_start, score_end}) {
            if (event) {
                cudaEventDestroy(event);
            }
        }
        total_start = prepare_end = score_start = score_end = nullptr;
        device = -1;
        valid = has_end = false;
        if (previous >= 0) {
            cudaSetDevice(previous);
        }
    }

    void ensure(int target) {
        if (device == target) {
            return;
        }
        close();
        device = target;
        for (auto event : {&total_start, &prepare_end, &score_start, &score_end}) {
            C10_CUDA_CHECK(cudaEventCreate(event));
        }
    }

    ~TimingMetadata() {
        close();
    }
} timing;

// These checks precede any indexing histogram and allow ordinary ATen mm to
// handle inputs outside the optimized format, including signed document values.
bool optimized_input_domain(const at::Tensor &documents, const at::Tensor &query_columns,
                            cudaStream_t stream) {
    auto invalid = at::zeros({}, documents.crow_indices().options());
    int document_count = documents.size(0),
        feature_count = documents.values().numel() / document_count;
    int feature_dimension = documents.size(1);
    validate_csr<<<(document_count + 255) / 256, 256, 0, stream>>>(
        documents.crow_indices().data_ptr<int>(), documents.col_indices().data_ptr<int>(),
        document_count, feature_dimension, documents.values().numel(), feature_count,
        invalid.data_ptr<int>());
    validate_csr<<<(feature_dimension + 255) / 256, 256, 0, stream>>>(
        query_columns.crow_indices().data_ptr<int>(), query_columns.col_indices().data_ptr<int>(),
        feature_dimension, 512, query_columns.values().numel(), -1, invalid.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (invalid.item<int>()) {
        return false;
    }
    auto query_counts = at::zeros({512}, documents.crow_indices().options());
    if (query_columns.col_indices().numel()) {
        count_document_frequency<<<(query_columns.col_indices().numel() + 255) / 256, 256, 0,
                                   stream>>>(query_columns.col_indices().data_ptr<int>(),
                                             query_counts.data_ptr<int>(),
                                             query_columns.col_indices().numel());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (query_counts.max().item<int>() > feature_count) {
        return false;
    }
    validate_lossless_document_values<<<(documents.values().numel() + 255) / 256, 256, 0, stream>>>(
        documents.values().data_ptr<float>(), documents.values().numel(), invalid.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return invalid.item<int>() == 0;
}

void prepare_fresh_inputs(const at::Tensor &documents, const at::Tensor &query_columns,
                          cudaStream_t stream) {
    int document_count = documents.size(0), feature_dimension = documents.size(1);
    int feature_count = documents.values().numel() / document_count,
        hot_count = feature_count == 64 ? 8 : 4;
    auto indices_options = documents.crow_indices().options();
    auto frequency = at::zeros({feature_dimension}, indices_options);
    count_document_frequency<<<(documents.col_indices().numel() + 255) / 256, 256, 0, stream>>>(
        documents.col_indices().data_ptr<int>(), frequency.data_ptr<int>(),
        documents.col_indices().numel());
    auto query_frequency = query_columns.crow_indices().slice(0, 1) -
                           query_columns.crow_indices().slice(0, 0, feature_dimension);
    auto work = frequency.to(at::kLong) * query_frequency.to(at::kLong);
    auto hot_features = std::get<1>(at::topk(work, hot_count)).to(at::kInt);
    auto masks = at::empty({document_count}, indices_options);
    document_hot_masks_for_order<<<(document_count + 255) / 256, 256, 0, stream>>>(
        documents.col_indices().data_ptr<int>(), hot_features.data_ptr<int>(),
        masks.data_ptr<int>(), document_count, feature_count, hot_count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto order = at::argsort(masks, true, 0, false);
    auto ordered_features = documents.col_indices()
                                .reshape({document_count, feature_count})
                                .index_select(0, order)
                                .reshape({-1});
    auto ordered_values = documents.values()
                              .reshape({document_count, feature_count})
                              .index_select(0, order)
                              .reshape({-1});
    auto ordered_documents =
        at::sparse_csr_tensor(documents.crow_indices(), ordered_features, ordered_values,
                              documents.sizes(), documents.options());
    prepare(ordered_documents, query_columns, hot_features);
    auto rows = plan.coordinates.select(0, 0);
    rows.copy_(order.index_select(0, rows));
    configure_score_cache();
}

at::Tensor sparse_mm(const at::Tensor &documents, const at::Tensor &query_columns) {
    ++timing.calls;
    timing.valid = false;
    timing.last_rebuilt = false;
    if (!highk_sparse_mm::compatible(documents, query_columns)) {
        return at::mm(documents, query_columns);
    }
    c10::cuda::CUDAGuard guard(documents.device());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    timing.ensure(documents.get_device());
    C10_CUDA_CHECK(cudaEventRecord(timing.total_start, stream));
    TORCH_CHECK(highk_sparse_mm::validate(documents, query_columns, stream),
                "Expected canonical CSR with a fixed positive K per document.");
    int64_t k = documents.values().numel() / documents.size(0);
    bool packed = inputs_compatible(documents, query_columns) &&
                  documents.size(1) >= (k == 64 ? 8 : 4) &&
                  optimized_input_domain(documents, query_columns, stream);
    if (packed) {
        // Packed preparation stores one record per structural multiplication.
        // Keep all offsets representable before allocating those records.
        auto frequency = at::zeros({documents.size(1)}, documents.crow_indices().options());
        count_document_frequency<<<(documents.col_indices().numel() + 255) / 256, 256, 0, stream>>>(
            documents.col_indices().data_ptr<int>(), frequency.data_ptr<int>(),
            documents.col_indices().numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        auto query_frequency = query_columns.crow_indices().slice(0, 1) -
                               query_columns.crow_indices().slice(0, 0, documents.size(1));
        int64_t products =
            (frequency.to(at::kLong) * query_frequency.to(at::kLong)).sum().item<int64_t>();
        packed = products + 32 * k * (k + 1) / 2 <= INT_MAX;
    }
    at::Tensor dense_queries;
    if (packed) {
        prepare_fresh_inputs(documents, query_columns, stream);
    } else {
        plan = ExecutionPlan{};
        dense_queries = highk_sparse_mm::prepare(documents, query_columns, stream);
    }
    ++timing.plan_builds;
    timing.last_rebuilt = true;
    C10_CUDA_CHECK(cudaEventRecord(timing.prepare_end, stream));
    C10_CUDA_CHECK(cudaEventRecord(timing.score_start, stream));
    auto result = packed ? compute_scores(plan.documents, plan.query_columns)
                         : highk_sparse_mm::compute(documents, dense_queries, stream);
    C10_CUDA_CHECK(cudaEventRecord(timing.score_end, stream));
    timing.has_end = true;
    timing.valid = true;
    return result;
}

std::vector<double> last_timing() {
    if (!timing.valid) {
        return {-1., -1., -1.};
    }
    c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, timing.device));
    C10_CUDA_CHECK(cudaEventSynchronize(timing.score_end));
    float prepare_ms = 0, score_ms = 0, total_ms = 0;
    C10_CUDA_CHECK(cudaEventElapsedTime(&prepare_ms, timing.total_start, timing.prepare_end));
    C10_CUDA_CHECK(cudaEventElapsedTime(&score_ms, timing.score_start, timing.score_end));
    C10_CUDA_CHECK(cudaEventElapsedTime(&total_ms, timing.total_start, timing.score_end));
    return {prepare_ms, score_ms, total_ms};
}

} // namespace

TORCH_LIBRARY_IMPL(aten, SparseCsrCUDA, m) {
    m.impl("_sparse_mm", TORCH_FN(sparse_mm));
}

TORCH_LIBRARY_IMPL(aten, AutogradCUDA, m) {
    m.impl("_sparse_mm", TORCH_FN(sparse_mm));
}

TORCH_LIBRARY(csr_mm_diagnostics, m) {
    m.def("last_timing() -> float[]", last_timing);
    m.def("stats() -> int[]", []() {
        return std::vector<int64_t>{timing.calls, timing.plan_builds, timing.last_rebuilt};
    });
}
