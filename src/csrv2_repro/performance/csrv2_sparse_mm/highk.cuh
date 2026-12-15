#pragma once

// Uses the including backend's thin ATen/CUDA headers. No document copies,
// products, or scores are prepared; only the current query coefficients expand.
namespace highk_sparse_mm {

template <class T> struct IndexType {
    using type = T;
};

template <class Function>
inline void with_index_types(const at::Tensor &matrix, Function function) {
    if (matrix.crow_indices().scalar_type() == at::kInt) {
        if (matrix.col_indices().scalar_type() == at::kInt) {
            function(IndexType<int>{}, IndexType<int>{});
        } else {
            function(IndexType<int>{}, IndexType<int64_t>{});
        }
    } else if (matrix.col_indices().scalar_type() == at::kInt) {
        function(IndexType<int64_t>{}, IndexType<int>{});
    } else {
        function(IndexType<int64_t>{}, IndexType<int64_t>{});
    }
}

inline bool compatible(const at::Tensor &documents, const at::Tensor &queries) {
    if (documents.layout() != at::kSparseCsr || queries.layout() != at::kSparseCsr ||
        documents.dim() != 2 || queries.dim() != 2 || !documents.is_cuda() || !queries.is_cuda() ||
        documents.device() != queries.device() || documents.requires_grad() ||
        queries.requires_grad() || documents.scalar_type() != at::kFloat ||
        queries.scalar_type() != at::kFloat || documents.size(0) <= 0 ||
        documents.size(0) > INT_MAX || documents.size(1) <= 0 || documents.size(1) > INT_MAX ||
        documents.size(1) != queries.size(0) || queries.size(1) != 512 ||
        documents.values().numel() == 0 || documents.values().numel() % documents.size(0)) {
        return false;
    }
    for (const auto &matrix : {documents, queries}) {
        auto rows = matrix.crow_indices(), columns = matrix.col_indices(), values = matrix.values();
        if (rows.numel() != matrix.size(0) + 1 || columns.numel() != values.numel() ||
            values.dim() != 1 || !values.is_contiguous() ||
            (rows.scalar_type() == at::kInt && values.numel() > INT_MAX)) {
            return false;
        }
        for (const auto &indices : {rows, columns}) {
            if ((indices.scalar_type() != at::kInt && indices.scalar_type() != at::kLong) ||
                indices.dim() != 1 || !indices.is_contiguous()) {
                return false;
            }
        }
    }
    return true;
}

template <class RowIndex, class ColumnIndex>
__global__ void validate_csr_indices(const RowIndex *offsets, const ColumnIndex *columns,
                                     int64_t rows, int64_t width, int64_t nnz, int64_t fixed_k,
                                     int *invalid) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row == 0 && ((int64_t)offsets[0] != 0 || (int64_t)offsets[rows] != nnz)) {
        atomicExch(invalid, 1);
    }
    if (row >= rows) {
        return;
    }
    int64_t begin = offsets[row], end = offsets[row + 1];
    if (begin < 0 || end < begin || end > nnz || (fixed_k >= 0 && end - begin != fixed_k)) {
        atomicExch(invalid, 1);
        return;
    }
    int64_t previous = -1;
    for (int64_t entry = begin; entry < end; ++entry) {
        int64_t column = columns[entry];
        if (column < 0 || column >= width || column <= previous) {
            atomicExch(invalid, 1);
        }
        previous = column;
    }
}

inline bool validate(const at::Tensor &documents, const at::Tensor &queries, cudaStream_t stream) {
    if (!compatible(documents, queries)) {
        return false;
    }
    auto invalid = at::zeros({}, documents.values().options().dtype(at::kInt));
    int64_t k = documents.values().numel() / documents.size(0);
    for (const auto &matrix : {documents, queries}) {
        with_index_types(matrix, [&](auto row_type, auto column_type) {
            using Row = typename decltype(row_type)::type;
            using Column = typename decltype(column_type)::type;
            validate_csr_indices<Row, Column><<<(matrix.size(0) + 255) / 256, 256, 0, stream>>>(
                matrix.crow_indices().data_ptr<Row>(), matrix.col_indices().data_ptr<Column>(),
                matrix.size(0), matrix.size(1), matrix.values().numel(),
                matrix.is_same(documents) ? k : -1, invalid.data_ptr<int>());
        });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return invalid.item<int>() == 0;
}

template <class RowIndex, class ColumnIndex>
__global__ void scatter_query_coefficients(const RowIndex *offsets, const ColumnIndex *columns,
                                           const float *values, float *dense_queries) {
    int64_t feature = blockIdx.x;
    for (int64_t entry = (int64_t)offsets[feature] + threadIdx.x;
         entry < (int64_t)offsets[feature + 1]; entry += blockDim.x) {
        dense_queries[feature * 512 + (int64_t)columns[entry]] = values[entry];
    }
}

inline at::Tensor prepare(const at::Tensor &documents, const at::Tensor &queries,
                          cudaStream_t stream) {
    auto dense_queries = at::zeros({documents.size(1), 512}, queries.values().options());
    with_index_types(queries, [&](auto row_type, auto column_type) {
        using Row = typename decltype(row_type)::type;
        using Column = typename decltype(column_type)::type;
        scatter_query_coefficients<Row, Column><<<queries.size(0), 256, 0, stream>>>(
            queries.crow_indices().data_ptr<Row>(), queries.col_indices().data_ptr<Column>(),
            queries.values().data_ptr<float>(), dense_queries.data_ptr<float>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dense_queries;
}

template <class RowIndex, class ColumnIndex>
__global__ void score_dense_queries(const RowIndex *document_offsets,
                                    const ColumnIndex *document_features,
                                    const float *document_values, const float *dense_queries,
                                    float *output, int64_t document_count) {
    int64_t row = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= document_count) {
        return;
    }
    int query = blockIdx.y * 128 + (threadIdx.x & 31) * 4;
    float4 score = make_float4(0.f, 0.f, 0.f, 0.f);
    int64_t end = document_offsets[row + 1];
    for (int64_t entry = document_offsets[row]; entry < end; ++entry) {
        int64_t feature = document_features[entry];
        float value = __ldg(document_values + entry);
        float4 q = __ldg(reinterpret_cast<const float4 *>(dense_queries + feature * 512 + query));
        score.x = fmaf(value, q.x, score.x);
        score.y = fmaf(value, q.y, score.y);
        score.z = fmaf(value, q.z, score.z);
        score.w = fmaf(value, q.w, score.w);
    }
    *reinterpret_cast<float4 *>(output + row * 512 + query) = score;
}

inline at::Tensor compute(const at::Tensor &documents, const at::Tensor &dense_queries,
                          cudaStream_t stream) {
    auto output = at::empty({documents.size(0), 512}, documents.values().options());
    dim3 grid((documents.size(0) + 3) / 4, 4);
    with_index_types(documents, [&](auto row_type, auto column_type) {
        using Row = typename decltype(row_type)::type;
        using Column = typename decltype(column_type)::type;
        score_dense_queries<Row, Column><<<grid, 128, 0, stream>>>(
            documents.crow_indices().data_ptr<Row>(), documents.col_indices().data_ptr<Column>(),
            documents.values().data_ptr<float>(), dense_queries.data_ptr<float>(),
            output.data_ptr<float>(), documents.size(0));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

} // namespace highk_sparse_mm
