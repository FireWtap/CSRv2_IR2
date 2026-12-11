"""Shared postings and complete nonzero query packing."""

import numpy as np
import pytest
import torch
from scipy import sparse
from csrv2_repro.performance import gpu_inverted


def documents():
    """Include empty rows/columns, signed weights and uneven posting lengths."""
    return sparse.csr_matrix(
        np.array(
            [
                [0, 2, 0, 1, 0],
                [0, 0, 0, 0, 0],
                [0, -3, 0, 4, 0],
                [0, 0, 0, 5, 0],
                [0, 2, 0, 1, 0],
            ],
            dtype=np.float32,
        )
    )


def test_csr_conversion_and_dense_corpus_rejection():
    """The tensor adapter remains sparse, and dense-corpus convenience paths are forbidden."""
    dense = torch.from_numpy(documents().toarray())
    index = gpu_inverted.build_index(dense.to_sparse_csr())
    np.testing.assert_array_equal(reconstruct(index), dense.numpy())
    with pytest.raises(ValueError, match="CSR"):
        gpu_inverted.build_index(dense)
    matrix = documents()
    matrix.data[0] = np.nan
    with pytest.raises(ValueError):
        gpu_inverted.build_index(matrix)


def test_query_packing_keeps_all_entries_and_zero_queries():
    """Variable rows, signed weights and >64 active dimensions are never truncated."""
    dense = torch.zeros((3, 137))
    dense[1, ::2] = 0.5
    dense[2, 7] = -2
    packed = gpu_inverted.prepare_queries(dense)
    assert packed.ids.shape == (3, 69)
    restored = torch.zeros_like(dense)
    for row in range(3):
        mask = packed.ids[row] >= 0
        restored[row, packed.ids[row, mask].long()] = packed.weights[row, mask]
    torch.testing.assert_close(restored, dense, atol=0, rtol=0)
    zero = gpu_inverted.prepare_queries(dense[:1])
    assert zero.ids.tolist() == [[-1]] and zero.weights.tolist() == [[0]]


def reconstruct(index):
    """Independently interpret the index as CSC for comparison with original rows."""
    return sparse.csc_matrix(
        (index.weights.numpy(), index.ids.numpy(), index.offsets.numpy()), shape=index.shape
    ).toarray()
