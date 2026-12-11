"""Exact top-10 for dense and nonnegative sparse query-by-document scores."""

from __future__ import annotations
import torch


def select(
    scores: torch.Tensor, top_n: int, method: str, document_major: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select [top_n,B] scores/IDs, charging sparse conversion to this operation."""
    if scores.layout == torch.strided:
        if document_major:
            if method == "contiguous_topk":
                # [C,B] -> contiguous [B,C]; the copy belongs to selection timing.
                best, ids = scores.T.contiguous().topk(min(top_n, scores.shape[0]), dim=1)
                return best.T, ids.T
            return scores.topk(min(top_n, scores.shape[0]), dim=0)
        best, ids = scores.topk(min(top_n, scores.shape[1]), dim=1)
        return best.T, ids.T
    if document_major and method == "dense_topk":
        return scores.to_dense().topk(min(top_n, scores.shape[0]), dim=0)
    if document_major:
        scores = scores.transpose(0, 1)
    if method == "dense_topk":
        return dense_score_topk(scores, top_n)
    if method == "padded_row":
        # Author output is uncoalesced COO; native SpGEMM returns CSR.
        if scores.layout == torch.sparse_coo:
            scores = scores.coalesce().to_sparse_csr()
        return padded_row_topk(scores, top_n)
    raise ValueError(f"Unknown selector: {method}")


def merge(
    scores: list[torch.Tensor],
    ids: list[torch.Tensor],
    top_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge per-block [up to top_n,B] candidates with already-global document IDs."""
    if len(scores) == 1:
        return scores[0], ids[0]
    candidates = torch.cat(scores, dim=0)
    best, positions = candidates.topk(min(top_n, len(candidates)), dim=0)
    return best, torch.cat(ids, dim=0).gather(0, positions)


def fill_zero_scores(
    scores: torch.Tensor, ids: torch.Tensor, positive: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Complete each row's top-k with distinct zero-score document IDs."""
    query_count, width = scores.shape
    ranks = torch.arange(width, device=scores.device)
    selected_scores = scores.masked_fill(~positive, -torch.inf)

    # If fewer than width positives exist, they are all selected. The first
    # width document IDs therefore contain enough zero-score fillers.
    overlaps = (ranks == ids[:, :, None]) & positive[:, :, None]
    zeros = scores.new_zeros((query_count, width)).masked_fill(overlaps.any(dim=1), -torch.inf)
    candidates = torch.cat((selected_scores, zeros), dim=1)
    best, indices = candidates.topk(width, dim=1)
    candidate_ids = torch.cat((ids, ranks.expand(query_count, -1)), dim=1)
    return best.T, candidate_ids.gather(1, indices).T


def dense_score_topk(scores: torch.Tensor, top_n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank CSR scores after materializing the complete [queries, documents] matrix."""
    best, ids = scores.to_dense().topk(min(top_n, scores.shape[1]), dim=1)
    return best.T, ids.T


def padded_row_topk(scores: torch.Tensor, top_n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather stored scores by row, pad to the longest row, and rank in one call."""
    query_count, documents = scores.shape
    width = min(top_n, documents)
    values = scores.values()
    pointers = scores.crow_indices()
    counts = pointers.diff()
    if values.numel() == 0:
        return values.new_zeros((width, query_count)), torch.arange(width, device=scores.device)[
            :, None
        ].expand(-1, query_count)

    # This scalar read and all padding work are part of the measured selector.
    offsets = torch.arange(max(width, int(counts.max().item())), device=scores.device)
    positions = pointers[:-1, None] + offsets
    valid = offsets < counts[:, None]
    positions = positions.clamp_max(values.numel() - 1)
    padded = values[positions].masked_fill(~valid, -torch.inf)
    best, slots = padded.topk(width, dim=1)
    ids = scores.col_indices()[positions.gather(1, slots)]
    return fill_zero_scores(best, ids, best > 0)
