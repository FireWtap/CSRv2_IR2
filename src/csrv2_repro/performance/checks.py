"""Independent score and ranking checks, kept outside performance timers."""

from __future__ import annotations
import torch
from .scoring import csr32


def native_search_fixtures(method: str, selector: str, device: torch.device) -> list[dict]:
    """Check exact native search with zero queries, tied scores and partial corpus blocks."""
    from . import measurement, scoring

    generator = torch.Generator(device=device).manual_seed(42)
    documents = torch.randint(0, 4, (41, 13), generator=generator, device=device).float()
    documents[torch.rand(documents.shape, generator=generator, device=device) < 0.8] = 0
    documents[8:24] = documents[1].clone()
    documents[:, -1] = 0
    queries = torch.randint(0, 3, (17, 13), generator=generator, device=device).float()
    queries[0] = 0
    queries[1] = 0
    queries[1, -1] = 1  # A nonzero query can still have no matching document.
    reference = queries @ documents.T
    expected = reference.topk(10, dim=1).values.T
    results = []
    for size in (11, 41):
        blocks = [csr32(documents[start : start + size]) for start in range(0, 41, size)]
        best, ids = measurement.execute(
            scoring.prepare_blocks(blocks, method), queries, method, selector, 10, "search"
        )
        torch.testing.assert_close(best, expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(reference.gather(1, ids.T).T, expected, atol=2e-5, rtol=2e-5)
        if (ids.sort(dim=0).values.diff(dim=0) == 0).any():
            raise AssertionError("Duplicate top10 document IDs")
        results.append(dict(passed=True, documents=41, queries=17, block_size=size))
    return results


def selected_scores(scores: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Read selected document rows without densifying the full COO score matrix."""
    if scores.layout == torch.strided:
        return scores[ids]
    if scores.layout != torch.sparse_coo:
        scores = scores.to_sparse_coo()
    # The author returns uncoalesced COO [N, 512], with original document IDs.
    lookup = torch.full((scores.shape[0],), -1, dtype=torch.long, device=ids.device)
    lookup[ids] = torch.arange(len(ids), device=ids.device)
    result = scores.new_zeros((len(ids), scores.shape[1]), layout=torch.strided)
    indices, values = scores._indices(), scores._values()
    for start in range(0, values.numel(), 2_000_000):
        columns = indices[:, start : start + 2_000_000]
        rows = lookup[columns[0]]
        keep = rows >= 0
        result.index_put_(
            (rows[keep], columns[1, keep]), values[start : start + 2_000_000][keep], accumulate=True
        )
    return result


def check_scores(scores: torch.Tensor, documents: torch.Tensor, batch: torch.Tensor) -> dict:
    """Compare up to 64 original document rows at all 512 queries against dense dots."""
    ids = torch.linspace(
        0, documents.shape[0] - 1, min(64, documents.shape[0]), device=batch.device
    ).long()
    if documents.layout == torch.strided:
        selected = documents[ids]
    else:
        # Only selected CSR rows become dense; native SAE rows may contain fewer than k entries.
        pointers = documents.crow_indices()
        counts = pointers[ids + 1] - pointers[ids]
        selected = batch.new_zeros((len(ids), documents.shape[1]))
        if documents.values().numel():
            offsets = torch.arange(int(counts.max()), device=batch.device)
            positions = (pointers[ids, None] + offsets).clamp_max(documents.values().numel() - 1)
            values = documents.values()[positions].masked_fill(offsets >= counts[:, None], 0)
            selected.scatter_add_(1, documents.col_indices()[positions].long(), values)
    expected = selected @ batch.T
    actual = selected_scores(scores, ids)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    return dict(
        documents=len(ids),
        queries=len(batch),
        atol=2e-5,
        rtol=2e-5,
        max_absolute_error=float((actual - expected).abs().max().item()),
    )


def author_fixtures(backend, widths=(2, 4, 8, 16, 32, 64)) -> list[dict]:
    """Check each specialized width, partial tiles, changed queries, and fallback/zero cases."""
    checks = []
    generator = torch.Generator(device="cuda").manual_seed(42)
    for k in widths:
        documents = torch.zeros((65, 128), device="cuda")
        queries = torch.zeros((512, 128), device="cuda")
        for matrix in (documents, queries):
            columns = torch.rand(matrix.shape, device="cuda", generator=generator).argsort(1)[:, :k]
            matrix.scatter_(
                1,
                columns,
                0.01 + 0.02 * torch.rand(columns.shape, device="cuda", generator=generator),
            )
        for variant in ("packed", "changed_queries", "zero_queries", "fallback"):
            d = documents.clone()
            q = queries.roll(1, 1) if variant == "changed_queries" else queries
            if variant == "zero_queries":
                q = torch.zeros_like(queries)
            if variant == "fallback":
                nonzero = d[0].nonzero()[0, 0]
                d[0, nonzero] = 0.001  # Outside the lossless packing domain.
            scores = torch.sparse.mm(csr32(d), csr32(q.T))
            phases = backend.last_timing()
            torch.testing.assert_close(scores.to_dense(), d @ q.T, atol=2e-5, rtol=2e-5)
            expected_layout = torch.strided if variant == "fallback" else torch.sparse_coo
            if scores.layout != expected_layout:
                raise AssertionError(f"Fixture {k}/{variant} selected {scores.layout}")
            checks.append(dict(k=k, variant=variant, layout=str(scores.layout), **phases))
            del scores
    return checks
