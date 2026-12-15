import numpy as np
import pytest
import torch

from csrv2_repro.common import load_config
from csrv2_repro.e13_data import (
    CONFIG,
    METHODS,
    extract,
    partition,
    split_indices,
    task_for,
    text_index,
    read,
    write,
)
from csrv2_repro.e13_train import Supervision, make_model, objective
from csrv2_repro.e13_evaluate import Lookup, project, score

CFG = load_config(CONFIG)


def test_native():
    a = (
        {
            "train": [("same", 0), ("valid", 1), ("ok", 2)],
            "validation": [("valid", 0)],
            "test": [("no", 1)],
        },
        {},
    )
    b = ({"test": [(" Same ", 2)]}, {})
    one, two = list(partition({"one": a, "two": b}, "classification", 42))
    assert one[2] == ([2], [("ok", 2)]) and two[2] == ([], [])
    assert two[1]["policy"] == "evaluation_only"


def test_repeated_pairs():
    rows = extract(
        [{"sentence1": ["q", "q", "r"], "sentence2": ["d", "e", "f"], "labels": [1, 0, 1]}],
        "pair_classification",
    )
    assert len(rows) == 3
    keys = ["q", "q", "r", "t", "z", "w"]
    a, b = split_indices(keys, 42)
    assert (0 in b) == (1 in b)
    assert not set(a) & set(b)
    assert (a, b) == split_indices(keys, 42)


def test_title_group():
    def ds(suffix):
        return {"test": [(str(i) + suffix, "label") for i in range(120)]}, {}

    parts = list(
        partition(
            {"BiorxivClusteringS2S.v2": ds(""), "BiorxivClusteringP2P.v2": ds(" longer")},
            "clustering",
            42,
        )
    )
    assert parts[0][3][0] == parts[1][3][0] and len(parts[0][3][0]) == 24


def test_rerank():
    rows = [("q", ["p", "e"], ["n", "d"]), ("t", ["b"], ["c"])]
    test = [("t", ["e"], ["d"])]
    (result,) = partition({"a": ({"train": rows, "test": test}, {})}, "reranking", 42)
    assert result[2][1] == [("q", ["p"], ["n"])]
    texts, idx = text_index([("q", ["q"], ["q"])], "reranking")
    assert len(texts) == 2 and idx == [(0, [1], [1])]


def test_hash(tmp_path):
    p = tmp_path / "source"
    h = write(p, {"a": "b"})
    p.write_text("{}")
    with pytest.raises(ValueError):
        read(p, h)


def test_namespaces():
    pool = Supervision()
    rows = [(0, 0), (1, 0), (2, 1), (3, 1)]
    for name, start in [("a", 0), ("b", 4)]:
        pool.add(name, "classification", rows, start, 3)
    assert pool.mask([0], [1, 2, 4, 5]).tolist() == [[True, False, False, False]]
    for q, d in pool.batches(False, CFG, 0):
        assert len(set(q // 4)) == 1 and (q[0] // 4 == d // 4).all()


@pytest.mark.parametrize("method", METHODS)
def test_step(method):
    pool = Supervision()
    pool.add("s", "sts", [(0, 1, 3), (0, 2, 4), (1, 3, 1), (4, 5, 5)], 0, 3)
    assert pool.mask([0, 1], [0, 1, 2, 3]).tolist() == [
        [False, True, True, False],
        [True, False, False, False],
    ]
    cfg = dict(CFG, width=16, latent=32, csr_initial_k=8, csr_aux_k=4, budgets=[2, 4, 16])
    model = make_model(cfg, method)
    x = torch.randn(6, 16)
    batch = next(pool.batches(method == "csrv2_linear", cfg, 0))
    loss = objective(model, method, cfg, pool, x, batch, 0, 30)["total"]
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    y = project(model, method, x.numpy(), 2)
    assert (np.count_nonzero(y, axis=1) <= 2).all()


@pytest.mark.parametrize("family", list(CFG["tasks"]))
def test_pinned_score(family):
    name = CFG["tasks"][family][0]
    task = task_for(name, CFG)
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    if family == "classification":
        task.n_experiments = 1
        rows = [(0, 0), (1, 1)] * 10
        result = score(task, family, {}, rows, x, rows, x)
    elif family == "clustering":
        task.n_clusters = 1
        task.max_documents_per_cluster = 32
        result = score(
            task, family, {"fraction": None, "maximum": None}, [(0, "a"), (1, "b")] * 20, x
        )
    elif family == "reranking":
        result = score(task, family, {}, [(0, [2], [3]), (1, [3], [2])], x)
    else:
        test = [(0, 2, 1), (0, 3, 0), (1, 2, 0), (1, 3, 1)]
        result = score(task, family, {}, test, x)
        data = {"sentence1": [0, 0, 1, 1], "sentence2": [2, 3, 2, 3]}
        if family == "sts":
            data["score"] = [1, 0, 0, 1]
        else:
            data["labels"] = [1, 0, 0, 1]
            data = [data]
        reference = task._evaluate_subset(Lookup(x), data)
        assert reference[CFG["metrics"][family]] == pytest.approx(result)
    assert result == pytest.approx(1.0)
