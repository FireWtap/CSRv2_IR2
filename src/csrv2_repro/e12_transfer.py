"""Paired MTEB to MS MARCO feature transfer and independent text diagnostics."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from .e12_project import check, read, verify


def text_key(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).digest()


def source_texts(cfg, idx, order):
    pf = read(cfg["phase1_preflight"])
    with gzip.open(verify(pf["task_texts_path"], pf["task_texts_sha256"]), "rt") as f:
        text = json.load(f)
    corpus = [text[t]["corpus"][d] for t in order for d in idx["tasks"][t]["corpus_ids"]]
    check(len(corpus) == 240884 and all(isinstance(t, str) for t in corpus), "text coverage")
    return corpus


def read_target(cfg, src):
    inp = Path(cfg["inputs_dir"])
    meta = read(verify(inp / "metadata.json", cfg["inputs_metadata_sha256"]))
    for key in ["qrels.tsv", "passage_ids.txt", "manifest.jsonl"]:
        verify(inp / key, meta["outputs"][key])
    ids = (inp / "passage_ids.txt").read_text().splitlines()
    passage = {d: j for j, d in enumerate(ids)}
    check(len(passage) == len(ids) == 1000000, "passage IDs")
    src_hash = set(map(text_key, src))
    qids = []
    dup = np.zeros(len(ids), bool)
    with (inp / "manifest.jsonl").open() as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if i < 6980:
                check(r["role"] == "query", "expected query")
                qids.append(r["id"])
            else:
                j = i - 6980
                check(r["role"] == "document" and ids[j] == r["id"], "passage order")
                dup[j] = text_key(r["text"]) in src_hash
    check(i == 1006979 and len(set(qids)) == 6980, "query or document coverage")
    rels = {q: set() for q in qids}
    for line in (inp / "qrels.tsv").read_text().splitlines():
        q, _, d, grade = line.split()
        check(int(grade) == 1, "nonbinary judgment")
        rels[q].add(passage[d])
    check(sum(map(len, rels.values())) == 7437 and all(rels.values()), "missing judgments")
    check(len(set.union(*rels.values())) == 7433, "positive IDs")
    return list(rels.values()), dup


def frequency(code, k, width, exclude=None):
    counts = np.zeros(width, np.int64)
    for start in range(0, len(code[0]), 8192):
        sl = slice(start, start + 8192)
        ix = code[0][sl, :k]
        active = code[1][sl, :k] > 0
        if exclude is not None:
            active[exclude[sl]] = False
        counts += np.bincount(ix[active], minlength=width)
    return counts


def top(counts, n):
    return np.argsort(-counts, kind="stable")[:n]


def profiles(code, k, width, wanted, amount, exclude=None):
    """Top activations in each feature, then lower row number on ties."""
    lookup = np.full(width, -1, np.int32)
    lookup[wanted] = np.arange(len(wanted))
    feats, rows, strengths = [], [], []
    for start in range(0, len(code[0]), 8192):
        sl = slice(start, start + 8192)
        ids = lookup[code[0][sl, :k]]
        v = code[1][sl, :k]
        ok = (ids >= 0) & (v > 0)
        if exclude is not None:
            ok[exclude[sl]] = False
        i, j = np.nonzero(ok)
        feats.append(ids[i, j])
        rows.append((i + start).astype(np.int32))
        strengths.append(v[i, j])
    feat = np.concatenate(feats)
    order = np.lexsort((np.concatenate(rows), -np.concatenate(strengths), feat))
    offsets = np.cumsum(np.bincount(feat)) - np.bincount(feat)
    check(len(offsets) == len(wanted) and np.bincount(feat).min() >= amount, "profile coverage")
    return np.concatenate(rows)[order[offsets[:, None] + np.arange(amount)]]


def coactivation(q, d, rels, k, seed):
    """Presence of at least one shared active feature. Average over labeled pairs."""
    qi, di = map(np.array, zip(*[(i, j) for i, rs in enumerate(rels) for j in sorted(rs)]))

    def overlap(rows):
        a = np.where(q[1][qi, :k] > 0, q[0][qi, :k], -1)
        b = np.where(d[1][rows, :k] > 0, d[0][rows, :k], -2)
        return float((a[:, :, None] == b[:, None, :]).any(axis=(1, 2)).mean())

    rng = np.random.default_rng(seed)
    pos = overlap(di)
    neg = np.array([overlap(rng.integers(len(d[0]), size=len(di))) for _ in range(5)])
    return dict(
        positive_pair_overlap=pos,
        random_pair_overlap=float(neg.mean()),
        overlap_lift=pos - float(neg.mean()),
    )


def distribution(src, docs, queries, rels, dup, k, cfg):
    width = cfg["width"]
    sf = frequency(src, k, width)
    df = frequency(docs, k, width)
    qf = frequency(queries, k, width)
    clean = frequency(docs, k, width, dup) if dup.any() else df
    select = np.flatnonzero((sf >= cfg["profile_size"]) & (clean >= cfg["profile_size"]))
    rng = np.random.default_rng(cfg["seed"] + k)
    wanted = rng.choice(select, min(512, len(select)), replace=False)
    check(len(wanted) >= 16, "too few features")
    wanted = wanted[np.argsort(df[wanted], kind="stable")]
    a = profiles(src, k, width, wanted, cfg["profile_size"])
    b = profiles(docs, k, width, wanted, cfg["profile_size"], dup)
    hubs = top(df, cfg["mask"])
    mteb = top(sf, cfg["mask"])
    result = dict(
        k=k,
        mteb_dead=float(np.mean(sf == 0)),
        target_dead=float(np.mean(df == 0)),
        target_max_df=float(df.max() / len(docs[0])),
        mteb_max_df=float(sf.max() / len(src[0])),
        target_top100_share=float(df[hubs].sum() / df.sum()),
        mteb_top100_share=float(sf[mteb].sum() / sf.sum()),
        target_visits=float(qf @ df / len(queries[0])),
        df_spearman=float(spearmanr(sf, df).statistic),
        top100_overlap=int(np.intersect1d(mteb, hubs).size),
        both_alive=int(np.sum((sf > 0) & (df > 0))),
        profile_eligible=len(select),
        profile_sample=len(wanted),
        **coactivation(queries, docs, rels, k, cfg["seed"]),
    )
    return result, dict(source_ids=a, target_ids=b, features=wanted, source_df=sf, target_df=df)


def shuffled_pairs(n, reps, seed):
    # Features arrive ordered by target frequency. Cyclic shifts within contiguous
    # blocks give a matched null with no fixed points and no repeated target.
    rng = np.random.default_rng(seed)
    groups = np.array_split(np.arange(n), max(1, n // 16))
    return np.stack(
        [np.concatenate([np.roll(g, rng.integers(1, len(g))) for g in groups]) for _ in range(reps)]
    )


def compare(sim, perms, seed):
    diag = np.diag(sim)
    controls = sim[np.arange(len(diag)), perms]
    differences = diag - controls.mean(axis=0)
    rng = np.random.default_rng(seed)
    lo, hi = np.percentile(
        differences[rng.integers(len(diag), size=(1000, len(diag)))].mean(axis=1), [2.5, 97.5]
    )
    return dict(
        same_feature=float(diag.mean()),
        shuffled=float(controls.mean()),
        lift=float(differences.mean()),
        fraction_positive=float((differences > 0).mean()),
        feature_bootstrap_95=[float(lo), float(hi)],
    )


def dense_centroids(paths, indices):
    """Gather selected rows in ascending order to minimize scratch reads."""
    wanted, reverse = np.unique(indices.ravel(), return_inverse=True)
    total = 0
    values = np.empty((len(wanted), 2560), np.float32)
    for path in paths:
        x = np.load(path, mmap_mode="r")
        begin, end = np.searchsorted(wanted, [total, total + len(x)])
        for i in range(begin, end, 2048):
            sl = slice(i, min(i + 2048, end))
            values[sl] = x[wanted[sl] - total]
        total += len(x)
    check(total > wanted[-1], "centroid order")
    reverse = reverse.reshape(indices.shape)
    avg = np.empty((len(indices), 2560), np.float32)
    for start in range(0, len(indices), 128):
        sl = slice(start, start + 128)
        avg[sl] = values[reverse[sl]].mean(axis=1)
    return normalize(avg, copy=False)


def semantic(cfg, items, src, index, task_order):
    """Compare same-neuron profiles across datasets with both neural and lexical views."""
    inp = Path(cfg["inputs_dir"])
    selected = set(int(x) for r in items for x in r["target_ids"].ravel())
    texts = {}
    with (inp / "manifest.jsonl").open() as f:
        for i, line in enumerate(f):
            j = i - 6980
            if j in selected:
                texts[j] = json.loads(line)["text"]
    check(len(texts) == len(selected), "target text coverage")
    s_paths = [
        s["path"]
        for t in task_order
        for s in index["tasks"][t]["shards"]
        if s["side"] == "document"
    ]
    s_mean = dense_centroids(s_paths, np.vstack([r["source_ids"] for r in items]))
    t_mean = dense_centroids(
        [Path(cfg["artifact_dir"]) / "dense_document.npy"],
        np.vstack([r["target_ids"] for r in items]),
    )
    start = 0
    for item in items:
        n = len(item["features"])
        sl = slice(start, start + n)
        perms = shuffled_pairs(n, cfg["permutations"], cfg["seed"])
        neural = compare(s_mean[sl] @ t_mean[sl].T, perms, cfg["seed"])
        # Unigrams avoid creating phrases across passage boundaries.
        documents = [
            " ".join(corpus[j] for j in group)
            for corpus, ids in [(src, item["source_ids"]), (texts, item["target_ids"])]
            for group in ids
        ]
        vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english", min_df=2, sublinear_tf=True, dtype=np.float32
        )
        vec = vectorizer.fit_transform(documents)
        lex = compare((vec[:n] @ vec[n:].T).toarray(), perms, cfg["seed"])
        yield dict(qwen_centroid_cosine=neural, tfidf_cosine=lex)
        start += n
