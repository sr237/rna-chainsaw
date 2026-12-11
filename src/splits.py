"""Sequence-homology grouping and leakage-resistant train/validation/test split."""
from collections import defaultdict
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def _kmers(sequence, k=6):
    s = str(sequence).upper().replace("U", "T")
    return {s[i:i+k] for i in range(max(1, len(s)-k+1))} if len(s) >= k else {s}


def cluster_sequences(sequences, threshold=0.8, k=6):
    """Cluster sequences by k-mer Jaccard similarity; return stable integer IDs.

    This is a transparent approximate homology screen, not a substitute for
    alignment-based family annotation. Candidate comparisons are accelerated
    using shared-k-mer buckets.
    """
    seqs = [str(s).upper().replace("U", "T") for s in sequences]
    kmers = [_kmers(s, k) for s in seqs]
    parent = list(range(len(seqs)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    buckets = defaultdict(list)
    for i, grams in enumerate(kmers):
        candidates = set(j for gram in grams for j in buckets[gram])
        for j in candidates:
            union_size = len(grams | kmers[j])
            if union_size and len(grams & kmers[j]) / union_size >= threshold:
                union(i, j)
        for gram in grams:
            buckets[gram].append(i)
    roots = {}
    return np.asarray([roots.setdefault(find(i), len(roots)) for i in range(len(seqs))], dtype=int)


def stratified_group_split(labels, groups, seed=42, test_fraction=0.15, val_fraction=0.15):
    """Return index arrays with no group overlap; stratify via group CV."""
    y = np.asarray(labels, dtype=int)
    groups = np.asarray(groups)
    indices = np.arange(len(y))
    outer = StratifiedGroupKFold(n_splits=min(max(2, round(1/test_fraction)), len(np.unique(groups))), shuffle=True, random_state=seed)
    trainval, test = min(outer.split(indices, y, groups), key=lambda pair: abs(len(pair[1])/len(y)-test_fraction))
    val_share = val_fraction / (1-test_fraction)
    inner = StratifiedGroupKFold(n_splits=min(max(2, round(1/val_share)), len(np.unique(groups[trainval]))), shuffle=True, random_state=seed+1)
    tr_rel, val_rel = next(inner.split(trainval, y[trainval], groups[trainval]))
    return {"train": trainval[tr_rel], "val": trainval[val_rel], "test": test}
