"""Sequence-preserving negative controls."""
import random
from collections import Counter, defaultdict


def dinucleotide_shuffle(sequence, seed=None):
    """Randomize a sequence while preserving its exact dinucleotide multiset."""
    seq = str(sequence).upper().replace("U", "T")
    if len(seq) < 2:
        return seq
    rng = random.Random(seed)
    edges = defaultdict(list)
    for a, b in zip(seq, seq[1:]):
        edges[a].append(b)
    for outgoing in edges.values():
        rng.shuffle(outgoing)
    # Hierholzer's algorithm yields an Euler trail with the original endpoints.
    stack, path = [seq[0]], []
    while stack:
        node = stack[-1]
        if edges[node]:
            stack.append(edges[node].pop())
        else:
            path.append(stack.pop())
    result = "".join(reversed(path))
    if len(result) != len(seq) or Counter(zip(result, result[1:])) != Counter(zip(seq, seq[1:])):
        raise RuntimeError("Dinucleotide shuffle failed to preserve counts")
    return result
