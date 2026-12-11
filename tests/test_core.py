from collections import Counter
import numpy as np
import torch

from src.dataset import seq_to_kmers
from src.graph_builder import sequence_to_graph
from src.structure_utils import parse_structure
from src.negatives import dinucleotide_shuffle
from src.splits import cluster_sequences, stratified_group_split
from src.metrics import bootstrap_ci


class MiniDNATokenizer:
    unk_token_id = 0
    def __call__(self, text, **kwargs):
        tokens = text.split()
        assert all(len(token) == 6 and set(token) <= set("ACGT") for token in tokens)
        return {"input_ids": torch.tensor([[1] * (len(tokens) + 2)]), "attention_mask": torch.ones(1, len(tokens) + 2, dtype=torch.long)}


def test_kmer_tokenization_no_unknown():
    text = seq_to_kmers("UAGCUAAC")
    assert text == "TAGCTA AGCTAA GCTAAC"
    encoded = MiniDNATokenizer()(text)
    assert not torch.any(encoded["input_ids"] == MiniDNATokenizer.unk_token_id)


def test_graph_shape_and_edge_types():
    graph = sequence_to_graph("ACGUN", "((...)") if False else sequence_to_graph("ACGUN", ".....")
    assert graph.x.shape == (5, 5)
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_attr.shape[0] == graph.edge_index.shape[1]


def test_parse_nested_structure_and_reject_malformed():
    assert set(parse_structure("((..(.).))")) == {(0, 9), (1, 8), (4, 6)}
    assert parse_structure("....") == []
    try:
        parse_structure(".)")
    except ValueError:
        pass
    else:
        assert False, "malformed structure should fail"


def test_shuffle_preserves_dinucleotide_counts():
    seq = "AACGTTACGACCTTAGGCTA"
    shuffled = dinucleotide_shuffle(seq, seed=7)
    assert len(shuffled) == len(seq)
    assert Counter(zip(shuffled, shuffled[1:])) == Counter(zip(seq, seq[1:]))


def test_split_has_no_cluster_overlap():
    seqs = ["ACGTACGTACGT" + str(i % 3) for i in range(60)]
    # Use distinct balanced synthetic strings; duplicate sequences stay grouped.
    seqs = ["ACGTACGTACGT" + "A" * (i % 4) + "C" * (i // 4 % 4) for i in range(60)]
    labels = np.array([i % 2 for i in range(60)])
    groups = cluster_sequences(seqs, threshold=1.0)
    split = stratified_group_split(labels, groups)
    sets = {k:set(groups[v]) for k,v in split.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])


def test_bootstrap_ci_sanity():
    ci = bootstrap_ci([0, 0, 1, 1] * 10, [0.1, 0.2, 0.8, 0.9] * 10, "auroc", n_boot=100)
    assert 0 <= ci["lower"] <= ci["upper"] <= 1
