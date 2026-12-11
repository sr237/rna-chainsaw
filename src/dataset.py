"""CSV dataset and batching for miRNA sequence/structure classification."""
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch
from transformers import AutoTokenizer

from .graph_builder import sequence_to_graph
from .structure_utils import predict_structure_rnafold


def normalize_sequence(sequence: str) -> str:
    sequence = str(sequence).strip().upper().replace("U", "T")
    if not sequence or any(base not in "ACGTN" for base in sequence):
        raise ValueError("Sequence must be non-empty and contain only A/C/G/T/U/N")
    return sequence


def seq_to_kmers(sequence: str, k: int = 6) -> str:
    """Return overlapping DNA k-mers separated by spaces (DNA-BERT input)."""
    seq = normalize_sequence(sequence)
    if len(seq) < k:
        raise ValueError(f"Sequence length {len(seq)} is shorter than k={k}")
    return " ".join(seq[i:i + k] for i in range(len(seq) - k + 1))


class MiRNADataset(Dataset):
    def __init__(self, data_path, tokenizer_name="armheb/DNA_bert_6", max_length=128, predict_structure=False, tokenizer=None):
        self.data = pd.read_csv(data_path)
        required = {"sequence", "label"}
        if not required.issubset(self.data.columns):
            raise ValueError(f"CSV must contain {sorted(required)}")
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        if "structure" not in self.data:
            self.data["structure"] = ""
        if predict_structure:
            for idx, row in self.data.iterrows():
                if not isinstance(row["structure"], str) or not row["structure"].strip():
                    self.data.at[idx, "structure"] = predict_structure_rnafold(normalize_sequence(row["sequence"]).replace("T", "U")) or "." * len(str(row["sequence"]).strip())
        self.graph_cache = {}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        seq = normalize_sequence(row.sequence)
        kmers = seq_to_kmers(seq)
        encoded = self.tokenizer(kmers, max_length=self.max_length, padding="max_length", truncation=False, return_tensors="pt")
        ids = encoded["input_ids"].squeeze(0)
        unk = getattr(self.tokenizer, "unk_token_id", None)
        if unk is not None and torch.any(ids == unk):
            bad = self.tokenizer.convert_ids_to_tokens(ids[ids == unk].tolist())
            raise ValueError(f"DNA-BERT tokenizer produced [UNK] for sequence {row.get('id', idx)}: {bad}")
        structure = row.get("structure", "")
        structure = structure.strip() if isinstance(structure, str) else ""
        if structure and len(structure) != len(seq):
            raise ValueError(f"Structure/sequence length mismatch at row {idx}: {len(structure)} != {len(seq)}")
        key = (seq, structure)
        if key not in self.graph_cache:
            self.graph_cache[key] = sequence_to_graph(seq.replace("T", "U"), structure or None)
        return {"input_ids": ids, "attention_mask": encoded["attention_mask"].squeeze(0), "graph": self.graph_cache[key], "label": torch.tensor(int(row.label), dtype=torch.long), "index": idx}


def collate_hybrid_batch(samples):
    return {
        "input_ids": torch.stack([s["input_ids"] for s in samples]),
        "attention_mask": torch.stack([s["attention_mask"] for s in samples]),
        "graph": Batch.from_data_list([s["graph"] for s in samples]),
        "labels": torch.stack([s["label"] for s in samples]),
        "indices": torch.tensor([s["index"] for s in samples]),
    }
