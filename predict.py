"""Score FASTA sequences with a saved training checkpoint."""
import argparse
from Bio import SeqIO
import pandas as pd
import torch
from torch_geometric.data import Batch
from src.config import ModelConfig
from src.dataset import seq_to_kmers, normalize_sequence
from src.graph_builder import sequence_to_graph
from src.model import HybridMirNA


def predict_fasta(fasta_path, checkpoint_path, output_path, device="auto"):
    device=torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt=torch.load(checkpoint_path, map_location=device, weights_only=True)
    config=ModelConfig(**ckpt["config"]); model=HybridMirNA(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    rows=list(SeqIO.parse(fasta_path,"fasta")); records=[]
    for rec in rows:
        seq=normalize_sequence(str(rec.seq)); encoded=model.tokenizer(seq_to_kmers(seq), max_length=config.max_seq_length,
                padding="max_length", truncation=False, return_tensors="pt")
        if model.tokenizer.unk_token_id is not None and torch.any(encoded["input_ids"] == model.tokenizer.unk_token_id):
            raise ValueError(f"[UNK] token for FASTA record {rec.id}")
        records.append((rec.id,seq,encoded,sequence_to_graph(seq.replace("T","U"), None)))
    if not records: raise ValueError("FASTA file contains no records")
    graphs=Batch.from_data_list([r[3] for r in records]).to(device)
    ids=torch.cat([r[2]["input_ids"] for r in records]).to(device)
    mask=torch.cat([r[2]["attention_mask"] for r in records]).to(device)
    with torch.no_grad(): scores=torch.softmax(model(ids,mask,graphs),dim=1)[:,1].cpu().numpy()
    pd.DataFrame([{"id":r[0],"sequence":r[1],"mirna_score":float(s)} for r,s in zip(records,scores)]).to_csv(output_path,index=False)


if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("fasta"); p.add_argument("--checkpoint",required=True)
    p.add_argument("--output",default="predictions.csv"); p.add_argument("--device",default="auto")
    a=p.parse_args(); predict_fasta(a.fasta,a.checkpoint,a.output,a.device)
