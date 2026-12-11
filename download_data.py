"""Build precursor hairpin data and dinucleotide-shuffled controls.

RNAcentral acquisition is deliberately not guessed: its release/query selection
must be recorded by the dataset curator before those records can be included.
"""
import argparse
from datetime import date
from pathlib import Path
import pandas as pd
import requests
from Bio import SeqIO
from scipy.stats import ks_2samp
from src.negatives import dinucleotide_shuffle
from src.structure_utils import predict_structure_rnafold

MIRBASE_HAIRPIN = "https://www.mirbase.org/download/hairpin.fa"


def build_dataset(output_dir="data", limit=None, seed=42):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); fasta=out/"hairpin.fa"
    response=requests.get(MIRBASE_HAIRPIN, timeout=90); response.raise_for_status(); fasta.write_bytes(response.content)
    positives=[]
    for record in SeqIO.parse(fasta,"fasta"):
        seq=str(record.seq).upper().replace("T","U")
        if not seq or set(seq)-set("ACGUN"): continue
        species=record.id.split("-",1)[0]
        positives.append({"id":record.id,"sequence":seq,"label":1,"species":species})
    if limit: positives=positives[:limit]
    rows=list(positives)
    for i,row in enumerate(positives):
        rows.append({"id":f"shuffle-{row['id']}","sequence":dinucleotide_shuffle(row["sequence"],seed+i).replace("T","U"),"label":0,"species":"synthetic_shuffle"})
    for row in rows:
        structure=predict_structure_rnafold(row["sequence"])
        if structure is None:
            raise RuntimeError("RNAfold failed or is unavailable; refusing to save backbone-only structures")
        row["structure"]=structure
    df=pd.DataFrame(rows)
    positive_lengths=df.loc[df.label==1,"sequence"].str.len()
    negative_lengths=df.loc[df.label==0,"sequence"].str.len()
    ks=ks_2samp(positive_lengths,negative_lengths)
    assert positive_lengths.tolist()==negative_lengths.tolist(), "Class length distributions differ"
    df=df.sample(frac=1,random_state=seed).reset_index(drop=True)
    path=out/"mirna_dataset.csv"; df.to_csv(path,index=False)
    import json
    (out/"provenance.json").write_text(json.dumps({"source":MIRBASE_HAIRPIN,"retrieved":date.today().isoformat(),"records":len(df),"positives":len(positives),"negatives":len(positives),"length_ks_statistic":float(ks.statistic),"length_ks_pvalue":float(ks.pvalue),"negative_method":"dinucleotide shuffle of each miRBase hairpin","rnafold":"CLI; version not captured"},indent=2),encoding="utf-8")
    return path


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--output-dir",default="data"); p.add_argument("--limit",type=int)
    p.add_argument("--seed",type=int,default=42); a=p.parse_args(); print(build_dataset(a.output_dir,a.limit,a.seed))
