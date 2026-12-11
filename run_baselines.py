"""Homology-grouped classical baselines; writes per-fold rows to outputs."""
import argparse
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from src.splits import cluster_sequences


def features(row, k=3):
    seq=str(row.sequence).upper().replace("U","T"); n=max(1,len(seq)); counts=Counter(seq)
    values=[counts[b]/n for b in "ACGTN"]
    for size in (1,2,3):
        grams=Counter(seq[i:i+size] for i in range(max(0,len(seq)-size+1)))
        den=max(1,len(seq)-size+1)
        values.extend(grams[g]/den for g in map("".join,__import__("itertools").product("ACGT",repeat=size)))
    structure=str(row.get("structure", "")); values.extend([structure.count("(")/n, structure.count(".")/n, structure.count("(")/max(1,structure.count("."))])
    return values


def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",required=True); p.add_argument("--output",default="outputs/baselines.csv"); p.add_argument("--seed",type=int,default=42); a=p.parse_args()
    df=pd.read_csv(a.data); x=np.asarray([features(r) for _,r in df.iterrows()]); y=df.label.to_numpy(); groups=cluster_sequences(df.sequence.tolist())
    models={"LogisticRegression":LogisticRegression(max_iter=2000,class_weight="balanced"),"RandomForest":RandomForestClassifier(n_estimators=300,class_weight="balanced",random_state=a.seed,n_jobs=-1),"HistGradientBoosting":HistGradientBoostingClassifier(random_state=a.seed)}
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=a.seed); records=[]
    for name,model in models.items():
        for fold,(tr,te) in enumerate(cv.split(x,y,groups),1):
            model.fit(x[tr],y[tr]); probs=model.predict_proba(x[te])[:,1]; pred=probs>=.5
            records.append({"model":name,"fold":fold,"auroc":roc_auc_score(y[te],probs),"auprc":average_precision_score(y[te],probs),"mcc":matthews_corrcoef(y[te],pred),"f1":f1_score(y[te],pred,zero_division=0)})
    out=pd.DataFrame(records); out.to_csv(a.output,index=False); print(out.groupby("model").agg(["mean","std"]).to_string())

if __name__=="__main__": main()
