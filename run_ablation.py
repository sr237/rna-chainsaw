"""Run the model ablation grid; writes one row per seed/configuration."""
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd


def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",required=True); p.add_argument("--output",default="outputs/ablation.csv")
    p.add_argument("--epochs",type=int,default=10); p.add_argument("--seeds",nargs="+",type=int,default=[1,2,3,4,5]); a=p.parse_args()
    root=Path(a.output).parent; rows=[]
    settings=[("sequence_only",True,False), ("structure_only",False,True), ("both",True,True)]
    for name,seq,struct in settings:
        for gnn in ("gcn","gat"):
            for fusion in ("concat","cross_attention"):
                for seed in a.seeds:
                    run=root/f"ablation_{name}_{gnn}_{fusion}_s{seed}"
                    cmd=[sys.executable,"-m","src.train","--data_path",a.data,"--output_dir",str(run),"--num_epochs",str(a.epochs),"--seed",str(seed),"--gnn",gnn,"--fusion",fusion]
                    cmd += ["--use-sequence" if seq else "--no-use-sequence", "--use-structure" if struct else "--no-use-structure"]
                    subprocess.run(cmd,check=True)
                    result=json.loads((run/"results.json").read_text(encoding="utf-8"))
                    rows.append({"setting":name,"gnn":gnn,"fusion":fusion,"seed":seed,**result["test_metrics"]})
                    pd.DataFrame(rows).to_csv(a.output,index=False)
    frame=pd.DataFrame(rows); summary=frame.groupby(["setting","gnn","fusion"]).agg(["mean","std"])
    summary.to_csv(root/"ablation_summary.csv")

if __name__=="__main__": main()
