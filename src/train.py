"""Train/evaluate the sequence plus typed-structure graph classifier."""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef, roc_auc_score)
from .config import ModelConfig
from .dataset import MiRNADataset, collate_hybrid_batch
from .model import HybridMirNA
from .splits import cluster_sequences, stratified_group_split
from .advanced_training import FocalLoss
from .metrics import bootstrap_ci


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def metrics(logits, labels):
    probs = torch.softmax(logits, 1)[:, 1].cpu().numpy()
    y = labels.cpu().numpy(); pred = (probs >= .5).astype(int)
    out = {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred, zero_division=0),
           "mcc": matthews_corrcoef(y, pred)}
    out["auroc"] = roc_auc_score(y, probs) if len(np.unique(y)) == 2 else None
    out["auprc"] = average_precision_score(y, probs) if len(np.unique(y)) == 2 else None
    return out


def evaluate(model, loader, device, criterion):
    model.eval(); logits_all=[]; labels_all=[]; losses=[]
    with torch.no_grad():
        for b in loader:
            logits=model(b["input_ids"].to(device), b["attention_mask"].to(device), b["graph"].to(device))
            labels=b["labels"].to(device); logits_all.append(logits.cpu()); labels_all.append(labels.cpu())
            losses.append(float(criterion(logits, labels).item()))
    logits=torch.cat(logits_all); labels=torch.cat(labels_all)
    result=metrics(logits, labels); result["loss"]=float(np.mean(losses))
    probabilities=torch.softmax(logits,1)[:,1].numpy(); truth=labels.numpy()
    result["bootstrap_95ci"]={name:bootstrap_ci(truth, probabilities, name, n_boot=1000)
                              for name in ("auroc","auprc","mcc","f1")}
    return result


def main(args):
    seed_everything(args.seed)
    device=torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    config=ModelConfig(num_epochs=args.num_epochs, batch_size=args.batch_size, seed=args.seed,
                       gnn_type=args.gnn, fusion=args.fusion, loss=args.loss, max_seq_length=args.max_length,
                       use_sequence=args.use_sequence, use_structure=args.use_structure)
    ds=MiRNADataset(args.data_path, max_length=config.max_seq_length, predict_structure=args.predict_structure)
    frame=ds.data
    clusters=cluster_sequences(frame.sequence.tolist(), threshold=args.cluster_threshold)
    split=stratified_group_split(frame.label.to_numpy(), clusters, seed=args.seed)
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    np.savez(out/"split_indices.npz", **split)
    pd_frame=frame.copy(); pd_frame["cluster_id"]=clusters; pd_frame.to_csv(out/"cluster_assignments.csv", index=False)
    loaders={name:DataLoader(Subset(ds, idx.tolist()), batch_size=config.batch_size,
               shuffle=(name=="train"), collate_fn=collate_hybrid_batch) for name,idx in split.items()}
    model=HybridMirNA(config).to(device)
    weights=torch.tensor(config.class_weights, dtype=torch.float, device=device)
    if args.loss == "focal": criterion=FocalLoss(alpha=weights, gamma=config.focal_gamma)
    elif args.loss == "label_smoothing": criterion=torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=config.label_smoothing)
    else: criterion=torch.nn.CrossEntropyLoss(weight=weights)
    optimizer=torch.optim.AdamW(model.get_separate_parameter_groups(), weight_decay=config.weight_decay)
    scheduler=get_linear_schedule_with_warmup(optimizer, config.warmup_steps, max(1,len(loaders['train'])*args.num_epochs))
    best=-1; stale=0; history=[]; start=time.time()
    for epoch in range(args.num_epochs):
        model.train(); losses=[]
        for b in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            logits=model(b["input_ids"].to(device), b["attention_mask"].to(device), b["graph"].to(device))
            loss=criterion(logits, b["labels"].to(device)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); scheduler.step(); losses.append(loss.item())
        val=evaluate(model, loaders["val"], device, criterion); row={"epoch":epoch+1,"train_loss":float(np.mean(losses)),"val":val}; history.append(row)
        score=val["f1"]
        if score > best:
            best=score; stale=0
            torch.save({"model_state_dict":model.state_dict(),"config":config.to_dict(),"epoch":epoch+1,"val_f1":best},out/"best_model.pt")
        else:
            stale += 1
            if stale >= config.patience: break
    checkpoint=torch.load(out/"best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test=evaluate(model, loaders["test"], device, criterion)
    results={"test_metrics":test,"best_val_f1":best,"best_epoch":checkpoint["epoch"],"history":history,
             "seed":args.seed,"device":str(device),"wall_seconds":time.time()-start,"config":config.to_dict(),
             "split_sizes":{k:int(len(v)) for k,v in split.items()},"cluster_threshold":args.cluster_threshold}
    (out/"results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data_path",required=True); p.add_argument("--output_dir",default="outputs")
    p.add_argument("--batch_size",type=int,default=16); p.add_argument("--num_epochs",type=int,default=10)
    p.add_argument("--device",default="auto"); p.add_argument("--num_workers",type=int,default=0)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--max_length",type=int,default=128)
    p.add_argument("--predict_structure",action="store_true"); p.add_argument("--cluster_threshold",type=float,default=.8)
    p.add_argument("--gnn",choices=["gine","gcn","gat"],default="gine")
    p.add_argument("--fusion",choices=["concat","cross_attention"],default="concat")
    p.add_argument("--loss",choices=["cross_entropy","focal","label_smoothing"],default="cross_entropy")
    p.add_argument("--use-sequence",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--use-structure",action=argparse.BooleanOptionalAction,default=True)
    main(p.parse_args())
