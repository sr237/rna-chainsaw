"""Metric confidence intervals for saved evaluation runs."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score


def bootstrap_ci(labels, probabilities, metric="auroc", n_boot=2000, seed=42):
    y = np.asarray(labels, dtype=int); p = np.asarray(probabilities, dtype=float)
    rng = np.random.default_rng(seed); values=[]
    for _ in range(n_boot):
        ix = rng.integers(0, len(y), len(y)); by = y[ix]; bp = p[ix]
        if len(np.unique(by)) < 2 and metric in {"auroc", "auprc"}:
            continue
        pred = (bp >= .5).astype(int)
        fn = {"auroc":lambda:roc_auc_score(by,bp), "auprc":lambda:average_precision_score(by,bp),
              "mcc":lambda:matthews_corrcoef(by,pred), "f1":lambda:f1_score(by,pred,zero_division=0)}[metric]
        values.append(fn())
    if not values: raise ValueError("No valid bootstrap replicates")
    return {"lower":float(np.quantile(values,.025)), "upper":float(np.quantile(values,.975)), "n_valid":len(values)}
