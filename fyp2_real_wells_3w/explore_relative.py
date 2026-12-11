"""EXPLORATORY (post hoc, added after seeing the main 3W result): scale-free features.
Absolute pressure/temperature levels differ from well to well, so use only ratios and valve states.
Same leave-wells-out folds (same seeds) as run_3w.py. Threshold-free metrics only."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import run_3w_lib as L
from sklearn.metrics import roc_auc_score, average_precision_score
d = L.d; keep = []
rel = pd.DataFrame(index=d.index)
for c in [c for c in d.columns if c.endswith("|mean")]:
    v = c.split("|")[0]; mean = d[c].abs().clip(lower=1e-9)
    if v.startswith("ESTADO"): rel[v + "|mean"] = d[c]; continue
    rel[v + "|cv"] = d[v + "|std"] / mean; rel[v + "|range"] = (d[v + "|max"] - d[v + "|min"]) / mean; rel[v + "|drift"] = d[v + "|delta"] / mean
Xr = rel.values.astype(float); Xr[~np.isfinite(Xr)] = np.nan
rows = []
for rep in L.REPEATS:
    for fi, (tr, te) in enumerate(L.group_folds(rep)):
        for name in ["Gradient Boosting", "Random Forest", "Logistic Regression"]:
            s = L.fit_score(name, False, Xr[tr], L.y[tr], Xr[te]); rows.append(pd.DataFrame({"repeat": rep, "fold": fi, "model": name, "idx": te, "score": s}))
        s = L.fit_score_if(Xr[tr], L.y[tr], Xr[te]); rows.append(pd.DataFrame({"repeat": rep, "fold": fi, "model": "Isolation Forest", "idx": te, "score": s}))
    print("repeat", rep, "done", flush=True)
sc = pd.concat(rows, ignore_index=True); sc["y"] = L.y[sc.idx]; sc["well"] = L.g[sc.idx]
out = []
for m, gm in sc.groupby("model"):
    pooled = np.mean([[roc_auc_score(x.y, x.score), average_precision_score(x.y, x.score)] for _, x in gm.groupby("repeat")], axis=0)
    fold_auc = [roc_auc_score(x.y, x.score) for _, x in gm.groupby(["repeat", "fold"]) if 0 < x.y.mean() < 1]
    pw = [roc_auc_score(x.y, x.score) for (_, w), x in gm.groupby(["repeat", "well"]) if x.y.sum() >= 10 and (x.y == 0).sum() >= 10]
    out.append({"Model": m, "Features": "Scale-free (exploratory)", "pooled ROC-AUC": pooled[0], "pooled PR-AUC": pooled[1], "fold ROC-AUC min": min(fold_auc), "fold ROC-AUC max": max(fold_auc), "median within-well AUC": float(np.median(pw)), "wells evaluated": len(pw) // len(L.REPEATS)})
pd.DataFrame(out).to_csv("artifacts_3w/exploratory_scale_free.csv", index=False); print(pd.DataFrame(out).round(3).to_string())
