"""EXPLORATORY (post hoc): can per-well normalisation fix the cross-well gap? Same leave-wells-out folds and nested thresholds as run_3w.py.
Per-well normalisation = robust z-score of every window feature against that well's own median and MAD (no labels used).
Limitation: the baseline uses all of the well's windows (a deployed system would use a trailing baseline)."""
import numpy as np, pandas as pd, warnings, sys, time; warnings.filterwarnings("ignore")
import run_3w_lib as L
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
d, X, y, g = L.d, L.X, L.y, L.g
Xn = np.full_like(X, np.nan)
for w in np.unique(g):
    m = g == w; Xw = X[m]
    with np.errstate(all="ignore"):
        med = np.nanmedian(Xw, axis=0); mad = 1.4826 * np.nanmedian(np.abs(Xw - med), axis=0)
    floor = np.maximum(1e-6 * np.abs(med), 1e-9); sc = np.maximum(mad, floor)
    Xn[m] = np.clip((Xw - med) / sc, -20, 20)
Xn[~np.isfinite(Xn)] = np.nan
print("normalised", flush=True)

def fit_score_lof(Xtr, ytr, Xte):
    p = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()).fit(Xtr[ytr == 0])
    Z = p.transform(Xtr[ytr == 0]); 
    if len(Z) > 15000: Z = Z[np.random.RandomState(0).choice(len(Z), 15000, replace=False)]
    m = LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=2).fit(Z); return -m.score_samples(p.transform(Xte))

SCORERS = {
  "Gradient Boosting": lambda a, b: L.fit_score("Gradient Boosting", False, Xn[a], y[a], Xn[b]),
  "Random Forest": lambda a, b: L.fit_score("Random Forest", False, Xn[a], y[a], Xn[b]),
  "Decision Tree": lambda a, b: L.fit_score("Decision Tree", False, Xn[a], y[a], Xn[b]),
  "Logistic Regression": lambda a, b: L.fit_score("Logistic Regression", False, Xn[a], y[a], Xn[b]),
  "Isolation Forest (normal windows)": lambda a, b: L.fit_score_if(Xn[a], y[a], Xn[b]),
  "Local Outlier Factor (normal windows)": lambda a, b: fit_score_lof(Xn[a], y[a], Xn[b]),
}
# per-well Isolation Forest, label-free, rank inside each well
pw = np.zeros(len(y))
for w in np.unique(g):
    idx = np.where(g == w)[0]; Z = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()).fit_transform(Xn[idx])
    s = -IsolationForest(n_estimators=200, random_state=42, n_jobs=2).fit(Z).score_samples(Z); pw[idx] = pd.Series(s).rank(pct=True).values
SCORERS["Isolation Forest (fitted inside each well)"] = lambda a, b: pw[b]
rows = []; t0 = time.time()
for rep in L.REPEATS:
    for fi, (tr, te) in enumerate(L.group_folds(rep)):
        for name, fn in SCORERS.items():
            s = fn(tr, te)
            thr = L.inner_threshold(fn, tr) if not name.startswith("Isolation Forest (fitted") else L.best_thr(y[tr], pw[tr])
            rows.append(pd.DataFrame({"repeat": rep, "fold": fi, "model": name, "idx": te, "score": s, "thr": thr}))
        print(f"rep {rep} fold {fi} done {time.time()-t0:.0f}s", flush=True)
sc = pd.concat(rows, ignore_index=True); sc["y"] = y[sc.idx]; sc["well"] = g[sc.idx]; sc["pred"] = (sc.score >= sc.thr).astype(int); sc["ev"] = L.ev[sc.idx]
sc.to_pickle("artifacts_3w/perwell_oof.pkl")
def f1p(x):
    tp = ((x.pred == 1) & (x.y == 1)).sum(); fp = ((x.pred == 1) & (x.y == 0)).sum(); fn = ((x.pred == 0) & (x.y == 1)).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); return p, r, 2 * p * r / max(p + r, 1e-12), fp / max((x.y == 0).sum(), 1)
out = []; rs = np.random.RandomState(7); wells = np.unique(g)
for m, gm in sc.groupby("model"):
    per = [(roc_auc_score(x.y, x.score), average_precision_score(x.y, x.score)) + f1p(x) for _, x in gm.groupby("repeat")]
    a = np.mean(per, axis=0)
    wellw = [roc_auc_score(x.y, x.score) for (_, w), x in gm.groupby(["repeat", "well"]) if x.y.sum() >= 10 and (x.y == 0).sum() >= 10]
    fold_auc = [roc_auc_score(x.y, x.score) for _, x in gm.groupby(["repeat", "fold"]) if 0 < x.y.mean() < 1]
    bs = []; byw = {w: x for w, x in gm.groupby("well")}
    for _ in range(200):
        pick = rs.choice(wells, len(wells)); xx = pd.concat([byw[w] for w in pick if w in byw]); 
        if 0 < xx.y.mean() < 1: bs.append((average_precision_score(xx.y, xx.score), f1p(xx)[2]))
    bs = np.array(bs)
    out.append({"Model": m, "pooled ROC-AUC": a[0], "pooled PR-AUC": a[1], "PR-AUC 95% CI": f"[{np.percentile(bs[:,0],2.5):.2f}, {np.percentile(bs[:,0],97.5):.2f}]", "precision": a[2], "recall": a[3], "F1": a[4], "F1 95% CI": f"[{np.percentile(bs[:,1],2.5):.2f}, {np.percentile(bs[:,1],97.5):.2f}]", "false-alarm rate": a[5], "median within-well AUC": np.median(wellw), "wells": len(wellw), "fold ROC-AUC min": min(fold_auc), "fold ROC-AUC max": max(fold_auc)})
res = pd.DataFrame(out).sort_values("pooled PR-AUC", ascending=False); res.to_csv("artifacts_3w/perwell_normalised.csv", index=False); print(res.round(3).to_string())
