"""3W real-well validation: same model families and protocol ideas as the AI4I notebook, but every test is on wells the model never saw.

Nested design, per outer fold (test wells held out):
  * fit on training wells, score the test wells
  * threshold chosen from an inner 3-fold well-grouped out-of-fold score on the TRAINING wells only (maximise F1)
Outputs go to artifacts_3w/.
"""
import numpy as np, pandas as pd, json, time, warnings, sys
from pathlib import Path
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, f1_score
warnings.filterwarnings("ignore")
SEED = 42; OUT = Path("artifacts_3w"); OUT.mkdir(exist_ok=True)
EVENT = {1: "Abrupt increase of BSW", 2: "Spurious closure of DHSV", 3: "Severe slugging", 4: "Flow instability", 5: "Rapid productivity loss",
         6: "Quick restriction in PCK", 7: "Scaling in PCK", 8: "Hydrate in production line", 9: "Hydrate in service line"}

d = pd.read_pickle("windows.pkl").reset_index(drop=True)
FEATS = [c for c in d.columns if "|" in c]
X = d[FEATS].values.astype(float); y = d["y"].values; g = d["well"].values; ev = d["ev"].values
print(f"{len(d)} windows, {d.well.nunique()} wells, fault share {y.mean():.3f}, {len(FEATS)} features", flush=True)

# ---------------------------------------------------------------- models
def mk(name, cw=False, seed=SEED):
    w = "balanced" if cw else None
    imp = lambda: SimpleImputer(strategy="median", keep_empty_features=True)
    if name == "Logistic Regression": return make_pipeline(imp(), StandardScaler(), LogisticRegression(C=1, max_iter=300, class_weight=w))
    if name == "Decision Tree": return make_pipeline(imp(), DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, class_weight=w, random_state=seed))
    if name == "Random Forest": return make_pipeline(imp(), RandomForestClassifier(n_estimators=120, min_samples_leaf=3, max_features="sqrt", class_weight=("balanced_subsample" if cw else None), n_jobs=2, random_state=seed))
    if name == "Gradient Boosting": return HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, max_iter=150, class_weight=w, random_state=seed)
    if name == "SVM (RBF)": return make_pipeline(imp(), StandardScaler(), SVC(C=10, gamma="scale", class_weight=w))
    raise KeyError(name)
SUP = ["Gradient Boosting", "Random Forest", "Decision Tree", "SVM (RBF)", "Logistic Regression"]

def informative(Xtr):
    """columns with at least two distinct observed values in this training split (HistGradientBoosting cannot bin empty/constant columns)"""
    return np.array([len(np.unique(Xtr[:, j][~np.isnan(Xtr[:, j])])) >= 2 for j in range(Xtr.shape[1])])

def fit_score(name, cw, Xtr, ytr, Xte, seed=SEED):
    keep = informative(Xtr); Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    if name == "SVM (RBF)":                         # O(n^2): train on a stratified 6000-window subsample
        if len(ytr) > 6000:
            idx = np.random.RandomState(seed).choice(len(ytr), 6000, replace=False); Xtr, ytr = Xtr[idx], ytr[idx]
    m = mk(name, cw, seed).fit(Xtr, ytr)
    return m.decision_function(Xte) if name == "SVM (RBF)" else m.predict_proba(Xte)[:, 1]

def fit_score_if(Xtr, ytr, Xte, seed=SEED):
    p = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()).fit(Xtr[ytr == 0])
    m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=2).fit(p.transform(Xtr[ytr == 0]))
    return -m.score_samples(p.transform(Xte))

def fit_score_km(Xtr, ytr, Xte, seed=SEED, k=8):
    p = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()).fit(Xtr[ytr == 0])
    m = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(p.transform(Xtr[ytr == 0]))
    return m.transform(p.transform(Xte)).min(axis=1)

def best_thr(yt, s):
    pr, rc, th = precision_recall_curve(yt, s); f = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return th[np.argmax(f[:-1])] if len(th) else 0.5

# ---------------------------------------------------------------- group folds
def group_folds(seed, k=5):
    rs = np.random.RandomState(seed); wells = np.unique(g); has = {w: y[g == w].sum() > 0 for w in wells}
    fold = {}
    for flag in (True, False):
        ws = [w for w in wells if has[w] == flag]; rs.shuffle(ws)
        for i, w in enumerate(ws): fold[w] = (i + (0 if flag else 2)) % k      # offset so normal-only wells do not all land in the same folds
    f = np.array([fold[w] for w in g]); return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]

def inner_folds(idx, k=3, seed=SEED):
    ws = np.unique(g[idx]); rs = np.random.RandomState(seed); rs.shuffle(ws); m = {w: i % k for i, w in enumerate(ws)}
    f = np.array([m[w] for w in g[idx]]); return [(idx[f != i], idx[f == i]) for i in range(k)]

def inner_threshold(scorer, tr):
    oof = np.full(len(tr), np.nan); pos = {i: p for p, i in enumerate(tr)}
    for a, b in inner_folds(tr):
        oof[[pos[i] for i in b]] = scorer(a, b)
    ok = ~np.isnan(oof); return best_thr(y[tr][ok], oof[ok])

# ---------------------------------------------------------------- run
REPEATS = [11, 22]
rows_scores = []                                      # one row per (repeat, model, window)
t_start = time.time()
ALL = [(n, False) for n in SUP] + [(n, True) for n in ["Gradient Boosting", "Random Forest", "Decision Tree", "Logistic Regression", "SVM (RBF)"]] + [("Isolation Forest", None), ("K-Means (distance)", None)]
for rep in REPEATS:
    for fi, (tr, te) in enumerate(group_folds(rep)):
        for name, cw in ALL:
            t0 = time.time()
            if name == "Isolation Forest": f = lambda a, b: fit_score_if(X[a], y[a], X[b])
            elif name == "K-Means (distance)": f = lambda a, b: fit_score_km(X[a], y[a], X[b])
            else: f = lambda a, b, n=name, c=cw: fit_score(n, c, X[a], y[a], X[b])
            s = f(tr, te)
            thr = inner_threshold(f, tr) if (cw is False or cw is None) else np.nan      # nested threshold for the default strategy and the label-free models
            rows_scores.append(pd.DataFrame({"repeat": rep, "fold": fi, "model": name, "class_weight": cw if cw is not None else "n/a", "idx": te, "score": s, "thr": thr}))
        print(f"repeat {rep} fold {fi} done, {time.time() - t_start:.0f}s elapsed", flush=True)
sc = pd.concat(rows_scores, ignore_index=True); sc["y"] = y[sc.idx.values]; sc["well"] = g[sc.idx.values]; sc["ev"] = ev[sc.idx.values]
sc.to_pickle(OUT / "oof_scores.pkl")

# ---------------------------------------------------------------- leaky comparison: random window split (what a naive protocol would do)
leak = []
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
for name in ["Gradient Boosting", "Random Forest", "Decision Tree"]:
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y): oof[te] = fit_score(name, False, X[tr], y[tr], X[te])
    thr = best_thr(y, oof)       # (optimistic threshold too, as a naive protocol would)
    leak.append({"Model": name, "Protocol": "Random windows (leaky)", "pr_auc": average_precision_score(y, oof), "roc_auc": roc_auc_score(y, oof), "f1": f1_score(y, oof >= thr)})
    print("leaky", name, leak[-1], flush=True)
pd.DataFrame(leak).to_csv(OUT / "leaky_random_split.csv", index=False)
print("finished", time.time() - t_start)
