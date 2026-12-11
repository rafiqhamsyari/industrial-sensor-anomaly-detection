"""
fyp_core.py  -  shared logic for the FYP project
AI-Based Anomaly Detection in Oil & Gas Sensor Data (AI4I 2020 proxy dataset)

Both the notebook (Oil_Gas_Anomaly_Detection_v2.ipynb) and the Streamlit
dashboard (app.py) import from this file, so the numbers in the report and the
numbers shown in the dashboard always come from the same code.

Conventions
-----------
* Every detector returns an ANOMALY SCORE where HIGHER = MORE ANOMALOUS.
* Unsupervised/novelty detectors are fitted on NORMAL training rows only
  (labels are used just to pick "normal" history, never as a target).
* Thresholds are chosen on out-of-fold scores from the TRAINING split only,
  so the hold-out test split is never used to tune anything.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "ai4i2020.csv"

RAW_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ENGINEERED_FEATURES = ["Temp difference [K]", "Power [W]", "Wear x Torque"]
MODEL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FAILURE_MODE_NAMES = {
    "TWF": "Tool wear failure",
    "HDF": "Heat dissipation failure",
    "PWF": "Power failure",
    "OSF": "Overstrain failure",
    "RNF": "Random failure",
}
LABEL = "Machine failure"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
# Column names differ slightly between the UCI zip download ("Air temperature [K]", "UDI") and the
# ucimlrepo/Python download ("Air temperature", "UID"). Both are accepted and mapped to the names used below.
_COLUMN_ALIASES = {
    "Air temperature": "Air temperature [K]",
    "Process temperature": "Process temperature [K]",
    "Rotational speed": "Rotational speed [rpm]",
    "Torque": "Torque [Nm]",
    "Tool wear": "Tool wear [min]",
    "UID": "UDI",
}
# If data/ai4i2020.csv is missing, fall back to the file made by scripts/download_ai4i.py at the repo root.
_SHARED_PATH = HERE.parent / "data" / "raw" / "ai4i2020.csv"


def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() and _SHARED_PATH.exists():
        path = _SHARED_PATH
    df = pd.read_csv(path)
    return df.rename(columns={k: v for k, v in _COLUMN_ALIASES.items() if k in df.columns})


def validate_data(df: pd.DataFrame) -> dict:
    """Basic data-quality report used in Chapter 3/4 of the report."""
    modes = df[FAILURE_MODES].sum(axis=1)
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_product_ids": int(df["Product ID"].duplicated().sum()),
        "failures": int(df[LABEL].sum()),
        "failure_rate": float(df[LABEL].mean()),
        "all_normal_baseline_accuracy": float(1 - df[LABEL].mean()),
        # known label inconsistencies in AI4I 2020
        "rnf_flag_but_no_failure_label": int(((df["RNF"] == 1) & (df[LABEL] == 0)).sum()),
        "failure_label_but_no_mode_flag": int(((df[LABEL] == 1) & (modes == 0)).sum()),
        "rows_with_multiple_modes": int((modes > 1).sum()),
        "mode_counts": {m: int(df[m].sum()) for m in FAILURE_MODES},
    }


def add_features(df: pd.DataFrame, engineered: bool = True) -> pd.DataFrame:
    """
    Build the model input from the five raw sensor channels.

    Engineered features are physically motivated and computed ONLY from sensor
    readings (no labels):
      * Temp difference  = process temp - air temp  (heat dissipation proxy)
      * Power [W]        = torque * angular speed = torque * rpm * 2*pi/60
      * Wear x Torque    = tool wear * torque       (overstrain proxy)
    These mirror the failure mechanisms described in the dataset documentation
    (Matzka, 2020) - so they should be reported as domain-knowledge features,
    and the raw-feature results reported next to them.
    """
    out = df[RAW_FEATURES].astype(float).copy()
    if engineered:
        out["Temp difference [K]"] = df["Process temperature [K]"] - df["Air temperature [K]"]
        out["Power [W]"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60
        out["Wear x Torque"] = df["Tool wear [min]"] * df["Torque [Nm]"]
    return out


def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """Stratified 80/20 split -> (train_idx, test_idx) as positional indices."""
    idx = np.arange(len(df))
    return train_test_split(idx, test_size=test_size, stratify=df[LABEL].values, random_state=seed)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def evaluate_at(y, score, threshold: float) -> dict:
    """Confusion-matrix based metrics for a given alert threshold."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(score) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    f2 = 5 * precision * recall / (4 * precision + recall) if (4 * precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": (tp + tn) / len(y),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "mcc": float(matthews_corrcoef(y, pred)) if len(set(pred)) > 1 else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "false_alarm_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "alerts_per_1000": 1000 * pred.mean(),
    }


def threshold_free(y, score) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
    }


def best_threshold(y, score, beta: float = 1.0) -> float:
    """Threshold maximising F-beta on the given scores (use OUT-OF-FOLD scores)."""
    p, r, t = precision_recall_curve(y, score)
    p, r = p[:-1], r[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        fb = (1 + beta**2) * p * r / (beta**2 * p + r)
    fb = np.nan_to_num(fb)
    return float(t[int(np.argmax(fb))])


def bootstrap_ci(y, score, threshold, n_boot: int = 1000, seed: int = SEED) -> dict:
    """95% bootstrap CIs on the hold-out test set (only ~68 failures -> wide intervals)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    score = np.asarray(score)
    keys = ["pr_auc", "roc_auc", "precision", "recall", "f1"]
    vals = {k: [] for k in keys}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        m = evaluate_at(y[i], score[i], threshold)
        vals["precision"].append(m["precision"])
        vals["recall"].append(m["recall"])
        vals["f1"].append(m["f1"])
        vals["pr_auc"].append(average_precision_score(y[i], score[i]))
        vals["roc_auc"].append(roc_auc_score(y[i], score[i]))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in vals.items()}


# --------------------------------------------------------------------------
# Models  (all expose fit_score(train_X, train_y, X_to_score) -> anomaly score)
# --------------------------------------------------------------------------
def _scaler_normal_only(X_train, y_train):
    return StandardScaler().fit(X_train[y_train == 0])


def fit_score_isolation_forest(Xtr, ytr, Xs, seed=SEED, normal_only=True, **kw):
    sc = _scaler_normal_only(Xtr, ytr) if normal_only else StandardScaler().fit(Xtr)
    fit_X = Xtr[ytr == 0] if normal_only else Xtr
    m = IsolationForest(n_estimators=kw.pop("n_estimators", 300), random_state=seed, n_jobs=-1, **kw)
    m.fit(sc.transform(fit_X))
    return -m.score_samples(sc.transform(Xs))


def fit_score_lof(Xtr, ytr, Xs, n_neighbors=35):
    from sklearn.neighbors import LocalOutlierFactor
    sc = _scaler_normal_only(Xtr, ytr)
    m = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, n_jobs=-1).fit(sc.transform(Xtr[ytr == 0]))
    return -m.score_samples(sc.transform(Xs))


def fit_score_ocsvm(Xtr, ytr, Xs, nu=0.05, max_fit=4000, seed=SEED):
    from sklearn.svm import OneClassSVM
    sc = _scaler_normal_only(Xtr, ytr)
    Z = sc.transform(Xtr[ytr == 0])
    if len(Z) > max_fit:  # keeps run time reasonable on a laptop
        Z = Z[np.random.default_rng(seed).choice(len(Z), max_fit, replace=False)]
    m = OneClassSVM(nu=nu, gamma="scale").fit(Z)
    return -m.score_samples(sc.transform(Xs))


def fit_score_kmeans(Xtr, ytr, Xs, k=8, seed=SEED):
    """K-Means used as an anomaly SCORER: distance to the nearest 'normal' centroid."""
    from sklearn.cluster import KMeans
    sc = _scaler_normal_only(Xtr, ytr)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(sc.transform(Xtr[ytr == 0]))
    return km.transform(sc.transform(Xs)).min(axis=1)


def fit_score_logreg(Xtr, ytr, Xs, seed=SEED):
    from sklearn.linear_model import LogisticRegression
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed).fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xs))[:, 1]


def fit_score_rf(Xtr, ytr, Xs, seed=SEED):
    m = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=seed, n_jobs=-1,
    ).fit(Xtr, ytr)
    return m.predict_proba(Xs)[:, 1]


def fit_score_hgb(Xtr, ytr, Xs, seed=SEED):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed).fit(Xtr, ytr)
    return m.predict_proba(Xs)[:, 1]


def fit_score_gb_tuned(Xtr, ytr, Xs, seed=SEED):
    """Gradient Boosting with the settings chosen by cross-validation in the v3 notebook."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(class_weight="balanced", learning_rate=0.05, max_leaf_nodes=15,
                                       max_iter=100, random_state=seed).fit(Xtr, ytr)
    return m.predict_proba(Xs)[:, 1]


MODEL_REGISTRY = {
    # name: (function, kind)
    "Isolation Forest": (fit_score_isolation_forest, "unsupervised"),
    "Local Outlier Factor": (fit_score_lof, "unsupervised"),
    "One-Class SVM": (fit_score_ocsvm, "unsupervised"),
    "K-Means (distance)": (fit_score_kmeans, "unsupervised"),
    "Logistic Regression": (fit_score_logreg, "supervised"),
    "Random Forest": (fit_score_rf, "supervised"),
    "Gradient Boosting": (fit_score_hgb, "supervised"),
}


def oof_scores(fn, X, y, n_splits=5, seed=SEED) -> np.ndarray:
    """Out-of-fold scores: every row is scored by a model that never saw it."""
    X = X.reset_index(drop=True)
    y = np.asarray(y)
    oof = np.zeros(len(X))
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        oof[va] = fn(X.iloc[tr], y[tr], X.iloc[va])
    return oof


# --------------------------------------------------------------------------
# Supervised classification + class-imbalance handling (FYP 2 experiments)
# --------------------------------------------------------------------------
SUPERVISED_MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "SVM (RBF)"]
IMBALANCE_STRATEGIES = ["none", "class_weight", "oversample", "undersample", "smote"]
STRATEGY_LABELS = {
    "none": "No handling", "class_weight": "Class weights", "oversample": "Random oversampling",
    "undersample": "Random undersampling", "smote": "SMOTE",
}


def smote_samples(X_pos: np.ndarray, n_new: int, k: int = 5, seed: int = SEED, scale: np.ndarray | None = None) -> np.ndarray:
    """
    Minimal SMOTE (Chawla et al., 2002): each synthetic failure lies on the line between a real failure
    and one of its k nearest failure neighbours. Neighbours are found on standardised features.
    """
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    scale = np.ones(X_pos.shape[1]) if scale is None else scale
    k = min(k, len(X_pos) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_pos / scale)
    neigh = nn.kneighbors(X_pos / scale, return_distance=False)[:, 1:]
    base = rng.integers(0, len(X_pos), n_new)
    other = neigh[base, rng.integers(0, k, n_new)]
    gap = rng.random((n_new, 1))
    return X_pos[base] + gap * (X_pos[other] - X_pos[base])


def resample_train(X, y, strategy: str, ratio: float = 1.0, seed: int = SEED):
    """
    Rebalance a TRAINING set only (never the validation/test rows!).
    ratio = target (failures : normal) after resampling; 1.0 means perfectly balanced.
    'none' and 'class_weight' leave the data unchanged (class_weight is applied inside the model).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    if strategy in ("none", "class_weight"):
        return X, y
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if strategy == "undersample":
        n_keep = min(len(neg), int(round(len(pos) / ratio)))
        keep = np.concatenate([pos, rng.choice(neg, n_keep, replace=False)])
        return X[keep], y[keep]
    n_new = max(int(round(ratio * len(neg))) - len(pos), 0)
    if strategy == "oversample":
        extra = X[rng.choice(pos, n_new, replace=True)]
    elif strategy == "smote":
        extra = smote_samples(X[pos], n_new, seed=seed, scale=X.std(axis=0) + 1e-9)
    else:
        raise ValueError(strategy)
    return np.vstack([X, extra]), np.concatenate([y, np.ones(n_new, dtype=int)])


def make_supervised(name: str, class_weight: bool = False, seed: int = SEED, **params):
    """Factory for the five supervised classifiers compared in FYP 2 (same code for notebook and report)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.svm import SVC
    cw = "balanced" if class_weight else None
    if name == "Logistic Regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight=cw, random_state=seed, **params))
    if name == "Decision Tree":
        return DecisionTreeClassifier(class_weight=cw, random_state=seed, **params)
    if name == "Random Forest":
        p = {"n_estimators": 200, **params}
        return RandomForestClassifier(class_weight="balanced_subsample" if class_weight else None, random_state=seed, n_jobs=2, **p)
    if name == "Gradient Boosting":
        return HistGradientBoostingClassifier(class_weight=cw, random_state=seed, **params)
    if name == "SVM (RBF)":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight=cw, **params))
    raise ValueError(name)


def model_score(model, X) -> np.ndarray:
    """Probability of failure when available, else the SVM margin. Higher = more likely failure."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


def fit_predict_supervised(name, strategy, Xtr, ytr, Xte, params=None, ratio=1.0, seed=SEED):
    """Resample (training part only) -> fit -> (score, default-threshold prediction) on Xte."""
    Xr, yr = resample_train(Xtr, ytr, strategy, ratio=ratio, seed=seed)
    model = make_supervised(name, class_weight=(strategy == "class_weight"), seed=seed, **(params or {})).fit(Xr, yr)
    return model_score(model, np.asarray(Xte, float)), model.predict(np.asarray(Xte, float)).astype(int)


def paired_bootstrap_diff(y, s1, t1, s2, t2, n_boot: int = 1000, seed: int = SEED) -> dict:
    """95% CI of (model1 - model2) for F1 and PR-AUC on the SAME bootstrap resamples of the test set."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); s1 = np.asarray(s1); s2 = np.asarray(s2)
    d_f1, d_pr = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        d_f1.append(evaluate_at(y[i], s1[i], t1)["f1"] - evaluate_at(y[i], s2[i], t2)["f1"])
        d_pr.append(average_precision_score(y[i], s1[i]) - average_precision_score(y[i], s2[i]))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return {"f1_diff": float(np.mean(d_f1)), "f1_ci": q(d_f1), "prauc_diff": float(np.mean(d_pr)), "prauc_ci": q(d_pr)}


# --------------------------------------------------------------------------
# Deployable bundle used by the dashboard
# --------------------------------------------------------------------------
class DetectorBundle:
    """
    Three detectors used by the dashboard, trained on the TRAIN split only:
      * 'Gradient Boosting' - supervised, best model on the test set in the v3 comparison
      * 'Random Forest'     - supervised, tied with Gradient Boosting in cross-validation
      * 'Isolation Forest'  - unsupervised/novelty baseline (normal rows only)
    plus thresholds picked on out-of-fold training scores.
    """

    names = ("Gradient Boosting", "Random Forest", "Isolation Forest")

    def __init__(self, df: pd.DataFrame, seed: int = SEED, n_splits: int = 5):
        self.seed = seed
        self.df = df.reset_index(drop=True)
        self.train_idx, self.test_idx = split_data(self.df, seed=seed)
        X = add_features(self.df)
        y = self.df[LABEL].values
        self.Xtr, self.ytr = X.iloc[self.train_idx], y[self.train_idx]
        self.Xte, self.yte = X.iloc[self.test_idx], y[self.test_idx]

        # scalers / models for scoring brand-new readings
        self.scaler = _scaler_normal_only(self.Xtr, self.ytr)
        self.iforest = IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1).fit(
            self.scaler.transform(self.Xtr[self.ytr == 0])
        )
        self.rf = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1,
        ).fit(self.Xtr, self.ytr)

        from sklearn.ensemble import HistGradientBoostingClassifier
        self.gb = HistGradientBoostingClassifier(
            class_weight="balanced", learning_rate=0.05, max_leaf_nodes=15, max_iter=100, random_state=seed,
        ).fit(self.Xtr, self.ytr)

        # thresholds from out-of-fold TRAIN scores
        fns = {
            "Isolation Forest": fit_score_isolation_forest,
            "Random Forest": fit_score_rf,
            "Gradient Boosting": fit_score_gb_tuned,
        }
        self.thresholds = {}
        for name, fn in fns.items():
            oof = oof_scores(fn, self.Xtr, self.ytr, n_splits=n_splits, seed=seed)
            self.thresholds[name] = best_threshold(self.ytr, oof, beta=1.0)

    # --- scoring -----------------------------------------------------
    def score(self, name: str, X: pd.DataFrame) -> np.ndarray:
        if name == "Isolation Forest":
            return -self.iforest.score_samples(self.scaler.transform(X[MODEL_FEATURES]))
        if name == "Random Forest":
            return self.rf.predict_proba(X[MODEL_FEATURES])[:, 1]
        if name == "Gradient Boosting":
            return self.gb.predict_proba(X[MODEL_FEATURES])[:, 1]
        raise KeyError(name)

    def score_raw_readings(self, readings: pd.DataFrame) -> pd.DataFrame:
        """Score new readings that contain the 5 raw sensor columns."""
        X = add_features(readings)
        out = readings.copy()
        for n in self.names:
            out[f"{n} score"] = self.score(n, X)
            out[f"{n} alert"] = (out[f"{n} score"] >= self.thresholds[n]).astype(int)
        return out

    def test_frame(self) -> pd.DataFrame:
        """Hold-out test rows with both detectors' scores (used for the dashboard replay)."""
        te = self.df.iloc[self.test_idx].copy()
        te = te.reset_index(drop=False).rename(columns={"index": "Row ID"})
        X = add_features(te)
        for n in self.names:
            te[f"{n} score"] = self.score(n, X)
        for c in ENGINEERED_FEATURES:
            te[c] = X[c].values
        return te


# --------------------------------------------------------------------------
# Alert helpers used by the dashboard
# --------------------------------------------------------------------------
OSF_LIMIT = {"L": 11000, "M": 12000, "H": 13000}   # tool wear x torque [min*Nm], Matzka (2020)


def diagnosis_hints(row, machine_type: str | None = None) -> str:
    """
    Rule-based 'possible cause' text for an alert. The rules are the failure
    definitions published with the AI4I 2020 dataset, so they are explanations
    of *why a reading is risky*, not outputs of the ML model.
    """
    hints = []
    power = row["Torque [Nm]"] * row["Rotational speed [rpm]"] * 2 * np.pi / 60
    dT = row["Process temperature [K]"] - row["Air temperature [K]"]
    if power < 3500 or power > 9000:
        hints.append(f"Power outside safe band ({power:,.0f} W)")
    if dT < 8.6 and row["Rotational speed [rpm]"] < 1380:
        hints.append(f"Poor heat dissipation (ΔT {dT:.1f} K at {row['Rotational speed [rpm]']:.0f} rpm)")
    wt = row["Tool wear [min]"] * row["Torque [Nm]"]
    limit = OSF_LIMIT.get(machine_type or "", 11000)
    if wt > limit:
        hints.append(f"Overstrain (wear×torque {wt:,.0f} > {limit:,})")
    if row["Tool wear [min]"] >= 200:
        hints.append(f"Tool near end of life ({row['Tool wear [min]']:.0f} min)")
    return "; ".join(hints) if hints else "No single rule triggered - unusual combination of sensors"


def severity(score: float, threshold: float, max_score: float) -> str:
    if score < threshold:
        return "Normal"
    span = max(max_score - threshold, 1e-9)
    return "Critical" if (score - threshold) / span >= 0.5 else "Warning"
