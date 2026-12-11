"""Reproducible results for the AI4I 2020 part of the project.

Usage (from the repository root):
    python scripts/make_results.py
    python scripts/make_results.py --data data/raw/ai4i2020.csv --out reports

It reads the AI4I 2020 CSV, runs Isolation Forest and K-Means with a fixed random seed,
compares the output with the dataset's own 'Machine failure' labels, and writes:
    reports/metrics.json      all numbers
    reports/metrics.md        tables you can paste into the README
    reports/figures/*.png     charts you can embed in the README

IMPORTANT: this script is a helper that produces numbers anyone can reproduce.
Your own notebooks are the primary record of your work. If a number here differs
from your notebook, find out why before publishing either one, and publish only
numbers you can explain.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = ["Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
LABEL = "Machine failure"


def load(path):
    """Read the CSV and match columns by name prefix, so 'Torque [Nm]' and 'Torque' both work."""
    df = pd.read_csv(path)
    wanted = {"air temperature": FEATURES[0], "process temperature": FEATURES[1],
              "rotational speed": FEATURES[2], "torque": FEATURES[3],
              "tool wear": FEATURES[4], "machine failure": LABEL}
    rename = {}
    for col in df.columns:
        low = col.strip().lower()
        for prefix, canon in wanted.items():
            if low.startswith(prefix) and canon not in rename.values():
                rename[col] = canon
    df = df.rename(columns=rename)
    missing = [c for c in FEATURES + [LABEL] if c not in df.columns]
    if missing:
        raise SystemExit(f"Columns not found in {path}: {missing}\nFound: {list(df.columns)}")
    return df


def run_iforest(X, y, contamination, name):
    model = IsolationForest(n_estimators=100, contamination=contamination, random_state=SEED)
    pred = (model.fit_predict(X) == -1).astype(int)       # 1 = flagged as anomaly
    score = -model.score_samples(X)                        # higher = more anomalous
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "setting": name,
        "contamination": contamination,
        "flagged": int(pred.sum()),
        "true_failures_in_data": int(y.sum()),
        "true_positives": int(tp), "false_positives": int(fp),
        "false_negatives": int(fn), "true_negatives": int(tn),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "roc_auc_of_score": round(roc_auc_score(y, score), 4),
    }, pred, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/ai4i2020.csv")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    df = load(args.data)
    X = StandardScaler().fit_transform(df[FEATURES])
    y = df[LABEL].astype(int).to_numpy()
    n, fail_rate = len(df), y.mean()

    results = {"rows": int(n), "features": FEATURES, "failures": int(y.sum()),
               "failure_rate": round(float(fail_rate), 4), "random_seed": SEED}

    # --- Isolation Forest: two settings, both reported -------------------
    rows, preds, scores = [], {}, {}
    for name, c in [("contamination = auto (sklearn default)", "auto"),
                    ("contamination = failure rate in labels (uses the labels)", round(float(fail_rate), 4))]:
        r, p, s = run_iforest(X, y, c, name)
        rows.append(r); preds[name] = p; scores[name] = s
    results["isolation_forest"] = rows

    # --- K-Means: choose k by silhouette on a sample -----------------------
    ks = list(range(2, 9))
    inertia, sil = [], []
    rng = np.random.default_rng(SEED)
    idx = rng.choice(n, size=min(5000, n), replace=False)
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        inertia.append(float(km.inertia_))
        sil.append(float(silhouette_score(X[idx], km.labels_[idx])))
    best_k = ks[int(np.argmax(sil))]
    km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(X)
    df["cluster"] = km.labels_
    by_cluster = (df.groupby("cluster")[LABEL].agg(["size", "sum", "mean"])
                  .rename(columns={"size": "rows", "sum": "failures", "mean": "failure_rate"}))
    results["kmeans"] = {"k_tested": ks, "inertia": [round(v, 1) for v in inertia],
                         "silhouette": [round(v, 4) for v in sil],
                         "k_chosen_by_best_silhouette": best_k,
                         "clusters": by_cluster.round(4).reset_index().to_dict(orient="records")}

    (out / "metrics.json").write_text(json.dumps(results, indent=2))

    # --- Markdown tables to paste into the README ---------------------------
    md = [f"Rows: {n}. Failures labelled in the data: {int(y.sum())} ({fail_rate:.2%}). Random seed: {SEED}.\n",
          "### Isolation Forest vs the dataset's failure labels\n",
          "| Setting | Flagged | Precision | Recall | F1 | ROC AUC of anomaly score |",
          "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r['setting']} | {r['flagged']} | {r['precision']} | {r['recall']} | {r['f1']} | {r['roc_auc_of_score']} |")
    md += ["", f"### K-Means (k = {best_k}, chosen by best silhouette on a 5,000-row sample)\n",
           "| Cluster | Rows | Failures | Failure rate |", "| --- | --- | --- | --- |"]
    for _, r in by_cluster.reset_index().iterrows():
        md.append(f"| {int(r['cluster'])} | {int(r['rows'])} | {int(r['failures'])} | {r['failure_rate']:.2%} |")
    (out / "metrics.md").write_text("\n".join(md) + "\n")

    # --- Figures ----------------------------------------------------------------
    fig_dir = out / "figures"
    key = list(scores)[1]

    plt.figure(figsize=(7, 4))
    plt.hist(scores[key][y == 0], bins=60, alpha=0.7, label="Normal", density=True)
    plt.hist(scores[key][y == 1], bins=60, alpha=0.7, label="Labelled failure", density=True)
    plt.xlabel("Isolation Forest anomaly score (higher = more unusual)"); plt.ylabel("Density")
    plt.title("Anomaly scores: normal vs labelled failures"); plt.legend(); plt.tight_layout()
    plt.savefig(fig_dir / "iforest_score_distribution.png", dpi=150); plt.close()

    cm = confusion_matrix(y, preds[key])
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["Not flagged", "Flagged"]); plt.yticks([0, 1], ["No failure", "Failure"])
    plt.title("Isolation Forest vs failure labels"); plt.tight_layout()
    plt.savefig(fig_dir / "iforest_confusion_matrix.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].plot(ks, inertia, marker="o"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia"); ax[0].set_title("Elbow")
    ax[1].plot(ks, sil, marker="o"); ax[1].set_xlabel("k"); ax[1].set_ylabel("Silhouette"); ax[1].set_title("Silhouette")
    plt.tight_layout(); plt.savefig(fig_dir / "kmeans_k_selection.png", dpi=150); plt.close()

    plt.figure(figsize=(6, 3.8))
    plt.bar(by_cluster.index.astype(str), by_cluster["failure_rate"] * 100)
    plt.axhline(fail_rate * 100, color="red", linestyle="--", label="Overall failure rate")
    plt.xlabel("K-Means cluster"); plt.ylabel("Failure rate (%)"); plt.legend()
    plt.title("Failure rate by cluster"); plt.tight_layout()
    plt.savefig(fig_dir / "kmeans_failure_rate_by_cluster.png", dpi=150); plt.close()

    pcs = PCA(n_components=2, random_state=SEED).fit_transform(X)
    flagged = preds[key] == 1
    plt.figure(figsize=(6.5, 5))
    plt.scatter(pcs[~flagged, 0], pcs[~flagged, 1], s=4, alpha=0.3, label="Not flagged")
    plt.scatter(pcs[flagged, 0], pcs[flagged, 1], s=8, color="red", label="Flagged by Isolation Forest")
    plt.xlabel("PCA 1"); plt.ylabel("PCA 2"); plt.legend(); plt.title("Flagged readings in 2D (PCA)")
    plt.tight_layout(); plt.savefig(fig_dir / "iforest_flagged_pca.png", dpi=150); plt.close()

    print((out / "metrics.md").read_text())
    print(f"Saved metrics.json, metrics.md and 5 figures in {out}/")


if __name__ == "__main__":
    main()
