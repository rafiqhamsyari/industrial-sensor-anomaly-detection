import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.metrics import average_precision_score, roc_auc_score
OUT = Path("artifacts_3w")
EVENT = {1: "Abrupt increase of BSW", 2: "Spurious closure of DHSV", 3: "Severe slugging", 4: "Flow instability", 5: "Rapid productivity loss",
         6: "Quick restriction in PCK", 7: "Scaling in PCK", 8: "Hydrate in production line", 9: "Hydrate in service line"}
sc = pd.read_pickle(OUT / "oof_scores.pkl")
win = pd.read_pickle("windows.pkl")
SUP = ["Gradient Boosting", "Random Forest", "Decision Tree", "SVM (RBF)", "Logistic Regression"]; UNS = ["Isolation Forest", "K-Means (distance)"]
MODELS = SUP + UNS
main = sc[(sc.class_weight == False) | (sc.class_weight == "n/a")].copy() if sc.class_weight.dtype != bool else sc.copy()
main = sc[sc.class_weight.astype(str).isin(["False", "n/a"])].copy()
main["alert"] = (main.score >= main.thr).astype(int)

def metrics(df):
    y = df.y.values; a = df.alert.values; s = df.score.values
    tp = ((a == 1) & (y == 1)).sum(); fp = ((a == 1) & (y == 0)).sum(); fn = ((a == 0) & (y == 1)).sum(); tn = ((a == 0) & (y == 0)).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f1 = 2 * p * r / max(p + r, 1e-12)
    return dict(pr_auc=average_precision_score(y, s), roc_auc=roc_auc_score(y, s), precision=p, recall=r, f1=f1, far=fp / max(fp + tn, 1), TP=tp, FP=fp, FN=fn, TN=tn)

# ---------------------------------------------------------------- headline: mean over the two repeats, pooled over wells
rows = []
for m in MODELS:
    per = [metrics(main[(main.model == m) & (main.repeat == r)]) for r in sorted(main.repeat.unique())]
    row = {k: float(np.mean([p[k] for p in per])) for k in per[0]}; row["Model"] = m; row["Type"] = "supervised" if m in SUP else "label-free"; rows.append(row)
res = pd.DataFrame(rows).set_index("Model")

# ---------------------------------------------------------------- cluster bootstrap by well (resample wells, not windows)
rs = np.random.RandomState(7); wells = np.sort(main.well.unique()); B = 300
cache = {}
for m in MODELS:
    for r in sorted(main.repeat.unique()):
        df = main[(main.model == m) & (main.repeat == r)]
        cache[(m, r)] = {w: (df.y.values[df.well.values == w], df.score.values[df.well.values == w], df.alert.values[df.well.values == w]) for w in wells}
boot = {m: {"pr_auc": [], "f1": []} for m in MODELS}
for b in range(B):
    ws = rs.choice(wells, len(wells), replace=True)
    for m in MODELS:
        pr, f1 = [], []
        for r in sorted(main.repeat.unique()):
            y = np.concatenate([cache[(m, r)][w][0] for w in ws]); s = np.concatenate([cache[(m, r)][w][1] for w in ws]); a = np.concatenate([cache[(m, r)][w][2] for w in ws])
            if y.sum() == 0: continue
            tp = ((a == 1) & (y == 1)).sum(); fp = ((a == 1) & (y == 0)).sum(); fn = ((a == 0) & (y == 1)).sum()
            pr.append(average_precision_score(y, s)); f1.append(2 * tp / max(2 * tp + fp + fn, 1))
        boot[m]["pr_auc"].append(np.mean(pr)); boot[m]["f1"].append(np.mean(f1))
ci = lambda v: f"[{np.percentile(v, 2.5):.2f}, {np.percentile(v, 97.5):.2f}]"
res["f1_ci"] = [ci(boot[m]["f1"]) for m in res.index]; res["pr_auc_ci"] = [ci(boot[m]["pr_auc"]) for m in res.index]
res.to_csv(OUT / "headline_unseen_wells.csv")

pairs = []
for a, b in [("Gradient Boosting", "Random Forest"), ("Gradient Boosting", "Decision Tree"), ("Random Forest", "Decision Tree"), ("Random Forest", "SVM (RBF)"), ("Gradient Boosting", "SVM (RBF)"), ("Gradient Boosting", "Logistic Regression"), ("Random Forest", "Isolation Forest")]:
    for k in ("f1", "pr_auc"):
        dlt = np.array(boot[a][k]) - np.array(boot[b][k])
        pairs.append({"Model A": a, "Model B": b, "Metric": k, "Diff (A-B)": float(res.loc[a, k] - res.loc[b, k]), "95% CI": ci(dlt), "Clear?": "yes" if (np.percentile(dlt, 2.5) > 0 or np.percentile(dlt, 97.5) < 0) else "no"})
pd.DataFrame(pairs).to_csv(OUT / "paired_differences_3w.csv", index=False)

# ---------------------------------------------------------------- class-weight comparison (threshold-free)
cw = []
for m in ["Gradient Boosting", "Random Forest", "Decision Tree", "Logistic Regression", "SVM (RBF)"]:
    for flag, lab in ((False, "No handling"), (True, "Class weights")):
        d = sc[(sc.model == m) & (sc.class_weight.astype(str) == str(flag))]
        v = [average_precision_score(d[d.repeat == r].y, d[d.repeat == r].score) for r in sorted(d.repeat.unique())]
        cw.append({"Model": m, "Strategy": lab, "pr_auc": float(np.mean(v))})
pd.DataFrame(cw).to_csv(OUT / "class_weight_effect_3w.csv", index=False)

# ---------------------------------------------------------------- recall by event type, false alarms per day, per-well spread
rec = []
for m in MODELS:
    d = main[main.model == m]
    for e in sorted(EVENT):
        x = d[d.ev == e]
        if len(x): rec.append({"Model": m, "Event": f"{e} - {EVENT[e]}", "Windows": int(len(x) / len(d.repeat.unique())), "Wells": int(x.well.nunique()), "Recall": float(x.alert.mean())})
pd.DataFrame(rec).to_csv(OUT / "recall_by_event_3w.csv", index=False)

fa = []
for m in MODELS:
    d = main[(main.model == m) & (main.y == 0)]
    perwell = d.groupby("well").alert.mean()
    fa.append({"Model": m, "False-alarm rate on normal windows": float(d.alert.mean()), "False alarms per well-day (288 windows)": float(d.alert.mean() * 288),
               "Median well-day alarms": float(perwell.median() * 288), "Worst well": float(perwell.max() * 288), "Wells with >50 alarms/day": int((perwell * 288 > 50).sum())})
pd.DataFrame(fa).to_csv(OUT / "false_alarms_3w.csv", index=False)

pw = []
for m in ["Gradient Boosting", "Random Forest", "Decision Tree"]:
    d = main[main.model == m]
    for w, x in d.groupby("well"):
        if x.y.sum() >= 5: pw.append({"Model": m, "well": int(w), "fault_windows": int(x.y.sum() / len(x.repeat.unique())), "recall": float(x[x.y == 1].alert.mean()), "precision": float(x[x.alert == 1].y.mean()) if x.alert.sum() else np.nan,
                                      "pr_auc": float(average_precision_score(x.y, x.score))})
pw = pd.DataFrame(pw); pw.to_csv(OUT / "per_well_3w.csv", index=False)

# ---------------------------------------------------------------- leave-one-event-type-out style summary: how often a fault type appears in only one well
cov = win[win.y == 1].groupby("ev").agg(windows=("y", "size"), wells=("well", "nunique")).reset_index(); cov["Event"] = cov.ev.map(EVENT); cov.to_csv(OUT / "event_coverage_3w.csv", index=False)

leak = pd.read_csv(OUT / "leaky_random_split.csv")
unseen = res.loc[["Gradient Boosting", "Random Forest", "Decision Tree"], ["pr_auc", "roc_auc", "f1"]].reset_index().assign(Protocol="Unseen wells (honest)")
pd.concat([leak, unseen.rename(columns={})], ignore_index=True).to_csv(OUT / "protocol_comparison_3w.csv", index=False)
summary = {"windows": int(len(win)), "wells": int(win.well.nunique()), "fault_share": float(win.y.mean()), "normal_only_wells": int((win.groupby("well").y.sum() == 0).sum()),
           "window_seconds": 300, "files": int(win.file.nunique()), "best_by_f1": res.loc[SUP, "f1"].idxmax(), "best_by_pr_auc": res.loc[SUP, "pr_auc"].idxmax()}
json.dump(summary, open(OUT / "summary_3w.json", "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res[["Type", "pr_auc", "roc_auc", "precision", "recall", "f1", "far", "f1_ci", "pr_auc_ci"]].round(3)); print(pd.DataFrame(pairs).round(3).to_string())
print(pd.DataFrame(cw).pivot(index="Model", columns="Strategy", values="pr_auc").round(3)); print(pd.DataFrame(fa).round(3).to_string())
print(pd.read_csv(OUT / "protocol_comparison_3w.csv").round(3)); print(summary)
