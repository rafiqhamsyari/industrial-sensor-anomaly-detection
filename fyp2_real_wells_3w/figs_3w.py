import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
A = Path("artifacts_3w"); F = A / "figures"; F.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True, "figure.dpi": 130})
res = pd.read_csv(A / "headline_unseen_wells.csv", index_col=0)
SUP = ["Gradient Boosting", "Random Forest", "Decision Tree", "SVM (RBF)", "Logistic Regression"]; ALL = SUP + ["Isolation Forest", "K-Means (distance)"]
col = lambda m: ORANGE if m in SUP else BLUE
def ci(s): a, b = s.strip("[]").split(","); return float(a), float(b)

# 1. headline
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for a, k, t in zip(ax, ["f1", "pr_auc"], ["F1 at the nested threshold", "PR-AUC (ranking quality)"]):
    v = res.loc[ALL, k].values; lo = np.array([ci(res.loc[m, k + "_ci"])[0] for m in ALL]); hi = np.array([ci(res.loc[m, k + "_ci"])[1] for m in ALL])
    y = np.arange(len(ALL))[::-1]
    a.barh(y, v, color=[col(m) for m in ALL], height=.62); a.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor="#333", capsize=3, lw=1)
    for yy, vv, hh in zip(y, v, hi): a.text(max(hh, vv) + .015, yy, f"{vv:.2f}", va="center", fontsize=9)
    a.set_yticks(y); a.set_yticklabels(ALL); a.set_title(t, fontsize=10.5); a.set_xlim(0, 1.05); a.grid(axis="y", visible=False)
fig.suptitle("Real 3W wells, tested only on wells the model never saw (bars: mean of 2 repeats, whiskers: 95% interval resampling wells)", fontsize=9.5, y=1.0)
fig.tight_layout(); fig.savefig(F / "w3_01_unseen_wells.png", bbox_inches="tight"); plt.close(fig)

# 2. protocol comparison
pc = pd.read_csv(A / "protocol_comparison_3w.csv"); ms = ["Gradient Boosting", "Random Forest", "Decision Tree"]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
for a, k, t in zip(ax, ["pr_auc", "f1"], ["PR-AUC", "F1"]):
    for i, (p, c) in enumerate([("Random windows (leaky)", GREY), ("Unseen wells (honest)", ORANGE)]):
        v = [pc[(pc.Model == m) & (pc.Protocol == p)][k].iloc[0] for m in ms]; x = np.arange(len(ms)) + (i - .5) * .38
        a.bar(x, v, .36, color=c, label=p)
        for xx, vv in zip(x, v): a.text(xx, vv + .012, f"{vv:.2f}", ha="center", fontsize=8.5)
    a.set_xticks(range(len(ms))); a.set_xticklabels(ms); a.set_title(t); a.set_ylim(0, 1.08); a.grid(axis="x", visible=False)
ax[0].legend(fontsize=8.5, loc="lower left"); fig.suptitle("The same models, two ways of splitting the data", fontsize=10.5)
fig.tight_layout(); fig.savefig(F / "w3_02_split_protocol.png", bbox_inches="tight"); plt.close(fig)

# 3. recall by event type
rc = pd.read_csv(A / "recall_by_event_3w.csv"); evs = list(dict.fromkeys(rc.Event)); mm = ["Gradient Boosting", "Random Forest", "Isolation Forest"]; cc = ["#8a4fd3", ORANGE, BLUE]
fig, ax = plt.subplots(figsize=(10.5, 4.2)); w = .26
for k, (m, c) in enumerate(zip(mm, cc)):
    v = [rc[(rc.Model == m) & (rc.Event == e)].Recall.iloc[0] for e in evs]; ax.bar(np.arange(len(evs)) + (k - 1) * w, v, w, color=c, label=m)
lab = [f"{e.split(' - ')[0]}  {e.split(' - ')[1]}\n{int(rc[rc.Event == e].Wells.iloc[0])} well(s)" for e in evs]
ax.set_xticks(range(len(evs))); ax.set_xticklabels([l.replace(" ", "\n", 2) if len(l) > 26 else l for l in lab], fontsize=7.5); ax.set_ylim(0, 1.05); ax.set_ylabel("Share of fault windows flagged")
ax.set_title("Recall by fault type on unseen wells"); ax.legend(fontsize=8.5, ncol=3); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(F / "w3_03_recall_by_event.png", bbox_inches="tight"); plt.close(fig)

# 4. per-well spread
pw = pd.read_csv(A / "per_well_3w.csv"); fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
for a, k, t in zip(ax, ["recall", "precision"], ["Recall per well (fault windows caught)", "Precision per well (alerts that were real)"]):
    for i, (m, c) in enumerate(zip(["Gradient Boosting", "Random Forest", "Decision Tree"], ["#8a4fd3", ORANGE, GREY])):
        v = pw[pw.Model == m][k].dropna().values; rs = np.random.RandomState(i); a.scatter(np.full(len(v), i) + rs.uniform(-.14, .14, len(v)), v, s=22, color=c, alpha=.85, edgecolor="white", lw=.4); a.hlines(np.median(v), i - .27, i + .27, color="#222", lw=1.6)
    a.set_xticks(range(3)); a.set_xticklabels(["Gradient\nBoosting", "Random\nForest", "Decision\nTree"]); a.set_title(t, fontsize=9.5); a.set_ylim(-.03, 1.05); a.grid(axis="x", visible=False)
fig.suptitle("Each dot is one held-out well with at least 5 fault windows; line is the median", fontsize=9.5)
fig.tight_layout(); fig.savefig(F / "w3_04_per_well.png", bbox_inches="tight"); plt.close(fig)

# 5. false alarms
fa = pd.read_csv(A / "false_alarms_3w.csv").set_index("Model").loc[ALL]
fig, ax = plt.subplots(figsize=(8.5, 3.6)); y = np.arange(len(ALL))[::-1]
ax.barh(y, fa["False alarms per well-day (288 windows)"], color=[col(m) for m in ALL], height=.6)
for yy, v in zip(y, fa["False alarms per well-day (288 windows)"]): ax.text(v + 1, yy, f"{v:.0f}", va="center", fontsize=9)
ax.set_yticks(y); ax.set_yticklabels(ALL); ax.set_xlabel("False alarms per well per day (one 5-minute window = one reading)"); ax.set_title("Alarm load on normal operation"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(F / "w3_05_false_alarms.png", bbox_inches="tight"); plt.close(fig)
print("figures ok")
