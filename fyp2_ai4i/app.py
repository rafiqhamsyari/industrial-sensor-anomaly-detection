"""
AI-Based Anomaly Detection in Oil & Gas Sensor Data  -  Streamlit dashboard (v2)
Run:  streamlit run app.py

The dashboard trains its two detectors on start-up from data/ai4i2020.csv using
fyp_core.py (same code as the notebook), so there is no stale results CSV to keep
in sync and no hard-coded folder path.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import fyp_core as core

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART3 = HERE / "artifacts_v3"

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titleweight": "bold", "legend.frameon": False,
})

st.set_page_config(page_title="Oil & Gas Anomaly Detection", page_icon="🛢️", layout="wide")


# ----------------------------------------------------------------------------
# Data & models (cached)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Training detectors (about 10-15 s the first time)...")
def get_bundle() -> core.DetectorBundle:
    return core.DetectorBundle(core.load_data())


@st.cache_data
def get_test_frame(_bundle) -> pd.DataFrame:
    tf = _bundle.test_frame()
    # SIMULATED clock: one reading per minute. AI4I has no real timestamps.
    tf["Simulated time"] = pd.date_range("2026-01-01 08:00", periods=len(tf), freq="min")
    return tf


try:
    bundle = get_bundle()
except FileNotFoundError:
    st.error("Dataset not found. Put `ai4i2020.csv` in the `data/` folder next to app.py.")
    st.stop()
tf = get_test_frame(bundle)
SENSORS = core.RAW_FEATURES


def fig_to_st(fig):
    st.pyplot(fig)
    plt.close(fig)      # v1 never closed figures -> memory grew during the simulation


# ----------------------------------------------------------------------------
# Sidebar: navigation + global detector settings
# ----------------------------------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select page", [
    "Dashboard", "Live Monitoring (simulation)", "Check a Reading", "Anomaly Logs", "Model Performance", "About & Limitations", "Presenter Guide",
])
st.sidebar.markdown("---")
st.sidebar.subheader("Detector settings")
model_name = st.sidebar.selectbox(
    "Detector", list(bundle.names),
    help="Gradient Boosting and Random Forest are supervised (use failure labels). Isolation Forest is the label-free baseline (trained on normal data only).",
)
score_col = f"{model_name} score"
default_thr = bundle.thresholds[model_name]
lo, hi = float(tf[score_col].min()), float(tf[score_col].max())
thr = st.sidebar.slider(
    "Alert threshold", min_value=round(lo, 3), max_value=round(hi, 3), value=float(round(default_thr, 3)), step=0.005,
    help="Lower = more sensitive (more alerts, more false alarms). Default is tuned on training data only.",
)
tf["alert"] = (tf[score_col] >= thr).astype(int)
st.sidebar.info("FYP: AI-Based Anomaly Detection in Oil & Gas Sensor Data\n\nData: AI4I 2020 (synthetic CNC-machine data used as a proxy for rotating equipment).")

y_true = tf[core.LABEL].values
m = core.evaluate_at(y_true, tf[score_col].values, thr)


def explain(which: str):
    """Collapsible 'how to explain this page' box so the presenter always has the talking points on screen."""
    n_fail = int(y_true.sum()); alerts = m["TP"] + m["FP"]
    base = f"{1 - y_true.mean():.1%}"
    pts = {
        "Dashboard": [
            f"Start with the cards: **{model_name}** at threshold {thr:.3f} raises {alerts} alerts and catches {m['TP']} of {n_fail} failures ({m['recall']:.0%}), with {m['FP']} false alarms.",
            f"Say why accuracy is not the headline: never alerting is already {base} accurate.",
            "The speed-torque map shows where caught failures, missed failures and false alarms sit. Most misses lie inside the normal cloud, so no single sensor shows them.",
            "The recall table splits results by failure type. Isolation Forest is weak on heat dissipation; switch the sidebar to Random Forest to show the difference.",
        ],
        "Live Monitoring (simulation)": [
            "Say first that this replays held-out readings one by one; it is a simulation of monitoring, not a plant connection.",
            "Each reading is scored on its own. A reading is an alert when its score reaches the dashed threshold line.",
            "Severity is Critical when the score is more than halfway from the threshold to the highest score in the test set, otherwise Warning.",
            "'Reveal ground truth' shows caught, missed and false alarms. A real plant would not have this until after inspection, so untick it to show the operator's view.",
        ],
        "Check a Reading": [
            "This scores new data with the same trained detector: enter one reading or upload a CSV of the five sensors.",
            "The 'possible cause' text uses the failure rules published with the dataset. It explains why a reading looks risky; it is not the model's own reasoning.",
            "Try a reading with torque or speed pushed to an extreme to show a Critical alert, then a typical reading to show Normal.",
        ],
        "Anomaly Logs": [
            "The log is what an operator would review: severity, score, sensor values and a possible cause for each alert.",
            "Filter by outcome to separate confirmed failures from false alarms. 'Confirmed' uses the dataset label, which a plant would only know after inspection.",
            f"At this threshold {m['FP']} of {alerts} alerts are false alarms. Use that to explain why the threshold is an operating decision.",
        ],
        "Model Performance": [
            f"Read the cards for {model_name}: precision {m['precision']:.2f}, recall {m['recall']:.2f}, F1 {m['f1']:.2f}. These are on the hold-out test set only.",
            "PR-AUC is compared with the random-guess level shown beside it, which is the failure rate. ROC-AUC alone looks flattering on rare events.",
            "The all-models table comes from the notebook. LOF and One-Class SVM edge out Isolation Forest, and the supervised models are far ahead because they use labels. Say this before anyone asks.",
        ],
        "About & Limitations": [
            "Read the limitations aloud once: proxy data, snapshots not a time series, simulated live feed, small test set, on-screen alerts only.",
            "Next step to mention: validate on the Petrobras 3W real oil-well dataset.",
        ],
    }
    with st.expander("How to explain this page"):
        for t in pts.get(which, []):
            st.markdown(f"- {t}")


def status_banner(n_alerts: int, total: int):
    rate = n_alerts / max(total, 1)
    if n_alerts == 0:
        st.success("✅ Status: NORMAL - no alerts at the current threshold.")
    elif rate > 0.10:
        st.error(f"🚨 Status: CRITICAL - {rate:.1%} of readings are flagged. Threshold may be too sensitive.")
    else:
        st.warning(f"⚠️ Status: WARNING - {n_alerts} alerts ({rate:.1%} of readings).")


# ----------------------------------------------------------------------------
# 1. DASHBOARD
# ----------------------------------------------------------------------------
if page == "Dashboard":
    st.title("Oil & Gas Anomaly Detection Dashboard")
    explain("Dashboard")
    st.caption(f"Hold-out test set ({len(tf):,} readings the model has never seen) · detector: **{model_name}** · threshold {thr:.3f}")

    c = st.columns(5)
    c[0].metric("Readings", f"{len(tf):,}")
    c[1].metric("Alerts raised", f"{m['TP'] + m['FP']:,}", f"{m['alerts_per_1000'] / 10:.1f}% of readings", delta_color="off")
    c[2].metric("Failures caught (recall)", f"{m['recall']:.0%}", f"{m['TP']} of {m['TP'] + m['FN']}", delta_color="off")
    c[3].metric("Alert precision", f"{m['precision']:.0%}", f"{m['FP']} false alarms", delta_color="off")
    c[4].metric("F1-score", f"{m['f1']:.2f}")
    status_banner(m["TP"] + m["FP"], len(tf))

    st.caption("Accuracy is deliberately not the headline: 96.6% of readings are normal, so a system that never alerts is already 96.6% 'accurate'.")
    st.divider()

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Operating-envelope map")
        cat = np.select([(tf.alert == 1) & (y_true == 1), (tf.alert == 1) & (y_true == 0), (tf.alert == 0) & (y_true == 1)],
                        ["TP", "FP", "FN"], "TN")
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        style = {"TN": (BLUE, 5, .25, "Normal, no alert"), "FP": (ORANGE, 28, 1, "False alarm"),
                 "FN": (INK, 28, 1, "Failure missed"), "TP": (AQUA, 34, 1, "Failure caught")}
        for k in ["TN", "FP", "FN", "TP"]:
            col, s, a, lab = style[k]
            mk = cat == k
            ax.scatter(tf.loc[mk, SENSORS[2]], tf.loc[mk, SENSORS[3]], s=s, alpha=a, color=col,
                       edgecolor="white", linewidth=.4 if k != "TN" else 0, label=f"{lab} ({mk.sum()})")
        ax.set_xlabel("Rotational speed [rpm]"); ax.set_ylabel("Torque [Nm]"); ax.legend(markerscale=1.2)
        fig_to_st(fig)
    with right:
        st.subheader("Recall by failure mode")
        rows = []
        for mo in core.FAILURE_MODES:
            mk = tf[mo].values == 1
            rows.append({"Mode": f"{mo} - {core.FAILURE_MODE_NAMES[mo]}", "Cases": int(mk.sum()),
                         "Caught": int(tf.loc[mk, "alert"].sum()), "Recall": tf.loc[mk, "alert"].mean() if mk.any() else np.nan})
        st.dataframe(pd.DataFrame(rows).style.format({"Recall": "{:.0%}"}), hide_index=True)
        st.caption("RNF (random failure) cannot be predicted from sensors by design of the dataset.")

    st.divider()
    st.subheader("Sensor explorer")
    t1, t2 = st.tabs(["Single sensor", "Compare sensors (standardised)"])
    with t1:
        sensor = st.selectbox("Sensor", SENSORS + core.ENGINEERED_FEATURES)
        fig, ax = plt.subplots(figsize=(11, 3.4))
        ax.plot(tf.index, tf[sensor], color=BLUE, lw=.8)
        a = tf[tf.alert == 1]
        ax.scatter(a.index, a[sensor], s=22, color=ORANGE, edgecolor="white", linewidth=.5, zorder=3, label="Alert")
        ax.set_xlabel("Test-set reading # (order in dataset)"); ax.set_ylabel(sensor); ax.legend()
        fig_to_st(fig)
        st.caption("Rows of AI4I are independent snapshots; only the temperatures and tool wear change smoothly with row order.")
    with t2:
        chosen = st.multiselect("Sensors (max 3 keeps the chart readable)", SENSORS, default=SENSORS[:1] + SENSORS[3:4], max_selections=3)
        if chosen:
            fig, ax = plt.subplots(figsize=(11, 3.4))
            for col, s in zip(chosen, [BLUE, ORANGE, AQUA]):
                z = (tf[col] - tf[col].mean()) / tf[col].std()
                ax.plot(tf.index, z, lw=.8, color=s, label=col)
            ax.set_ylabel("z-score (same axis for all)"); ax.set_xlabel("Test-set reading #"); ax.legend(ncol=3)
            fig_to_st(fig)
        else:
            st.info("Select at least one sensor.")

# ----------------------------------------------------------------------------
# 2. LIVE MONITORING (replay of the hold-out test set)
# ----------------------------------------------------------------------------
elif page == "Live Monitoring (simulation)":
    st.title("Live Monitoring (simulation)")
    explain("Live Monitoring (simulation)")
    st.info("This **replays** held-out readings one by one to demonstrate how alerts would appear on a live feed. "
            "It is a simulation, not a connection to real sensors. Changing any control while it runs stops the replay.")
    c1, c2, c3, c4 = st.columns(4)
    n_read = c1.slider("Readings to replay", 50, min(1000, len(tf)), 200, step=50)
    start_at = c2.slider("Start at reading #", 0, max(len(tf) - n_read, 0), 0, step=10)
    delay = c3.slider("Delay per reading (s)", 0.0, 1.0, 0.15, step=0.05)
    window = c4.slider("Chart window", 30, 200, 80, step=10)
    sensor = st.selectbox("Sensor on live chart", SENSORS, index=3)
    reveal = st.checkbox("Reveal ground truth (not available in a real plant)", value=True)

    if st.button("▶ Start simulation"):
        max_s = float(tf[score_col].max())
        prog = st.progress(0.0)
        banner, kpi, chart, feed = st.empty(), st.empty(), st.empty(), st.empty()
        seen, alerts = 0, []
        tp = fp = fn = 0
        for step, i in enumerate(range(start_at, start_at + n_read)):
            row = tf.iloc[i]
            seen += 1
            is_alert = bool(row[score_col] >= thr)
            truth = int(row[core.LABEL])
            tp += is_alert and truth == 1
            fp += is_alert and truth == 0
            fn += (not is_alert) and truth == 1
            sev = core.severity(float(row[score_col]), thr, max_s)
            if is_alert:
                hint = core.diagnosis_hints(row, row["Type"])
                alerts.append({"Time (simulated)": row["Simulated time"].strftime("%H:%M"), "Reading #": i, "Severity": sev,
                               "Score": round(float(row[score_col]), 3), "Possible cause": hint})
                st.toast(f"{'🚨' if sev == 'Critical' else '⚠️'} {sev} alert at reading #{i}")
            with banner.container():
                if is_alert:
                    st.error(f"🚨 {sev.upper()} ALERT - reading #{i} · score {row[score_col]:.3f} ≥ threshold {thr:.3f}")
                else:
                    st.success(f"✅ Normal - reading #{i} · score {row[score_col]:.3f}")
            with kpi.container():
                k = st.columns(5)
                k[0].metric("Readings seen", seen)
                k[1].metric("Alerts", len(alerts))
                if reveal:
                    k[2].metric("Failures caught", int(tp)); k[3].metric("False alarms", int(fp)); k[4].metric("Failures missed", int(fn))
                else:
                    k[2].metric("Alert rate", f"{len(alerts) / seen:.1%}")
            w = tf.iloc[max(start_at, i - window + 1): i + 1]
            fig, ax = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
            ax[0].plot(w.index, w[sensor], color=BLUE, lw=1)
            wa = w[w[score_col] >= thr]
            ax[0].scatter(wa.index, wa[sensor], s=26, color=ORANGE, edgecolor="white", linewidth=.5, zorder=3, label="Alert")
            ax[0].set_ylabel(sensor); ax[0].legend(loc="upper left")
            ax[1].plot(w.index, w[score_col], color=MUTED, lw=1)
            ax[1].axhline(thr, color=ORANGE, ls="--", lw=1); ax[1].text(w.index[0], thr, " threshold", va="bottom", color=ORANGE, fontsize=8)
            ax[1].set_ylabel("Anomaly score"); ax[1].set_xlabel("Reading #")
            with chart.container():
                fig_to_st(fig)
            if alerts:
                feed.dataframe(pd.DataFrame(alerts).tail(8).iloc[::-1], hide_index=True)
            prog.progress((step + 1) / n_read)
            time.sleep(delay)
        st.success(f"Simulation finished: {seen} readings, {len(alerts)} alerts.")
        if alerts:
            st.download_button("Download this session's alerts (CSV)", pd.DataFrame(alerts).to_csv(index=False), "session_alerts.csv", "text/csv")

# ----------------------------------------------------------------------------
# 3. CHECK A READING (live scoring of new data)
# ----------------------------------------------------------------------------
elif page == "Check a Reading":
    st.title("Check a Reading")
    explain("Check a Reading")
    st.write("Score a new sensor reading (or a whole CSV) with the trained detectors - this is the 'Detect Anomalies' use case running on data the model has not seen.")
    tab1, tab2 = st.tabs(["Single reading", "Upload CSV"])
    ref = bundle.df
    with tab1:
        with st.form("single"):
            a, b, c3 = st.columns(3)
            air = a.number_input("Air temperature [K]", 290.0, 310.0, float(ref[SENSORS[0]].median()), 0.1)
            proc = b.number_input("Process temperature [K]", 300.0, 320.0, float(ref[SENSORS[1]].median()), 0.1)
            mtype = c3.selectbox("Product type (L/M/H)", ["L", "M", "H"], index=1)
            d, e, f = st.columns(3)
            rpm = d.number_input("Rotational speed [rpm]", 1000, 3000, int(ref[SENSORS[2]].median()), 10)
            torque = e.number_input("Torque [Nm]", 0.0, 100.0, float(ref[SENSORS[3]].median()), 0.5)
            wear = f.number_input("Tool wear [min]", 0, 300, int(ref[SENSORS[4]].median()), 1)
            go = st.form_submit_button("Check reading")
        if go:
            r = pd.DataFrame([{SENSORS[0]: air, SENSORS[1]: proc, SENSORS[2]: rpm, SENSORS[3]: torque, SENSORS[4]: wear}])
            out = bundle.score_raw_readings(r).iloc[0]
            cols = st.columns(2)
            for col, n in zip(cols, bundle.names):
                with col:
                    st.subheader(n)
                    s, t = float(out[f"{n} score"]), bundle.thresholds[n]
                    st.metric("Anomaly score", f"{s:.3f}", f"threshold {t:.3f}", delta_color="off")
                    if s >= t:
                        st.error("🚨 ANOMALY - inspect this machine")
                    else:
                        st.success("✅ Normal")
            st.write("**Possible cause (rule-based hint from the dataset's failure definitions):** " + core.diagnosis_hints(r.iloc[0], mtype))
    with tab2:
        st.caption(f"CSV must contain these columns: {', '.join(SENSORS)}")
        up = st.file_uploader("Sensor CSV", type="csv")
        if up is not None:
            new = pd.read_csv(up)
            missing = [c for c in SENSORS if c not in new.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                for c in SENSORS:
                    new[c] = pd.to_numeric(new[c], errors="coerce")
                bad = new[SENSORS].isna().any(axis=1).sum()
                if bad:
                    st.warning(f"{bad} rows with non-numeric/missing values were dropped.")
                new = new.dropna(subset=SENSORS).reset_index(drop=True)
                scored = bundle.score_raw_readings(new)
                st.write(f"Scored {len(scored):,} rows · " + " · ".join(f"{n} alerts: {int(scored[n + ' alert'].sum())}" for n in bundle.names))
                st.dataframe(scored.head(500))
                st.download_button("Download scored CSV", scored.to_csv(index=False), "scored_readings.csv", "text/csv")

# ----------------------------------------------------------------------------
# 4. ANOMALY LOGS
# ----------------------------------------------------------------------------
elif page == "Anomaly Logs":
    st.title("Anomaly Logs")
    explain("Anomaly Logs")
    max_s = float(tf[score_col].max())
    logs = tf[tf.alert == 1].copy()
    logs["Severity"] = [core.severity(s, thr, max_s) for s in logs[score_col]]
    logs["Possible cause"] = [core.diagnosis_hints(r, r["Type"]) for _, r in logs.iterrows()]
    logs["Confirmed failure?"] = np.where(logs[core.LABEL] == 1, "Yes", "No (false alarm)")
    c1, c2 = st.columns(2)
    sev = c1.multiselect("Severity", ["Warning", "Critical"], default=["Warning", "Critical"])
    conf = c2.multiselect("Outcome", ["Yes", "No (false alarm)"], default=["Yes", "No (false alarm)"])
    view = logs[logs["Severity"].isin(sev) & logs["Confirmed failure?"].isin(conf)]
    st.write(f"**{len(view)}** of {len(logs)} alerts shown · detector **{model_name}** · threshold {thr:.3f}")
    show = view[["Row ID", "Simulated time", "Severity", score_col, "Type"] + SENSORS + ["Possible cause", "Confirmed failure?"]].rename(columns={score_col: "Score"})
    st.dataframe(show.sort_values("Score", ascending=False), hide_index=True)
    st.download_button("Download anomaly log (CSV)", show.to_csv(index=False), "anomaly_log.csv", "text/csv")
    st.caption("Timestamps are simulated (1 reading/minute) because the AI4I dataset has no real timestamps. "
               "'Confirmed failure?' uses the dataset label, which a real plant would only know after inspection.")

# ----------------------------------------------------------------------------
# 5. MODEL PERFORMANCE
# ----------------------------------------------------------------------------
elif page == "Model Performance":
    st.title("Model Performance")
    explain("Model Performance")
    st.write(f"Metrics below are computed on the **hold-out test set** ({len(tf):,} readings, {int(y_true.sum())} failures) for the detector and threshold chosen in the sidebar.")
    c = st.columns(6)
    c[0].metric("Precision", f"{m['precision']:.2f}"); c[1].metric("Recall", f"{m['recall']:.2f}")
    c[2].metric("F1", f"{m['f1']:.2f}"); c[3].metric("MCC", f"{m['mcc']:.2f}")
    c[4].metric("Balanced acc.", f"{m['balanced_accuracy']:.2f}"); c[5].metric("Accuracy", f"{m['accuracy']:.3f}")
    ti = core.threshold_free(y_true, tf[score_col].values)
    st.write(f"ROC-AUC **{ti['roc_auc']:.3f}** · PR-AUC **{ti['pr_auc']:.3f}** (random guess ≈ {y_true.mean():.3f}) · do-nothing accuracy = **{1 - y_true.mean():.3f}**")
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    cc1, cc2 = st.columns([1, 2])
    with cc1:
        fig, ax = plt.subplots(figsize=(3.8, 3.4))
        ax.imshow(cm, cmap="Blues"); ax.grid(False)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else INK, fontsize=12)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Anomaly"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Failure"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
        fig_to_st(fig)
    with cc2:
        from sklearn.metrics import precision_recall_curve
        p, r, t = precision_recall_curve(y_true, tf[score_col].values)
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(r, p, color=BLUE, lw=2); ax.scatter([m["recall"]], [m["precision"]], s=60, color=ORANGE, zorder=3, label="current threshold")
        ax.axhline(y_true.mean(), color=MUTED, ls="--", lw=1); ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall curve"); ax.legend()
        fig_to_st(fig)

    st.subheader("All models compared (default thresholds, hold-out test)")
    csv = ART3 / "final_test_metrics.csv" if (ART3 / "final_test_metrics.csv").exists() else ART / "test_metrics.csv"
    if csv.exists():
        mt = pd.read_csv(csv, index_col=0)
        keep = ["Type", "roc_auc", "pr_auc", "precision", "recall", "f1", "mcc", "TP", "FP", "FN"]
        st.dataframe(mt[keep].round(3))
        st.caption("Produced by the v3 notebook (five supervised algorithms and four label-free ones, thresholds fixed on training data). Supervised models need labelled failures; label-free ones do not.")
    else:
        st.info("Run the notebook once to create `artifacts/test_metrics.csv` and the report figures.")
    figs = [("test_roc_pr.png", "ROC and precision-recall curves"), ("test_recall_by_mode.png", "Recall by failure mode"),
            ("test_permutation_importance.png", "Permutation feature importance")]
    for fname, cap in figs:
        if (ART / "figures" / fname).exists():
            with st.expander(cap):
                st.image(str(ART / "figures" / fname))

# ----------------------------------------------------------------------------
# 7. PRESENTER GUIDE
# ----------------------------------------------------------------------------
elif page == "Presenter Guide":
    st.title("Presenter Guide")
    st.caption("A talk track for the viva, about 12 minutes. Numbers update with the detector and threshold chosen in the sidebar.")
    _mt = ART3 / "final_test_metrics.csv" if (ART3 / "final_test_metrics.csv").exists() else ART / "test_metrics.csv"
    mt = pd.read_csv(_mt, index_col=0) if _mt.exists() else None
    n_fail = int(y_true.sum()); base = 1 - y_true.mean()
    g1, g2, g3, g4 = st.tabs(["1. Story and data", "2. Results", "3. Demo order", "4. Questions"])
    with g1:
        st.subheader("Story (1 min)")
        st.markdown(f"""
- Failures are rare: only about {y_true.mean():.1%} of test readings. A detector that never alerts is already **{base:.1%}** accurate, so accuracy is not the headline metric.
- Be upfront that version 1 was trained and scored on the same 10,000 rows. Version 2 uses a stratified 80/20 split, cross-validation on training data, thresholds tuned on out-of-fold training scores, and a test set opened once.
- The data is synthetic CNC-machine data used as a proxy for oil and gas rotating equipment; readings are independent snapshots.
""")
    with g2:
        st.subheader("Results (3 min)")
        if mt is not None:
            st.dataframe(mt[["Type", "roc_auc", "pr_auc", "precision", "recall", "f1", "TP", "FP", "FN"]].round(3))
            if_f1 = mt.loc["Isolation Forest", "f1"]; best_u = mt[mt["Type"] == "unsupervised"]["f1"].idxmax()
            st.markdown(f"""
- Isolation Forest F1 is **{if_f1:.2f}** on unseen data. The best unsupervised model is **{best_u}** at {mt.loc[best_u, 'f1']:.2f}; say so plainly.
- Gradient Boosting reaches **{mt.loc['Gradient Boosting', 'f1']:.2f}** and Random Forest **{mt.loc['Random Forest', 'f1']:.2f}** (tied in cross-validation): supervised models win clearly, partly because the dataset creates failures from fixed rules.
- Isolation Forest catches most power and overstrain failures but few heat-dissipation failures, because that failure needs two sensors together (low temperature difference and low speed).
""")
        else:
            st.info("Run the notebook first so artifacts/test_metrics.csv exists.")
        st.markdown(f"**Current selection:** {model_name} at threshold {thr:.3f} gives {m['TP']} of {n_fail} failures caught, {m['FP']} false alarms, {m['FN']} missed. Move the sidebar slider while you explain the trade-off.")
    with g3:
        st.subheader("Demo order (3 min)")
        st.markdown("""
1. **Dashboard**: cards, speed-torque map, recall by failure type.
2. **Live Monitoring**: start the replay, then reveal and hide ground truth.
3. **Check a Reading**: score one reading and show the severity and possible cause.
4. **Anomaly Logs**: filter by severity and outcome.
5. **Model Performance**: switch to Random Forest and compare.
6. **About & Limitations**: read the limits aloud.
""")
    with g4:
        st.subheader("Likely examiner questions")
        qa = [
            ("Why not report accuracy?", f"Never alerting scores {base:.1%}. I report PR-AUC, recall, precision and F1 against that baseline."),
            ("What was wrong with version 1?", "It was trained and scored on the same data, so its numbers were not a test of unseen readings."),
            ("Why use Isolation Forest if it is not the best?", "It was the proposal's primary method, trains fast and scores new readings cheaply. LOF and One-Class SVM are slightly better here, but with only 68 test failures the gaps are within noise."),
            ("Why is Random Forest so much better?", "It uses failure labels, and this dataset's failures follow fixed rules on the same features. Real plants rarely have enough labelled failures."),
            ("Is it oil and gas data? Is it real-time?", "No: synthetic CNC data as a proxy, and the live page replays stored readings. Validation on the 3W oil-well dataset is next."),
            ("How was the threshold chosen?", "On out-of-fold training scores, maximising F1. The test set was not used. The sidebar slider shows how the choice trades alerts against misses."),
        ]
        for q, a in qa:
            with st.expander(q):
                st.write(a)

# ----------------------------------------------------------------------------
# 6. ABOUT
# ----------------------------------------------------------------------------
else:
    st.title("About & Limitations")
    explain("About & Limitations")
    st.write("""
**AI-Based Anomaly Detection in Oil & Gas Sensor Data** - Final Year Project (Bachelor of Computer Science, IIUM).
The system learns what *normal* machine operation looks like and raises alerts for readings that deviate from it.
""")
    st.subheader("How it works")
    st.code("""AI4I 2020 sensor data (10,000 readings)
   -> 80/20 stratified split (test set never used for tuning)
   -> feature engineering (temp. difference, power, wear x torque)
   -> Isolation Forest (unsupervised, trained on normal data) + Random Forest (supervised reference)
   -> alert threshold tuned on out-of-fold training scores
   -> dashboard: live replay, alert log, model performance, scoring of new readings""")
    st.subheader("Limitations - read before quoting any number")
    st.markdown("""
- **Proxy data.** AI4I 2020 is *synthetic* data of a CNC milling machine, not oil & gas equipment. Results show the method works on this data; they are **not** evidence of performance on a real plant.
- **Snapshots, not time series.** Each row is independent, so the system flags risky operating states; it does **not** forecast time-to-failure (no remaining-useful-life model).
- **Simulation.** 'Live monitoring' replays stored readings. Timestamps are simulated.
- **Small test set.** Only 68 failures in the hold-out set, so metrics carry wide confidence intervals (see report).
- **Unsupervised ≠ labelled.** Isolation Forest finds *rare* readings, which are not always *failing* readings; the supervised reference shows how much labels help.
- **Alerts are on-screen only.** E-mail/SMS/Telegram notification is future work.
""")
    st.subheader("Technology")
    st.write("Python · Streamlit · pandas · scikit-learn · matplotlib")
