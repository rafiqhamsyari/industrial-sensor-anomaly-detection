# AI-Based Anomaly Detection in Oil & Gas Sensor Data

Final Year Project, Bachelor of Computer Science (Honours), Data Science and Computational Intelligence, International Islamic University Malaysia (IIUM).

**The main finding: how you test an AI model matters more than which model you pick.** On the real oil-well data, a model that scores almost perfectly when test windows are drawn at random from the same wells drops to near chance when it is tested on wells it has never seen.

## Status

| Stage | Status |
| --- | --- |
| FYP 1 | Done. Isolation Forest and K-Means on the AI4I 2020 dataset, with a Streamlit dashboard |
| FYP 2 | Experiments run on AI4I 2020 (5 supervised and 4 label-free methods, 5 ways of handling class imbalance) and on the Petrobras 3W real oil-well dataset (tested on wells the models never saw). Results below |

## Overview

Sensor data from industrial equipment is mostly normal readings, with failures and faults being rare. This project studies how machine learning can flag abnormal sensor behaviour early, and how to train and test such models honestly when failures are rare. In the oil and gas industry, early detection is especially important because unexpected equipment failures can result in costly production downtime, equipment damage, and serious safety hazards. By identifying abnormal patterns before they develop into critical failures, machine learning can support predictive maintenance, improve equipment reliability, and contribute to safer and more efficient industrial operations.

- **FYP 1** applied Isolation Forest and K-Means to the AI4I 2020 predictive maintenance dataset and built a Streamlit dashboard with a simulated real-time view.
- **FYP 2** follows an advisor's questions: since the data has labels, should the project use supervised classification? How should models be trained and tested on imbalanced data? How do supervised and label-free methods compare? It compares five supervised models and four label-free models on AI4I, then repeats the test on real wells from the Petrobras 3W dataset.

## Questions this project asks

1. Which algorithm detects abnormal sensor behaviour best?
2. How should models be trained and tested when failures are rare, so the results are not misleading?
3. When labels exist, how do supervised and unsupervised approaches compare?
4. Do results on synthetic machine data carry over to real oil wells?

## Datasets

| Dataset | Used in | What it is | Link and licence |
| --- | --- | --- | --- |
| AI4I 2020 Predictive Maintenance | FYP 1 and FYP 2 | 10,000 rows of synthetic milling-machine sensor readings with failure labels (339 failures, 3.39%) | https://archive.ics.uci.edu/dataset/601/ai4i, CC BY 4.0 |
| Petrobras 3W | FYP 2 | Public multivariate time series from offshore oil wells with labelled undesirable events | https://github.com/petrobras/3W, see the 3W page |

The AI4I dataset is synthetic. Neither dataset is stored in this repository (3W is very large). See `data/README.md`.

## Key findings

1. **The test protocol changed the answer more than the algorithm did.** On real wells, Random Forest scores PR-AUC 1.00 when test windows are random (neighbouring windows from the same well leak into training) and 0.20 when whole wells are held out. The share of fault windows is 18%, so a PR-AUC near 0.18 is chance level.
2. **Resampling before splitting inflates results.** On AI4I, a Random Forest that oversamples the failures first and splits afterwards reaches PR-AUC 1.00 and F1 0.999. Splitting first and oversampling only the training part gives PR-AUC 0.85 and F1 0.84.
3. **With labels, supervised models beat label-free ones on AI4I.** The four best supervised models reach test F1 of 0.76 to 0.89 (logistic regression is lower at 0.49), against 0.32 to 0.41 for the four label-free methods. Part of that gap comes from three engineered features that encode the dataset's published failure rules. With the five raw sensors only, Gradient Boosting's test PR-AUC falls from 0.90 to 0.82.
4. **Fixing class imbalance is not a free win.** For the tree ensembles, no handling or class weights matched or beat SMOTE and undersampling on PR-AUC. SMOTE and undersampling raised recall but cut precision, which means many more false alarms.
5. **Different failures need different detectors.** Gradient Boosting caught all heat-dissipation (29 of 29), power (13 of 13) and overstrain (16 of 16) failures in the test set but only 2 of 10 tool-wear failures and none of the 4 random failures. Isolation Forest caught only 4 of 29 heat-dissipation failures.
6. **On real wells, no model was reliable.** Ranking quality (ROC-AUC 0.47 to 0.57) was close to chance for all seven models, and supervised models flagged 49% to 87% of normal windows. This project does not claim a working detector for real wells.

## Approach

1. **Data and features.** AI4I: five raw sensor channels plus three engineered features (temperature difference, mechanical power, tool wear times torque), computed from sensor readings only.
2. **Split and tuning.** Stratified 80/20 split with seed 42 (8,000 training rows with 271 failures, 2,000 test rows with 68 failures). All choices (algorithm settings, imbalance strategy, alert threshold) were made by cross-validation on the training set only. Any resampling happens inside each training fold. The test set is scored once.
3. **Models.** Supervised: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM (RBF). Label-free, fitted on normal training rows only: Isolation Forest, Local Outlier Factor, One-Class SVM, K-Means (distance to the nearest normal cluster).
4. **Imbalance strategies compared:** no handling, class weights, random oversampling, random undersampling, SMOTE (own implementation in `fyp_core.py`).
5. **Metrics.** PR-AUC, ROC-AUC, precision, recall, F1 and MCC. Accuracy is not used as the headline because a model that never raises an alert is already 96.6% accurate on the test set. The test set has only 68 failures, so 95% bootstrap intervals are reported and two models are called different only if the paired interval for their difference excludes zero.
6. **Real wells (3W).** Each well recording is cut into 5-minute windows, summarised with simple statistics, and tested with 5-fold cross-validation grouped by well, so no well appears in both training and test. Details are in `fyp2_real_wells_3w/README.md`.
7. **Dashboard.** A Streamlit app that trains the detectors on start-up and lets you explore sensors, replay readings, score new readings, and view model performance.

## Results

### FYP 2, AI4I 2020: nine models on the untouched test set

Selection rule, written before looking at the test set (see the notebook): for each algorithm, take the simplest imbalance strategy whose cross-validated PR-AUC is within 0.01 of the best, then tune a small grid by 5-fold cross-validation. Alert thresholds come from out-of-fold training scores. Test set: 2,000 rows, 68 failures.

| Model | Uses labels? | PR-AUC | Precision | Recall | F1 (95% CI) | Alerts per 1,000 |
| --- | --- | --- | --- | --- | --- | --- |
| Gradient Boosting | Yes | 0.90 | 0.94 | 0.85 | 0.89 [0.83, 0.94] | 31.0 |
| Decision Tree | Yes | 0.86 | 0.89 | 0.84 | 0.86 [0.79, 0.92] | 32.0 |
| Random Forest | Yes | 0.88 | 0.90 | 0.78 | 0.83 [0.75, 0.90] | 29.5 |
| SVM (RBF) | Yes | 0.81 | 0.76 | 0.75 | 0.76 [0.67, 0.83] | 33.5 |
| Logistic Regression | Yes | 0.48 | 0.49 | 0.49 | 0.49 [0.38, 0.59] | 33.5 |
| Local Outlier Factor | No (normal rows only) | 0.39 | 0.45 | 0.37 | 0.41 [0.30, 0.51] | 27.5 |
| One-Class SVM | No (normal rows only) | 0.41 | 0.46 | 0.35 | 0.40 [0.28, 0.51] | 26.0 |
| K-Means (distance) | No (normal rows only) | 0.36 | 0.43 | 0.34 | 0.38 [0.25, 0.49] | 27.0 |
| Isolation Forest | No (normal rows only) | 0.29 | 0.31 | 0.34 | 0.32 [0.22, 0.42] | 37.0 |

Notes:
- Gradient Boosting had the highest test F1 (0.89). Random Forest had the highest cross-validated PR-AUC on the training set (0.888 against 0.880 for Gradient Boosting). With only 68 test failures and fold-to-fold spread of about 0.03, these two are close. A fresh cross-validation that did not use the test set gave Random Forest 0.883 and Gradient Boosting 0.876.
- The four label-free methods use no failure labels for training. They ask "does this look unusual?", not "is this a failure?", so lower scores are expected.
- Tuned settings and thresholds are in `fyp2_ai4i/artifacts_v3/summary_v3.json`.

![Test comparison](fyp2_ai4i/artifacts_v3/figures/v3_03_test_comparison.png)

### How imbalance handling affected cross-validated PR-AUC (training set, default settings)

| Algorithm | No handling | Class weights | Oversample | SMOTE | Undersample |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.49 | 0.45 | 0.45 | 0.44 | 0.45 |
| Decision Tree | 0.63 | 0.57 | 0.57 | 0.44 | 0.22 |
| Random Forest | 0.88 | 0.87 | 0.87 | 0.83 | 0.69 |
| Gradient Boosting | 0.86 | 0.87 | 0.88 | 0.86 | 0.69 |
| SVM (RBF) | 0.71 | 0.67 | 0.68 | 0.68 | 0.61 |

![Strategy heatmap](fyp2_ai4i/artifacts_v3/figures/v3_02_strategy_heatmap.png)

### The leakage demonstration

![Leakage demo](fyp2_ai4i/artifacts_v3/figures/v3_01_leakage_demo.png)

### Recall by failure mode (test set)

A failure can carry more than one mode. RNF (random failure) is noise by design in the dataset, so no model should be expected to catch it.

| Failure mode | Test cases | Gradient Boosting | Random Forest | Isolation Forest | K-Means |
| --- | --- | --- | --- | --- | --- |
| TWF – Tool wear failure | 10 | 2/10 | 2/10 | 2/10 | 1/10 |
| HDF – Heat dissipation failure | 29 | 29/29 | 26/29 | 4/29 | 6/29 |
| PWF – Power failure | 13 | 13/13 | 13/13 | 9/13 | 13/13 |
| OSF – Overstrain failure | 16 | 16/16 | 14/16 | 10/16 | 5/16 |
| RNF – Random failure | 4 | 0/4 | 0/4 | 0/4 | 1/4 |

![Recall by failure mode](fyp2_ai4i/artifacts_v3/figures/v3_05_recall_by_mode.png)

### Engineered features versus raw sensors (test PR-AUC)

The engineered features encode the dataset's documented failure mechanisms, which helps supervised models a lot. Both versions are reported for that reason.

| Algorithm | Engineered (8 features) | Raw (5 sensors) |
| --- | --- | --- |
| Logistic Regression | 0.45 | 0.40 |
| Decision Tree | 0.51 | 0.38 |
| Random Forest | 0.85 | 0.79 |
| Gradient Boosting | 0.90 | 0.82 |
| SVM (RBF) | 0.65 | 0.63 |

### How many normal readings are needed (cross-validated PR-AUC)

All failures are kept and normal rows are removed to reach each target ratio.

| Failure : normal ratio in training | Random Forest | Gradient Boosting | Logistic Regression |
| --- | --- | --- | --- |
| 1 : 1 | 0.72 | 0.59 | 0.46 |
| 1 : 2 | 0.76 | 0.73 | 0.48 |
| 1 : 5 | 0.84 | 0.81 | 0.49 |
| 1 : 10 | 0.87 | 0.83 | 0.49 |
| 1 : 20 | 0.88 | 0.84 | 0.50 |
| 1 : 29 (all data) | 0.88 | 0.86 | 0.50 |

![Ratio sweep](fyp2_ai4i/artifacts_v3/figures/v3_06_ratio_sweep.png)

### FYP 2, Petrobras 3W real wells: tested on wells the models never saw

Main test: 58,659 five-minute windows from 40 wells, 18.0% of windows are faults, 5-fold cross-validation grouped by well, repeated twice. Intervals come from resampling wells.

| Model | Uses labels? | ROC-AUC | PR-AUC (95% CI) | F1 (95% CI) | Normal windows flagged |
| --- | --- | --- | --- | --- | --- |
| Gradient Boosting | Yes | 0.49 | 0.19 [0.12, 0.39] | 0.30 [0.17, 0.47] | 62% |
| Random Forest | Yes | 0.54 | 0.20 [0.10, 0.45] | 0.31 [0.16, 0.55] | 49% |
| Decision Tree | Yes | 0.52 | 0.21 [0.11, 0.41] | 0.25 [0.14, 0.41] | 61% |
| SVM (RBF) | Yes | 0.47 | 0.16 [0.07, 0.31] | 0.16 [0.05, 0.28] | 53% |
| Logistic Regression | Yes | 0.53 | 0.23 [0.11, 0.43] | 0.26 [0.13, 0.38] | 87% |
| Isolation Forest | No | 0.57 | 0.26 [0.11, 0.52] | 0.36 [0.13, 0.59] | 20% |
| K-Means (distance) | No | 0.56 | 0.21 [0.10, 0.39] | 0.31 [0.13, 0.51] | 53% |

![Unseen wells](fyp2_real_wells_3w/results/figures/w3_01_unseen_wells.png)

**Same models, two ways of testing.** Random windows leak information between neighbouring windows of the same well.

| Model | PR-AUC, random windows (leaky) | PR-AUC, unseen wells (honest) | F1, random windows (leaky) | F1, unseen wells (honest) |
| --- | --- | --- | --- | --- |
| Gradient Boosting | 1.00 | 0.19 | 0.99 | 0.30 |
| Random Forest | 1.00 | 0.20 | 0.99 | 0.31 |
| Decision Tree | 0.96 | 0.21 | 0.95 | 0.25 |

![Split protocol](fyp2_real_wells_3w/results/figures/w3_02_split_protocol.png)

**Exploratory follow-up (run after seeing the result above, so treat it as a lead, not a finding).** Absolute pressures and temperatures differ from well to well. Normalising each window feature against that well's own median and spread, then using the label-free Local Outlier Factor, gave the best pooled ROC-AUC (0.70). The normalisation uses all of a well's windows, which a live system would not have, so this is not a deployable result.

| Model (per-well normalised features) | Pooled ROC-AUC | Pooled PR-AUC (95% CI) | F1 (95% CI) | Normal windows flagged |
| --- | --- | --- | --- | --- |
| Local Outlier Factor (fitted on normal windows) | 0.70 | 0.30 [0.17, 0.46] | 0.30 [0.12, 0.46] | 21% |
| Isolation Forest (fitted inside each well) | 0.65 | 0.27 [0.17, 0.39] | 0.35 [0.22, 0.43] | 37% |
| Isolation Forest (fitted on normal windows) | 0.67 | 0.25 [0.12, 0.46] | 0.34 [0.20, 0.49] | 33% |
| Random Forest | 0.58 | 0.23 [0.12, 0.37] | 0.32 [0.16, 0.46] | 58% |
| Gradient Boosting | 0.49 | 0.24 [0.10, 0.36] | 0.30 [0.15, 0.44] | 91% |

More on false alarms, recall by event type and per-well results is in `fyp2_real_wells_3w/README.md` and `fyp2_real_wells_3w/results/`.

### FYP 1, AI4I 2020: Isolation Forest and K-Means

These numbers come from `scripts/make_results.py` (random seed 42) and can be reproduced with `python scripts/make_results.py`. This was the FYP 1 setup: all 10,000 rows, five standardised sensor columns, labels used only to evaluate. It is a different setup from the FYP 2 table above (train/test split, engineered features, normal-only training), so the two sets of numbers are not directly comparable.

**Isolation Forest** (100 trees)

| Setting | Flagged | Precision | Recall | F1 | ROC AUC of anomaly score |
| --- | --- | --- | --- | --- | --- |
| contamination = auto (sklearn default) | 2,187 | 0.106 | 0.684 | 0.184 | 0.824 |
| contamination = failure rate in labels | 339 | 0.168 | 0.168 | 0.168 | 0.824 |

- The anomaly score ranks labelled failures above normal readings better than chance (ROC AUC 0.82).
- With the default setting, the model flags 2,187 readings (21.9% of the data) and catches 232 of the 339 failures (recall 0.68). About nine in ten flags are not labelled failures (precision 0.11).
- When the number of flags is set equal to the number of labelled failures, 57 of the 339 failures are found. This setting uses the failure rate from the labels, so it is a comparison only.
- Isolation Forest finds unusual readings. Many labelled failures do not look unusual in the five sensor values, so one threshold does not separate failures cleanly.

![Confusion matrix](reports/figures/iforest_confusion_matrix.png)
![Anomaly score distribution](reports/figures/iforest_score_distribution.png)
![Flagged readings in 2D](reports/figures/iforest_flagged_pca.png)

**K-Means** (k = 3, chosen by the highest silhouette score on a 5,000-row sample, about 0.26)

| Cluster | Rows | Failures | Failure rate |
| --- | --- | --- | --- |
| 0 | 3,930 | 206 | 5.24% |
| 1 | 4,017 | 87 | 2.17% |
| 2 | 2,053 | 46 | 2.24% |

- Cluster 0 has a failure rate of 5.24%, about 1.5 times the overall rate of 3.39%. Clusters 1 and 2 are near 2.2%.
- All three clusters contain failures and the silhouette score is modest, so the clusters overlap. They describe operating patterns and do not identify failures on their own.

![K selection](reports/figures/kmeans_k_selection.png)
![Failure rate by cluster](reports/figures/kmeans_failure_rate_by_cluster.png)

## Dashboard

The FYP 2 dashboard (`fyp2_ai4i/app.py`) trains Gradient Boosting, Random Forest and Isolation Forest on start-up from the AI4I CSV, using the same code as the notebook (`fyp_core.py`), so the dashboard and the notebook show the same numbers. Pages:

- **Dashboard**: summary figures, operating-envelope map, recall by failure mode, sensor explorer
- **Live Monitoring (simulation)**: replays stored readings with simulated timestamps
- **Check a Reading**: score one reading, or upload a CSV and download the scored file
- **Anomaly Logs**: alert log with severity and a possible cause, downloadable as CSV
- **Model Performance**: all models compared, with an adjustable alert threshold in the sidebar
- **About & Limitations** and **Presenter Guide**

Screenshots of the FYP 1 prototype (the earlier version of the dashboard):

![FYP 1 dashboard overview](images/fyp1_dashboard_overview.png)
![FYP 1 anomaly view](images/fyp1_anomaly_scatter.png)
![FYP 1 simulated real-time monitoring](images/fyp1_realtime_simulation.png)

## How to run

Mac or Linux:

    git clone https://github.com/rafiqshirakawa/industrial-sensor-anomaly-detection.git
    cd industrial-sensor-anomaly-detection
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python scripts/download_ai4i.py

Windows: use `python -m venv .venv` and `.venv\Scripts\activate`, then the same `pip` and `python` commands.

Then pick what to run:

    python scripts/make_results.py              # FYP 1 numbers and charts (writes to reports/)
    cd fyp2_ai4i
    python check_setup.py                       # confirms packages and data are found
    jupyter lab                                 # open Oil_Gas_FYP2_Model_Comparison_v3.ipynb, Run All
    streamlit run app.py                        # dashboard at http://localhost:8501

The notebook takes a few minutes and rewrites the files in `fyp2_ai4i/artifacts_v3/`. The real-well test needs the 3W data and is described in `fyp2_real_wells_3w/README.md`.

## Repository structure

    scripts/                 FYP 1: download_ai4i.py and make_results.py
    reports/                 FYP 1 metrics and figures
    fyp2_ai4i/               FYP 2 on AI4I: notebook, shared code (fyp_core.py), dashboard (app.py), results in artifacts_v3/
    fyp2_real_wells_3w/      FYP 2 on Petrobras 3W: code, results tables and figures
    images/                  FYP 1 dashboard screenshots used in this README
    data/                    data notes; the AI4I file goes in data/raw

## Limitations

- **The AI4I 2020 dataset is synthetic** (a milling machine, not oil and gas equipment). Results show how the methods behave on this data, not how they would perform on a real plant.
- **Rows are independent snapshots.** The AI4I models flag risky operating states. They do not forecast time to failure.
- **The test set has only 68 failures**, so the confidence intervals are wide and small differences between models are not reliable.
- **Real wells: no model was reliable.** Results are near chance on unseen wells. The per-well follow-up was exploratory and is not deployable as built.
- **Few wells per fault type.** Some 3W event types come from only one to three wells, so per-event results are fragile.
- **The 3W result tables were produced with a small custom Parquet reader** that has not yet been cross-checked against pyarrow. Rerunning the code with pyarrow (see `fyp2_real_wells_3w/README.md`) is the check.
- **The dashboard is a simulation.** It replays stored readings, is not connected to live sensors and is not deployed in production. Alerts appear on screen only.
- FYP 1 numbers come from `scripts/make_results.py`; the notebooks use a different setup.

## Roadmap

- [x] FYP 1: Isolation Forest, K-Means and dashboard on AI4I 2020
- [x] FYP 2: compare algorithms and imbalance strategies on AI4I 2020
- [x] FYP 2: test on real 3W wells that the models have not seen
- [ ] Cross-check the 3W tables by rerunning extraction with pyarrow
- [ ] A per-well baseline that uses only past data, so the normalisation idea could work live
- [ ] Alert notifications (email or messaging)

## Credits

- AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
- Petrobras 3W Project and 3W Dataset: https://github.com/petrobras/3W. Cite the paper listed on that page in your report.

## Licence

MIT. See `LICENSE`.

## Author

Rafiq Hamsyari bin Mohd Azhar. LinkedIn: https://www.linkedin.com/in/rafiq-hamsyari-303a51290/
