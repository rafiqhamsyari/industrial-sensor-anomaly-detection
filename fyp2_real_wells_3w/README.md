# FYP 2: real oil wells (Petrobras 3W)

This folder tests every model family from the AI4I comparison on **real well recordings**, always on wells the model has never seen. The finished tables and figures are in `results/`.

Data source: https://github.com/petrobras/3W (not included here; check its licence and citation instructions).

## What the code does

| File | Purpose |
| --- | --- |
| `extract_windows.py` | Reads each well recording, cleans it, cuts it into 5-minute windows and computes features per window |
| `run_3w_lib.py` | Models, well-grouped folds and alert-threshold selection (imported by the other scripts) |
| `run_3w.py` | The main test: 5-fold cross-validation grouped by well, repeated twice |
| `analyze_3w.py` | Tables and confidence intervals (resampling wells, not windows) |
| `figs_3w.py` | Charts |
| `run_3w_perwell.py` | Exploratory follow-up: per-well normalisation and Local Outlier Factor |
| `explore_relative.py` | Exploratory follow-up: scale-free features |

## Data preparation (as coded in `extract_windows.py`)

- Each recording is cut into non-overlapping windows of 300 samples (5 minutes at one sample per second).
- 18 analog sensors and 9 valve or state channels are summarised per window by mean, standard deviation, minimum, maximum and change from first to last sample (115 features in the saved tables).
- Sensor values with an absolute value above 1e10 are failed-gauge placeholders and are set to missing. Missing values are median-filled inside the model pipelines (Gradient Boosting handles them natively).
- A window is dropped if fewer than half of its samples are labelled, if it touches a transient period, or if it is mixed (neither clearly normal nor mostly fault). A window counts as a fault if at least half of its labelled samples are in a fault class.
- Result: 58,659 windows from 40 wells, 18.0% fault windows, 12 wells with normal data only, 9 fault event types.

## Testing protocol

1. **Wells-held-out folds.** Five folds in which no well appears in both training and test data. Wells with and without faults are spread across folds. Repeated with two random seeds.
2. **Threshold chosen without the test wells.** The alert threshold (maximum F1) comes from a 3-fold, well-grouped cross-validation inside the training wells only.
3. **Label-free models** (Isolation Forest, K-Means) are fitted on normal training windows only.
4. **SVM** is trained on a random subsample of 6,000 training windows because it scales poorly.
5. **Confidence intervals** come from resampling wells.
6. **Chance level.** With 18% fault windows, a PR-AUC near 0.18 and a ROC-AUC near 0.50 mean no useful ranking.

## What the results say

See `results/headline_unseen_wells.csv` and the main README for the table. In short:

- All seven models ranked fault windows only slightly better than chance on unseen wells (ROC-AUC 0.47 to 0.57).
- Supervised models flagged 49% to 87% of normal windows. Isolation Forest flagged 20%.
- The same models tested on random windows scored PR-AUC 0.96 to 1.00. The difference is information leaking between neighbouring windows of the same well.
- Differences between most models are within the confidence intervals (`results/paired_differences_3w.csv`).
- Class weights did not help consistently (`results/class_weight_effect_3w.csv`).
- Per-event recall (`results/recall_by_event_3w.csv`) varies a lot, but several event types come from only one to three wells, so those numbers are fragile (`results/event_coverage_3w.csv`).

## Honest caveats

- **Verification still to do.** The tables in `results/` were produced with a small custom Parquet reader because a Parquet library was not available in that environment. It has not yet been cross-checked against pyarrow. To check, run the steps below with pyarrow and compare your tables with `results/`. If they differ, trust your fresh run.
- The per-well normalisation and scale-free experiments were run **after** seeing the main result, so they are leads, not findings. The per-well baseline uses all of a well's windows, which a live system would not have.
- The within-well AUC table covers only the wells that contain both normal and fault windows.

## How to reproduce

From this folder, with the 3W dataset downloaded locally (the folder that contains the numbered sub-folders):

    pip install -r requirements.txt
    export W3_DATASET="/path/to/3W/dataset"
    python extract_windows.py 4        # writes windows.pkl (4 worker processes)
    python run_3w.py                   # main test, about 12 minutes
    python analyze_3w.py
    python figs_3w.py
    python run_3w_perwell.py           # exploratory follow-up

Outputs go to a new folder called `artifacts_3w/`. Do not commit `windows.pkl`, `artifacts_3w/` or the raw data.

## Figures

![Recall by event type](results/figures/w3_03_recall_by_event.png)
![Per-well results](results/figures/w3_04_per_well.png)
![False alarms](results/figures/w3_05_false_alarms.png)
