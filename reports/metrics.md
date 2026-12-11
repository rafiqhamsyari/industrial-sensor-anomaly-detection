Rows: 10000. Failures labelled in the data: 339 (3.39%). Random seed: 42.

### Isolation Forest vs the dataset's failure labels

| Setting | Flagged | Precision | Recall | F1 | ROC AUC of anomaly score |
| --- | --- | --- | --- | --- | --- |
| contamination = auto (sklearn default) | 2187 | 0.1061 | 0.6844 | 0.1837 | 0.8242 |
| contamination = failure rate in labels (uses the labels) | 339 | 0.1681 | 0.1681 | 0.1681 | 0.8242 |

### K-Means (k = 3, chosen by best silhouette on a 5,000-row sample)

| Cluster | Rows | Failures | Failure rate |
| --- | --- | --- | --- |
| 0 | 3930 | 206 | 5.24% |
| 1 | 4017 | 87 | 2.17% |
| 2 | 2053 | 46 | 2.24% |
