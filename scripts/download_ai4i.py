"""Download the AI4I 2020 dataset from the UCI repository and save it as data/raw/ai4i2020.csv.

Run once, from the repository root, on a computer with internet access:
    pip install ucimlrepo
    python scripts/download_ai4i.py

Dataset page: https://archive.ics.uci.edu/dataset/601/ai4i  (CC BY 4.0, credit the source)
If this script fails, download the file manually from that page and save it as data/raw/ai4i2020.csv.
"""
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

ds = fetch_ucirepo(id=601)
df = pd.concat([ds.data.ids, ds.data.features, ds.data.targets], axis=1)
df = df.loc[:, ~df.columns.duplicated()]
print("Columns:", list(df.columns))
print("Rows:", len(df))

out = Path("data/raw/ai4i2020.csv")
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print("Saved", out)
