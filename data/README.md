# Data

## AI4I 2020 Predictive Maintenance Dataset

- Page: https://archive.ics.uci.edu/dataset/601/ai4i
- Licence: CC BY 4.0, so sharing is allowed with credit.
- Synthetic data of 10,000 rows. Not data from a real plant.
- Run `python scripts/download_ai4i.py` from the repository root. It saves `data/raw/ai4i2020.csv`. The FYP 2 code finds this file automatically. If the download fails, get the CSV from the page above and save it as `data/raw/ai4i2020.csv`.

## Petrobras 3W Dataset (FYP 2, real wells)

- Page: https://github.com/petrobras/3W
- Very large. Not stored in this repository. Download it from that page into a local folder outside the repository, then set `W3_DATASET` as described in `fyp2_real_wells_3w/README.md`.
- Read the licence and citation instructions on that page before you publish results from it.

Never commit files over 100 MB.
