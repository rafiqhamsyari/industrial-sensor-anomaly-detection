"""Petrobras 3W real wells -> 5-minute window features (needs pyarrow to read the Parquet files).

Usage:  export W3_DATASET=/path/to/3W/dataset   (the folder that contains the numbered sub-folders 0..9)
        python extract_windows.py 4              (4 = worker processes)
Writes windows.pkl in the current folder.
"""
import numpy as np, pandas as pd, json, subprocess, sys, re, os, glob
from multiprocessing import Pool
WIN = 300
ANALOG = ["ABER-CKGL","ABER-CKP","P-ANULAR","P-JUS-BS","P-JUS-CKGL","P-JUS-CKP","P-MON-CKGL","P-MON-CKP","P-MON-SDV-P","P-PDG","PT-P","P-TPT","QBS","QGL","T-JUS-CKP","T-MON-CKP","T-PDG","T-TPT"]
STATE = ["ESTADO-DHSV","ESTADO-M1","ESTADO-M2","ESTADO-PXO","ESTADO-SDV-GL","ESTADO-SDV-P","ESTADO-W1","ESTADO-W2","ESTADO-XO"]

def load_columns(path):
    """Return (column names, array [columns x rows] of float64) for one 3W Parquet file."""
    import pyarrow.parquet as pq
    t = pq.read_table(path); names = t.column_names
    a = np.vstack([t.column(c).to_numpy(zero_copy_only=False).astype("float64") if c != "timestamp" else np.arange(t.num_rows, dtype="float64") for c in names])
    return names, a

def one(path):
    names, a = load_columns(path)
    n = a.shape[1]
    col = {c: a[i] for i, c in enumerate(names)}
    bad = 0
    for v in ANALOG:                                           # failed-gauge sentinels (1e38..1e42) -> invalid
        if v in col:
            m_ = np.abs(col[v]) > 1e10; bad += int(m_.sum()); col[v] = np.where(m_, np.nan, col[v])
    cls = col["class"]; k = n // WIN; rows = []
    meta = re.match(r".*/(\d+)/WELL-(\d+)_(\d+)", path)
    for w in range(k):
        s = slice(w * WIN, (w + 1) * WIN); c = cls[s]; lab = ~np.isnan(c)
        if lab.mean() < 0.5: continue                      # mostly unlabeled (first hour)
        cv = c[lab]; trans = (cv >= 100).mean(); fault = ((cv >= 1) & (cv < 100)).mean(); norm = (cv == 0).mean()
        if trans > 0: continue                              # drop any window touching a transient period
        if fault >= 0.5: y, ev = 1, int(np.bincount(cv[(cv >= 1) & (cv < 100)].astype(int)).argmax())
        elif norm >= 0.5 and fault == 0: y, ev = 0, 0
        else: continue                                      # mixed window: ambiguous
        f = {"well": int(meta.group(2)), "file": os.path.basename(path), "event_class": int(meta.group(1)), "t0": w * WIN, "y": y, "ev": ev}
        for v in ANALOG + STATE:
            x = col[v][s]; ok = ~np.isnan(x)
            if ok.sum() < WIN // 2: continue                   # sensor absent or mostly invalid in this window
            z = x[ok]
            f[v + "|mean"] = z.mean(); f[v + "|std"] = z.std(); f[v + "|min"] = z.min(); f[v + "|max"] = z.max(); f[v + "|delta"] = z[-1] - z[0]
        rows.append(f)
    return rows, n, bad

if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(os.environ.get("W3_DATASET", "3W/dataset"), "*", "WELL-*.parquet")))
    out = []; tot = 0; badtot = 0
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        for i, (r, n, b_) in enumerate(p.imap_unordered(one, files, chunksize=4)):
            out += r; tot += n; badtot += b_
            if i % 100 == 0: print(i, len(files), len(out), tot, flush=True)
    df = pd.DataFrame(out); df.to_pickle("windows.pkl"); print("done", df.shape, "rows read", tot, "invalid sensor values set to NaN", badtot)
