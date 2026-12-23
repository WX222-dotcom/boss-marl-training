"""Summary table from the raw CSVs (see ../export_raw.py). Run: python compute_summary.py
Horizons = the figure x-limits: navigation 8.04M, dispersion 11.5M (budget 12.24M), tag 12M.
"""
import csv, sys
from collections import defaultdict
import numpy as np

HORIZON = {"navigation": 8_040_000, "dispersion": 12_240_000, "tag": 12_000_000}
METHODS = ["BOSS", "DiCo", "NoPS", "FuPS"]
LEGEND = {  # values quoted in the request
    "navigation": [0.0303, 0.0141, 0.0302, 0.0054],
    "dispersion": [0.0321, 0.0323, 0.0294, 0.0108],
    "tag": [1.0986, 0.6398, 0.6921, 0.9949],
}

def ema(y, a=0.9):
    o = np.empty_like(y); o[0] = y[0]
    for i in range(1, len(y)): o[i] = a * o[i-1] + (1 - a) * y[i]
    return o

def load(task):
    d = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(f"{task}_raw.csv")):
        d[r["method"]][int(r["seed"])][int(r["frame"])] = float(r["reward"])
    out = {}
    for m, seeds in d.items():
        ids = list(seeds)
        frames = sorted(seeds[ids[0]])
        out[m] = (ids, np.array(frames), np.array([[seeds[s][f] for f in frames] for s in ids]))
    return out

