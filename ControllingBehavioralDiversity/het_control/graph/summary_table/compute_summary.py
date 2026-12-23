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

rows = []
for task, H in HORIZON.items():
    data = load(task)
    cur = {}
    for m in METHODS:
        ids, fr, arr = data[m]
        k = int((fr <= H).sum())
        cur[m] = dict(ids=ids, fr=fr[:k], raw=arr[:, :k], sm=np.stack([ema(c) for c in arr[:, :k]]))
    finals = {m: cur[m]["raw"][:, -5:].mean(axis=1) for m in METHODS}
    best = max(f.mean() for f in finals.values())
    thr = 0.9 * best
    for j, m in enumerate(METHODS):
        c = cur[m]; f = finals[m]
        def first_cross(curves):
            res = []
            for y in curves:
                idx = np.nonzero(y >= thr)[0]
                res.append(c["fr"][idx[0]] if len(idx) else np.nan)
            return np.array(res, float)
        t_sm, t_raw = first_cross(c["sm"]), first_cross(c["raw"])
        reach = ~np.isnan(t_sm)
        auc = c["raw"].mean(axis=0).mean()  # trapezoid on a uniform grid ~ mean over iterations; normalised by budget
        sd_t = np.nanstd(t_sm, ddof=1) if reach.sum() > 1 else np.nan
        rows.append(dict(
            task=task, method=m, n_seeds=len(f), horizon=int(c["fr"][-1]),
            final_mean=f.mean(), legend_value=LEGEND[task][j], final_sd=f.std(ddof=1),
            final_cv=f.std(ddof=1) / f.mean() if f.mean() != 0 else np.nan,
            sd_over_training_smoothed=c["sm"].std(axis=0, ddof=1).mean(),
            sd_over_training_raw=c["raw"].std(axis=0, ddof=1).mean(),
            threshold=thr, n_reach=int(reach.sum()),
            frames_to_thr_mean=np.nanmean(t_sm) if reach.any() else np.nan, frames_to_thr_sd=sd_t,
            frames_to_thr_raw_mean=np.nanmean(t_raw) if (~np.isnan(t_raw)).any() else np.nan,
            n_reach_raw=int((~np.isnan(t_raw)).sum()),
            auc_norm=auc,
        ))
    # per-seed finals
    with open(f"{task}_seed_finals.csv", "w") as fh:
        fh.write("method,seed,final_last5_mean\n")
        for m in METHODS:
            for s, v in zip(cur[m]["ids"], finals[m]): fh.write(f"{m},{s},{v:.6f}\n")

keys = list(rows[0])
with open("summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader()
    for r in rows: w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
for r in rows:
    print(f"{r['task'][:4]} {r['method']} n={r['n_seeds']} H={r['horizon']/1e6:.2f}M final={r['final_mean']:.4f} (legend {r['legend_value']}) "
          f"sd={r['final_sd']:.4f} cv={r['final_cv']:.2f} sdT_sm={r['sd_over_training_smoothed']:.4f} sdT_raw={r['sd_over_training_raw']:.4f} "
          f"thr={r['threshold']:.4f} reach={r['n_reach']}/{r['n_seeds']} t90={r['frames_to_thr_mean']/1e6:.2f}±{r['frames_to_thr_sd']/1e6:.2f}M "
          f"(raw {r['n_reach_raw']}: {r['frames_to_thr_raw_mean']/1e6:.2f}M) auc={r['auc_norm']:.4f}")
