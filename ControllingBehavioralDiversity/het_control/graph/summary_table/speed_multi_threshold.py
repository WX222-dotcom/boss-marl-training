"""Learning speed at 50/75/90% of the best final per task (see results.md)."""
import csv
import numpy as np
from compute_summary_lib import load, ema
HOR = {"navigation": 8_040_000, "dispersion": 12_240_000, "tag": 12_000_000}
BEST = {"navigation": 0.0303, "dispersion": 0.0335, "tag": 1.0986}
METHODS = ["BOSS", "DiCo", "NoPS", "FuPS"]
out = []
cache = {}
for task, H in HOR.items():
    d = load(task)
    for m in METHODS:
        ids, fr, arr = d[m]; k = int((fr <= H).sum())
        raw = arr[:, :k]; cache[task, m] = (fr[:k], raw, np.stack([ema(c) for c in raw]))
def cross(fr, y, thr):
    i = np.nonzero(y >= thr)[0]; return fr[i[0]] if len(i) else np.nan
for frac in (0.5, 0.75, 0.9):
    print(f"\n### {int(frac*100)}% of best final")
    for task in HOR:
        thr = frac * BEST[task]
        res = {}
        for m in METHODS:
            fr, raw, sm = cache[task, m]
            t_sm = np.array([cross(fr, c, thr) for c in sm]); t_raw = np.array([cross(fr, c, thr) for c in raw])
            ok = ~np.isnan(t_sm)
            res[m] = dict(mean_curve=cross(fr, sm.mean(axis=0), thr), raw_meancurve=cross(fr, raw.mean(axis=0), thr),
                          seed_mean=np.nanmean(t_sm) if ok.any() else np.nan, seed_sd=np.nanstd(t_sm, ddof=1) if ok.sum() > 1 else np.nan,
                          n=int(ok.sum()), raw_seed_mean=np.nanmean(t_raw) if (~np.isnan(t_raw)).any() else np.nan, raw_n=int((~np.isnan(t_raw)).sum()))
            out.append(dict(frac=frac, task=task, method=m, thr=thr, **res[m]))
        f = lambda x: "never" if np.isnan(x) else f"{x/1e6:.2f}M"
        print(f"\n{task} (thr {thr:.4g})")
        print("| Method | Mean curve (smoothed) | Per seed | Seeds | Raw mean curve | Raw per seed (n) |")
        print("|---|---|---|---|---|---|")
        for m in METHODS:
            r = res[m]
            ps = "–" if r['n'] == 0 else f"{f(r['seed_mean'])} ± {f(r['seed_sd']) if not np.isnan(r['seed_sd']) else 'n/a'}"
            print(f"| {m} | {f(r['mean_curve'])} | {ps} | {r['n']}/10 | {f(r['raw_meancurve'])} | {f(r['raw_seed_mean'])} ({r['raw_n']}) |")
        order = lambda key: " < ".join(m for m in sorted(METHODS, key=lambda m: (np.isnan(res[m][key]), res[m][key] if not np.isnan(res[m][key]) else 0)) if not np.isnan(res[m][key])) + " (rest never)"
        print(f"order smoothed mean-curve: {order('mean_curve')}")
        print(f"order raw mean-curve:      {order('raw_meancurve')}")
        print(f"order raw per-seed mean:   {order('raw_seed_mean')}")
with open("speed_multi_threshold.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(out[0])); w.writeheader()
    for r in out: w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
