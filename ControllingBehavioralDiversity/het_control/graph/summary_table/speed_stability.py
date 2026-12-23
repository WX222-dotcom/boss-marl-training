"""Speed + stability per giveme.md. Fixed thresholds; horizons nav 8.04M, disp 12.24M, tag 12M."""
import csv
import numpy as np
from collections import defaultdict
from compute_summary_lib import load, ema
HOR = {"navigation": 8_040_000, "dispersion": 12_240_000, "tag": 12_000_000}
THR = {"navigation": 0.9 * 0.0303, "dispersion": 0.75 * 0.0335, "tag": 0.5 * 1.10}
METHODS = ["BOSS", "DiCo", "NoPS", "FuPS"]
rows = []
for task, H in HOR.items():
    data = load(task); thr = THR[task]
    for m in METHODS:
        ids, fr, arr = data[m]; k = int((fr <= H).sum()); fr, raw = fr[:k], arr[:, :k]
        sm = np.stack([ema(c) for c in raw])
        fin = raw[:, -5:].mean(axis=1)
        def cross(y):
            i = np.nonzero(y >= thr)[0]; return fr[i[0]] if len(i) else np.nan
        t_sm = np.array([cross(c) for c in sm]); t_raw = np.array([cross(c) for c in raw])
        t_meancurve = cross(sm.mean(axis=0))
        sd_t = sm.std(axis=0, ddof=1); third = len(fr) // 3
        r = dict(task=task, method=m, n=len(ids), final=fin.mean(), final_sd=fin.std(ddof=1), final_cv=fin.std(ddof=1) / fin.mean(),
                 thr=thr, reach_sm=int((~np.isnan(t_sm)).sum()), t_sm_mean=np.nanmean(t_sm) if (~np.isnan(t_sm)).any() else np.nan,
                 t_sm_sd=np.nanstd(t_sm, ddof=1) if (~np.isnan(t_sm)).sum() > 1 else np.nan,
                 reach_raw=int((~np.isnan(t_raw)).sum()), t_raw_mean=np.nanmean(t_raw) if (~np.isnan(t_raw)).any() else np.nan,
                 t_meancurve=t_meancurve, auc=raw.mean(axis=0).mean(),
                 sd_train=sd_t.mean(), sd_early=sd_t[:third].mean(), sd_mid=sd_t[third:2*third].mean(), sd_late=sd_t[2*third:].mean())
        rows.append(r)
with open("speed_stability.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader()
    for r in rows: w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
f = lambda x: "never" if np.isnan(x) else f"{x/1e6:.2f}M"
for r in rows:
    print(f"{r['task'][:4]} {r['method']} final={r['final']:.4f} sd={r['final_sd']:.4f} cv={r['final_cv']:.2f} | thr={r['thr']:.4f} "
          f"seeds(sm)={r['reach_sm']}/10 t={f(r['t_sm_mean'])}±{f(r['t_sm_sd'])} seeds(raw)={r['reach_raw']} t={f(r['t_raw_mean'])} meancurve={f(r['t_meancurve'])} "
          f"auc={r['auc']:.4f} | sd_train={r['sd_train']:.4f} E/M/L={r['sd_early']:.4f}/{r['sd_mid']:.4f}/{r['sd_late']:.4f}")
