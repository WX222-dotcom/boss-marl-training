"""Raw-curve export hook shared by the figure scripts (2026-11-15, summary-table request).

Active only when env EXPORT_DIR is set: the plot script's main() then writes
<EXPORT_DIR>/<task>_raw.csv (method, seed, frame, reward -- raw, pre-EMA) and
<task>_interpolated.csv (grid frames that were NOT logged and were linearly interpolated),
and returns before plotting (so no figure is overwritten).
"""
import csv
import os
from pathlib import Path

INTERP = []  # (label, [frames])


def enabled():
    return bool(os.environ.get("EXPORT_DIR"))


def record_missing(label, missing):
    if missing:
        INTERP.append((label, list(missing)))


def dump(task, groups, frame_grid):
    """groups: {method: (seed_ids, array[n_seeds, n_iters])}"""
    out = Path(os.environ["EXPORT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{task}_raw.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "seed", "frame", "reward"])
        for m, (ids, arr) in groups.items():
            assert len(ids) == len(arr), (m, len(ids), len(arr))
            assert arr.shape[1] == len(frame_grid)
            for sd, row in zip(ids, arr):
                for f, v in zip(frame_grid, row):
                    w.writerow([m, sd, f, repr(float(v))])
    with open(out / f"{task}_interpolated.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "n_interpolated", "frames"])
        for lab, fr in INTERP:
            w.writerow([lab, len(fr), " ".join(map(str, fr))])
    print(f"[export] wrote {task}_raw.csv, {task}_interpolated.csv to {out}")
