"""Grid-search baselines for the navigation switch-point study (reviewer request).

Same protocol as bo_split_point_navigation.py (seed, TOTAL_BUDGET, last-5-iter objective).
Budget matches the BO campaign: 8 evaluations over [60K, 8.4M]. Two grids:
  linear: np.linspace(low, high, 8)   log: np.geomspace(low, high, 8)
both snapped to the FRAMES_PER_ITER lattice. One process per point (points shared by both
grids run once). Usage: --list | --index K  (K indexes the sorted union).
"""
import argparse, json
from pathlib import Path
import numpy as np
import bo_split_point_navigation as bo

LOW, HIGH, N = 60_000, 8_400_000, 8


def grids():
    lin = [bo.round_to_grid(x, LOW, HIGH) for x in np.linspace(LOW, HIGH, N)]
    log = [bo.round_to_grid(x, LOW, HIGH) for x in np.geomspace(LOW, HIGH, N)]
    return lin, log, sorted(set(lin) | set(log))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--branches-dir", type=Path)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    lin, log, union = grids()
    if a.list:
        print("linear", lin); print("log", log); print("union", union); return
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.branches_dir.mkdir(parents=True, exist_ok=True)
    sf = union[a.index]
    r = bo.evaluate_switch_point(sf, a.seed, a.index, a.branches_dir, bo.TOTAL_BUDGET)
    r["in_linear"], r["in_log"] = sf in lin, sf in log
    (a.out_dir / f"grid_{a.index}_{sf}.json").write_text(json.dumps(r, indent=2))
    print(f"[grid] DONE idx={a.index} switch={sf} return={r['final_return']:.4f}")


if __name__ == "__main__":
    main()
