"""Random-search baseline for the navigation switch-point study (reviewer request).

Same protocol as bo_split_point_navigation.py / ..._grid.py (TOTAL_BUDGET, last-5-iter
objective, range [60K, 8.4M], 8 evaluations). The 8 switch points are drawn uniformly in
LINEAR space with np.random.default_rng(seed), snapped to the FRAMES_PER_ITER lattice, and
redrawn on collision so all 8 are unique. The same seed drives the training run.
Usage: --list --seed S | --index K --seed S   (K in 0..7)
"""
import argparse, json
from pathlib import Path
import numpy as np
import bo_split_point_navigation as bo

LOW, HIGH, N = 60_000, 8_400_000, 8


def random_points(seed):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < N:
        x = bo.round_to_grid(rng.uniform(LOW, HIGH), LOW, HIGH)
        if x not in pts:
            pts.append(x)
    return pts  # draw order, not sorted


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--branches-dir", type=Path)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    pts = random_points(a.seed)
    if a.list:
        print(a.seed, sorted(pts)); return
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.branches_dir.mkdir(parents=True, exist_ok=True)
    sf = pts[a.index]
    r = bo.evaluate_switch_point(sf, a.seed, a.index, a.branches_dir, bo.TOTAL_BUDGET)
    (a.out_dir / f"random_{a.index}_{sf}.json").write_text(json.dumps(r, indent=2))
    print(f"[random] DONE idx={a.index} switch={sf} return={r['final_return']:.4f}")


if __name__ == "__main__":
    main()
