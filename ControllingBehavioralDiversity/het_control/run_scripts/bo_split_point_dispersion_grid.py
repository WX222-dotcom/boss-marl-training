"""Grid-search baseline for the dispersion switch-point study (reviewer request).

Same protocol as bo_split_point_dispersion.py: seed 0, TOTAL_BUDGET frames, objective =
mean of last TRAIL_ITERS phase-2 iterations. The budget matches the BO campaign (8
evaluations over [600K, 8.4M]); the grid is np.linspace(low, high, 8) snapped to the
FRAMES_PER_ITER lattice. One process per grid point (own phase-1 cache, own result file),
so points can run concurrently on one GPU.
"""
import argparse, json
from pathlib import Path
import numpy as np
import bo_split_point_dispersion as bo


def grid_points(low, high, n):
    return [bo.round_to_grid(f, low, high) for f in np.linspace(low, high, n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--low", type=int, default=600_000)
    p.add_argument("--high", type=int, default=8_400_000)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--index", type=int, help="which grid point (0..n-1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--branches-dir", type=Path, required=True)
    p.add_argument("--print-grid", action="store_true")
    a = p.parse_args()
    pts = grid_points(a.low, a.high, a.n)
    if a.print_grid:
        print(pts); return
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.branches_dir.mkdir(parents=True, exist_ok=True)
    sf = pts[a.index]
    r = bo.evaluate_switch_point(sf, a.seed, a.index, a.branches_dir, bo.TOTAL_BUDGET, {})
    (a.out_dir / f"grid_{a.index}_{sf}.json").write_text(json.dumps(r, indent=2))
    print(f"[grid] DONE idx={a.index} switch={sf} return={r['final_return']:.4f}")


if __name__ == "__main__":
    main()
