# Compares "aim at pin" vs an optimizer's aim across many greens.
# Reports average strokes saved per hole.

import argparse
import random
import sqlite3
from typing import List, Tuple

import numpy as np

# Import your existing modules
from sat_green_builder import GreenDB
from stochop import optimize, Sim  # uses your dispersion + strokes models

# --- helpers ---

def to_list_of_lists(mat_np: np.ndarray) -> List[List[int]]:
    return mat_np.astype(int).tolist()

def find_pin_rc(mat_np: np.ndarray) -> Tuple[int, int]:
    # pin is encoded as 0; return first match (row, col)
    ys, xs = np.where(mat_np == 0)
    if ys.size == 0:
        # fallback: center (shouldn't happen if builder set pin)
        h, w = mat_np.shape
        return h // 2, w // 2
    return int(ys[0]), int(xs[0])

def list_green_ids(db_path: str) -> List[int]:
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("SELECT id FROM greens ORDER BY id ASC")
    ids = [row[0] for row in cur.fetchall()]
    con.close()
    return ids

# --- core evaluation per green ---

def eval_one_green(mat_np: np.ndarray, ability: str, distance_yd: int,
                   mc_rollouts: int, seed: int) -> Tuple[float, float, float]:
    """
    Returns (strokes_pin, strokes_opt, saved)
    Uses common random numbers (same seed) for a fair comparison.
    """
    grid = to_list_of_lists(mat_np)
    pin_rc = find_pin_rc(mat_np)

    # High-fidelity simulator for evaluation
    sim = Sim(grid, ability, distance_yd, n=mc_rollouts)

    # Aim at pin
    f_pin = sim.run(pin_rc, seed=seed)

    # Optimized aim (use your SPSA + coarse scan)
    cfg = {
        "green": grid,
        "ability": ability,
        "distance": distance_yd,
        "scan_samples": 80,     # fast scan
        "refine_samples": 2000, # refine fidelity
        "iters": 40
    }
    opt = optimize(cfg)
    aim_rc = opt["aim"]  # (row, col)

    # Evaluate optimized aim with same seed for variance reduction
    f_opt = sim.run(aim_rc, seed=seed)

    return f_pin, f_opt, (f_pin - f_opt)

# --- experiment runner ---

def run_experiment(db_path: str,
                   ability: str = "scratch",
                   n_holes: int = 18,
                   mc_rollouts: int = 3000,
                   min_yd: int = 40,
                   max_yd: int = 250,
                   seed_base: int = 2025):
    ids = list_green_ids(db_path)
    if not ids:
        raise RuntimeError("No greens found in the database.")

    # Enforce 18–36 when possible
    if n_holes < 18:
        n_holes = min(18, len(ids))
    if n_holes > 36:
        n_holes = min(36, len(ids))

    # If fewer than 18 greens exist, use all of them
    if len(ids) < n_holes:
        print(f"Only {len(ids)} greens available; using all.")
        chosen_ids = ids
        n_holes = len(ids)
    else:
        random.seed(seed_base)
        chosen_ids = random.sample(ids, k=n_holes)

    db = GreenDB(db_path)

    results = []
    total_pin = 0.0
    total_opt = 0.0
    total_saved = 0.0

    for i, gid in enumerate(chosen_ids, start=1):
        # Random distance in [40, 250]
        dist_yd = random.randint(min_yd, max_yd)
        # Unique but reproducible seed per hole for CRN
        seed = seed_base + i * 13

        mat_np, meta, _ = db.load(gid)
        f_pin, f_opt, saved = eval_one_green(mat_np, ability, dist_yd, mc_rollouts, seed)

        total_pin += f_pin
        total_opt += f_opt
        total_saved += saved
        results.append({
            "green_id": gid,
            "distance_yd": dist_yd,
            "strokes_pin": f_pin,
            "strokes_opt": f_opt,
            "saved": saved
        })

        print(f"[{i:02d}/{n_holes}] Green {gid} @ {dist_yd}y  |  pin={f_pin:.3f}  opt={f_opt:.3f}  saved={saved:.3f}")

    avg_saved = total_saved / max(1, n_holes)
    avg_pin = total_pin / max(1, n_holes)
    avg_opt = total_opt / max(1, n_holes)

    print("\n=== Summary ===")
    print(f"Holes tested: {n_holes}")
    print(f"Ability: {ability}")
    print(f"MC rollouts per eval: {mc_rollouts}")
    print(f"Avg strokes (aim pin): {avg_pin:.3f}")
    print(f"Avg strokes (optimized): {avg_opt:.3f}")
    print(f"Avg strokes saved per hole: {avg_saved:.3f}")

    return {
        "holes_tested": n_holes,
        "ability": ability,
        "mc_rollouts": mc_rollouts,
        "avg_pin": avg_pin,
        "avg_opt": avg_opt,
        "avg_saved_per_hole": avg_saved,
        "details": results
    }

# --- CLI ---

def main():
    ap = argparse.ArgumentParser(description="Test optimized aim vs aiming at the pin across many greens.")
    ap.add_argument("--db", default="greens.db", help="Path to SQLite db created by sat_green_builder.py")
    ap.add_argument("--ability", default="scratch", choices=["pro","scratch","+5hdcp","5hdcp"], help="Golfer ability")
    ap.add_argument("--holes", type=int, default=18, help="Number of greens to test (18–36 preferred)")
    ap.add_argument("--rollouts", type=int, default=3000, help="Monte Carlo rollouts per evaluation")
    ap.add_argument("--min-yd", type=int, default=40, help="Min shot distance (yards)")
    ap.add_argument("--max-yd", type=int, default=250, help="Max shot distance (yards)")
    ap.add_argument("--seed", type=int, default=2025, help="Random seed base")
    args = ap.parse_args()

    run_experiment(
        db_path=args.db,
        ability=args.ability,
        n_holes=args.holes,
        mc_rollouts=args.rollouts,
        min_yd=args.min_yd,
        max_yd=args.max_yd,
        seed_base=args.seed
    )

if __name__ == "__main__":
    main()