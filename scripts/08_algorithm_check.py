# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Optimality and run time of the dual-price search (Algorithm 1) on 2,100 instances (Section V-E, Fig. 9(a)).

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/08_algorithm_check.py [--fits-from DIR]
Instances: K = 2..8, P_tot = 15, 20, and 25 dBm, 100 channel realizations per (K, P_tot), half of the users per task,
thresholds fitted on single-task request groups. For every instance the script records the average payload latency
T_UB of Algorithm 1, the lower bound T_LB of eq. (37), the primal-dual gap eps_PD of eq. (38) (gaps below 1e-6 count
as zero), and the run time of one call on one instance. The optimality gap is taken relative to the reference of the
paper: exhaustive search for K <= 6 and the best solution found by any evaluated method for K = 7 and 8, read from
paper_results/algorithms.csv (the comparison methods are not part of this code).
Outputs: results/algorithm_check.csv, algorithm_check_summary.csv, algorithm_check_platform.json
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from musc.opt import AllocationProblem  # noqa: E402
from musc.paths import PAPER_RESULTS, RESULTS_ROOT, out_dir  # noqa: E402
from musc.system import build_problem, draw_gains, profile_table  # noqa: E402
from musc.utils import configs, platform_info, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits-from", default=None, help="directory holding fit_params.json (default: the results root)")
    args = ap.parse_args()
    cfg, css = configs()
    s = cfg["sim"]
    ac = css["algorithm_check"]
    out_dir()
    plat_start = platform_info()
    ft = profile_table("single", Path(args.fits_from) if args.fits_from else RESULTS_ROOT)
    lm, corr, rho, L = s["default_lm"], s["default_corr"], s["rho"], cfg["jscc"]["L"]
    rows = []
    t_start = time.time()
    for K in s["K_sweep"]:
        n = ac["n_per_ptot"]
        for p in ac["ptot"]:
            rng = np.random.default_rng(cfg["seed"] + 700 + K)
            gains = np.array([draw_gains(rng, K, s)[0] for _ in range(n)])
            pc, _ = build_problem(ft, s, L, lm, K, corr, rho, p, s["retrieval_fraction"], gains)
            idx_d, lat_d, lb_d = pc.dual_price_search()
            for i in range(n):
                one = AllocationProblem(gains[i], pc.TH, pc.Z, pc.phis, pc.P, pc.N0, pc.B, pc.L, pc.n_img)
                t0 = time.perf_counter()
                one.dual_price_search()
                t_alg = time.perf_counter() - t0
                rows.append({"K": K, "p_tot_dbm": p, "i": i, "algorithm1": lat_d[i], "t_lb": lb_d[i],
                             "t_algorithm1": t_alg})
            print(f"K={K} P={p:g} dBm: {n} instances done ({time.time() - t_start:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df["algorithm1_eps_pd"] = df["algorithm1"] / df["t_lb"] - 1
    ref = pd.read_csv(PAPER_RESULTS / "algorithms.csv", float_precision="round_trip")
    assert (ref[["K", "p_tot_dbm", "i"]].values == df[["K", "p_tot_dbm", "i"]].values).all()
    df["reference"] = ref["reference"].values
    df["reference_latency"] = ref["exhaustive"].where(
        ref["exhaustive"].notna(), pd.concat([df["algorithm1"], ref[["greedy", "ga", "random_search"]]], axis=1).min(1))
    df["algorithm1_gap"] = df["algorithm1"] / df["reference_latency"] - 1
    df.to_csv(RESULTS_ROOT / "algorithm_check.csv", index=False)
    g = df.groupby("K")
    summ = pd.DataFrame({
        "n": g.size(), "reference": g["reference"].first(),
        "algorithm1_gap_mean": g["algorithm1_gap"].mean(), "algorithm1_gap_max": g["algorithm1_gap"].max(),
        "algorithm1_exact": g["algorithm1_gap"].apply(lambda x: (x < 1e-9).mean()),
        "algorithm1_certified": g["algorithm1_eps_pd"].apply(lambda x: (x < 1e-6).mean()),
        "algorithm1_certified_n": g["algorithm1_eps_pd"].apply(lambda x: int((x < 1e-6).sum())),
        "algorithm1_eps_pd_max": g["algorithm1_eps_pd"].max(),
        "t_algorithm1_ms": 1e3 * g["t_algorithm1"].mean(), "t_algorithm1_median_ms": 1e3 * g["t_algorithm1"].median()})
    summ.to_csv(RESULTS_ROOT / "algorithm_check_summary.csv")
    write_json({"start": plat_start, "end": platform_info(), "seconds": time.time() - t_start,
                "instances": int(len(df)), "timer": "time.perf_counter, one call per instance"},
               RESULTS_ROOT / "algorithm_check_platform.json")
    pd.set_option("display.width", 250)
    print(summ.round(5).to_string())
    small = df[df.K <= ac["k_exhaustive"]]
    print(f"Algorithm 1 matches exhaustive search in {int((small.algorithm1_gap < 1e-9).sum())} of {len(small)} "
          f"instances with K <= {ac['k_exhaustive']}")


if __name__ == "__main__":
    main()
