# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Joint SOR, bandwidth, and power allocation by Algorithm 1 over random channel realizations (Section V).

    python scripts/05_allocate.py --sweep ptot        # total transmit power, 10-40 dBm
    python scripts/05_allocate.py --sweep K           # number of users, 2-8
    python scripts/05_allocate.py --sweep rho         # requirement ratio, 0.8-0.95
    python scripts/05_allocate.py --sweep retrieval   # fraction of retrieval users (K = 8)
    python scripts/05_allocate.py --sweep corr        # content correlation, versus the total transmit power
    python scripts/05_allocate.py --single            # allocation example (K = 8, both constraints active)
Every setting uses the same channel realizations (paired comparison).

As in the paper, the average latency and the number of channel uses are computed over the evaluation subset, i.e. the
realizations in which all compared schemes satisfy the requirements of all users. These are the realizations in
which every user meets the SNR threshold of the SOR 0.5 at its broadcast SNR (fixed SOR of 0.5 for all users) and at
least one SNR threshold under the equal bandwidth and power allocation; the other schemes are feasible in every
realization. The average optimal SORs and the sharing rate are computed over all realizations.
Outputs:
    results/alloc_<sweep>.csv           one row per setting: average latency, normalized number of channel uses,
                                        average optimal SOR of each task, sharing rate, allocation cases
                                        (Proposition 1), and the rate at which the dual bound certifies the optimality
    results/alloc_<sweep>_channels.csv  one row per channel realization (SORs, latency, channel uses, case, gap to the
                                        dual bound, membership of the evaluation subset)
    results/alloc_single.json           SORs, bandwidth, power, and latency of every user in the example
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from musc.paths import results_dir  # noqa: E402
from musc.system import FitTable, build_problem, draw_gains  # noqa: E402
from musc.utils import load_config, load_json, save_json  # noqa: E402


def run_setting(ft, s, L, lm, K, corr, rho, p_tot_dbm, ret_frac, n_channel, seed):
    """Algorithm 1 on n_channel realizations of one setting; one row per realization."""
    rng = np.random.default_rng(seed)
    gains = np.array([draw_gains(rng, K, s)[0] for _ in range(n_channel)])
    pr, tasks = build_problem(ft, s, L, lm, K, corr, rho, p_tot_dbm, ret_frac, gains)
    idx, lat, lower = pr.solve()
    ok = np.isfinite(lat)
    _, w, case = pr.evaluate(np.arange(n_channel), idx)
    deltas = np.where(ok[:, None], pr.phis[idx], np.nan)
    cls = np.array([t == "cls" for t in tasks])
    snr_db = 10 * np.log10(pr.P * gains / (pr.N0 * pr.B))
    # evaluation subset: every user meets the threshold of the SOR 0.5 at its broadcast SNR, and at least one
    # threshold at the SNR of the equal allocation (w_k = 1/K, P_k = P_tot/K gives the broadcast SNR)
    j_half = int(np.argmin(np.abs(pr.phis - 0.5)))
    met = np.isfinite(pr.TH)[None] & (pr.TH[None] <= snr_db[:, None, :])                      # (N, n, K)
    eval_subset = pr.ok[:, j_half, :].all(-1) & met.any(1).all(-1)
    df = pd.DataFrame({"n": np.arange(n_channel), "feasible": ok, "latency_ms": np.where(ok, lat * 1e3, np.nan),
                       "delta_mean": deltas.mean(1),
                       "delta_cls": deltas[:, cls].mean(1) if cls.any() else np.nan,
                       "delta_ret": deltas[:, ~cls].mean(1) if (~cls).any() else np.nan,
                       # total channel uses normalized by those without sharing: (zeta(delta_0) + sum_k (1 - delta_k)) / K
                       "cu": np.where(ok, (pr.Z[idx.max(1)] + (1 - pr.phis[idx]).sum(1)) / K, np.nan),
                       "case": np.where(case >= 0, np.array(list("ABC"))[np.maximum(case, 0)], ""),
                       "bandwidth_used": w.sum(1), "gap_to_bound": lat / lower - 1, "eval_subset": eval_subset & ok,
                       "snr_bc_min_db": snr_db.min(1), "snr_bc_median_db": np.median(snr_db, 1)})
    for k in range(K):
        df[f"delta_{k}"] = deltas[:, k]
    return df


def summarize(df, **setting):
    f, e = df["feasible"], df["eval_subset"]
    out = dict(setting, n_channel=len(df), feasible_rate=float(f.mean()), n_eval_subset=int(e.sum()),
               latency_ms=float(df.loc[e, "latency_ms"].mean()), cu=float(df.loc[e, "cu"].mean()),
               latency_ms_all=float(df.loc[f, "latency_ms"].mean()),
               delta_mean=float(df.loc[f, "delta_mean"].mean()), delta_cls=float(df.loc[f, "delta_cls"].mean()),
               delta_ret=float(df.loc[f, "delta_ret"].mean()), share_rate=float((df["delta_mean"] > 0).mean()))
    vc = df.loc[f, "case"].value_counts(normalize=True)
    out.update({f"case_{c}": float(vc.get(c, 0.0)) for c in "ABC"})
    g = df.loc[f, "gap_to_bound"]
    out.update(gap_mean=float(g.mean()), gap_max=float(g.max()), certified_rate=float((g < 1e-6).mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="default")
    ap.add_argument("--sweep", choices=["ptot", "K", "rho", "retrieval", "corr"])
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--n-channel", type=int, help="channel realizations per setting (default: sim.n_channel)")
    ap.add_argument("--fits", help="fitted parameters (default: results/fit_params.json); "
                                   "paper_results/fit_params.json replays the allocation of the paper")
    args = ap.parse_args()
    if not (args.single or args.sweep):
        ap.error("give --sweep or --single")
    cfg = load_config(args.config)
    s = cfg["sim"]
    L = cfg["jscc"]["L"]
    rd = results_dir()
    ft = FitTable(load_json(args.fits or rd / "fit_params.json"))
    lm, K, corr, rho, ptot, ret = s["default_lm"], s["K"], s["default_corr"], s["rho"], s["p_tot_dbm"], s["retrieval_fraction"]
    nch = args.n_channel or s["n_channel"]
    seed = cfg["seed"] + 500

    if args.single:
        # first realization in which both constraints are active (case B or C), the users adopt at least
        # min(K - 1, 4) different SORs, and one user opts out of the sharing
        K = s["single_K"]
        rng = np.random.default_rng(seed)
        gains, dists = map(np.array, zip(*[draw_gains(rng, K, s) for _ in range(3000)]))
        pr, tasks = build_problem(ft, s, L, lm, K, corr, rho, ptot, ret, gains)
        idx, lat, lower = pr.solve()
        _, _, case = pr.evaluate(np.arange(len(gains)), idx)
        pick = [i for i in range(len(gains)) if case[i] >= 1 and len(set(idx[i])) >= min(K - 1, 4) and idx[i].min() == 0]
        i = pick[0] if pick else int(np.argmax(case))
        r = pr.result(i, idx[i])
        order = np.argsort(-gains[i])                                    # strongest channel first
        save_json({"p_tot_dbm": ptot, "L": L, "tasks": [tasks[k] for k in order],
                   "distance_m": (dists[i][order] * 1e3).tolist(), "gain_db": (10 * np.log10(gains[i][order])).tolist(),
                   "snr_bc_db": (10 * np.log10(pr.P * gains[i][order] / (pr.N0 * pr.B))).tolist(),
                   "deltas": r["deltas"][order].tolist(), "delta0": r["delta0"], "case": r["case"],
                   "w": r["w"][order].tolist(), "p_mw": (r["p"][order] * 1e3).tolist(),
                   "latency_ms": (r["latency"][order] * 1e3).tolist(), "gamma_th_db": r["gamma_th_db"][order].tolist(),
                   "gap_to_bound": float(lat[i] / lower[i] - 1)}, rd / "alloc_single.json")
        print(f"realization {i}: tasks {[tasks[k] for k in order]}, SORs {r['deltas'][order]}, case {r['case']}, "
              f"bandwidth {np.round(r['w'][order], 3)}, power [mW] {np.round(r['p'][order] * 1e3, 2)}")
        return

    Kr = s["retrieval_K"]
    name, values = {"ptot": ("p_tot_dbm", s["p_tot_dbm_sweep"]), "K": ("K", s["K_sweep"]), "rho": ("rho", s["rho_sweep"]),
                    "retrieval": ("retrieval_fraction", [i / Kr for i in range(Kr + 1)]),
                    "corr": ("corr", ["high", "medium", "low"])}[args.sweep]
    summaries, channels = [], []
    for v in values:
        st = {"lm": lm, "K": Kr if args.sweep == "retrieval" else K, "corr": corr, "rho": rho, "p_tot_dbm": ptot,
              "retrieval_fraction": ret, name: v}
        for p in (s["p_tot_dbm_sweep"] if args.sweep == "corr" else [st["p_tot_dbm"]]):
            st["p_tot_dbm"] = p
            df = run_setting(ft, s, L, lm, st["K"], st["corr"], st["rho"], p, st["retrieval_fraction"], nch, seed)
            summaries.append(summarize(df, **st))
            channels.append(df.assign(**st))
            print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in summaries[-1].items()}, flush=True)
    pd.DataFrame(summaries).to_csv(rd / f"alloc_{args.sweep}.csv", index=False)
    pd.concat(channels, ignore_index=True).to_csv(rd / f"alloc_{args.sweep}_channels.csv", index=False)
    print(f"saved {rd / f'alloc_{args.sweep}.csv'}")


if __name__ == "__main__":
    main()
