# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Joint adoption ratio and resource allocation of the proposed system over 5,000 channel realizations (Section V-C).

    python scripts/07_allocate.py --sweep ptot|K|rho|retrieval [--fits-from DIR]
    python scripts/07_allocate.py --example [--fits-from DIR]
For every setting, problem P1 is solved by the dual-price search (Algorithm 1) in every channel realization with the
task performance functions of the calibration half: the profiles of mixed-task request groups for groups whose users
perform both tasks, the single-task profiles otherwise. Default setting: K = 4 (two classification and two retrieval
users), medium correlation, rho = 0.9, P_tot = 20 dBm. Sweeps: P_tot = 10..40 dBm (Figs. 6 and 8(a)), K = 2..8
(Fig. 7(a)), rho = 0.8..0.95 (Fig. 7(b)), and the fraction of retrieval users at K = 8 (Figs. 7(c) and 8(b)).
The latency reduction of realization n relative to baseline b is 1 - T_n / T_b,n; its mean and median are taken over
all realizations. The latencies of the baselines (Common ratio, all-user sharing, unicast) are read from
paper_results/allocation/per_realization_<sweep>.csv.gz (results only).
Outputs (results/allocation/):
    per_realization_<sweep>.csv.gz   proposed system per realization: broadcast SNRs, average payload latency,
                                     adoption ratios, broadcast level, normalized channel uses, regime of
                                     Proposition 1, T_LB, eps_PD, and the reductions relative to the baselines
    summary_<sweep>.csv              one row per setting
    cdf_20dBm.csv                    empirical distribution of the reductions at the default P_tot (Fig. 6(b))
    example_K8.json                  allocation example of Fig. 8(c) (--example)
--fits-from DIR reads fit_params*.json from DIR (default: the results root; paper_results for a replay).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from musc.opt import REGIMES  # noqa: E402
from musc.paths import PAPER_RESULTS, RESULTS_ROOT, out_dir  # noqa: E402
from musc.system import build_problem, draw_gains, profile_table  # noqa: E402
from musc.utils import configs, write_json  # noqa: E402

BASELINES = ["common_ratio", "all_user", "unicast"]          # Common ratio, all-user sharing, unicast


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, p)) if len(x) else np.nan


def run_setting(ft, s, L, lm, K, corr, rho, p_tot_dbm, ret_frac, n_channel, seed):
    """Proposed system in n_channel realizations of one setting (realizations drawn with the generator seed)."""
    rng = np.random.default_rng(seed)
    gains = np.array([draw_gains(rng, K, s)[0] for _ in range(n_channel)])
    pc, tasks = build_problem(ft, s, L, lm, K, corr, rho, p_tot_dbm, ret_frac, gains)
    idx, lat, lb = pc.dual_price_search()
    assert np.isfinite(lat).all()                     # delta_k = 0 is always admissible
    cls = np.array([t == "cls" for t in tasks])
    snr_db = 10 * np.log10(pc.P * gains / (pc.N0 * pc.B))
    cols = {"n": np.arange(n_channel)}
    for k in range(K):
        cols[f"snr_db_u{k}"] = snr_db[:, k]
    d = pc.phis[idx]
    cols["proposed_latency"] = lat
    cols["proposed_delta"] = d.mean(1)
    cols["proposed_delta_cls"] = d[:, cls].mean(1) if cls.any() else np.full(n_channel, np.nan)
    cols["proposed_delta_ret"] = d[:, ~cls].mean(1) if (~cls).any() else np.full(n_channel, np.nan)
    cols["proposed_delta0"] = pc.phis[idx.max(1)]
    # normalized channel uses L_tot / (KL) = (zeta(delta_0) + sum_k (1 - delta_k)) / K
    cols["proposed_cu"] = (pc.Z[idx.max(1)] + (1 - pc.phis[idx]).sum(1)) / K
    for k in range(K):
        cols[f"proposed_delta_u{k}"] = pc.phis[idx[:, k]]
    _, w, case = pc.evaluate(np.arange(n_channel), idx)
    cols["proposed_regime"] = np.array(REGIMES)[case]
    cols["proposed_t_lb"] = lb
    cols["proposed_eps_pd"] = lat / lb - 1
    # largest admissible adoption ratio at the selected broadcast level (Section IV-B)
    lev = np.arange(pc.n)
    j0 = idx.max(1)
    adm = pc.ok & (lev[None, :, None] <= j0[:, None, None])
    max_adm = np.where(adm, lev[None, :, None], -1).max(1)
    cols["proposed_users_at_max_admissible"] = (idx == max_adm).mean(1)
    return pd.DataFrame(cols)


def add_reductions(df, base):
    """Per-realization reductions 1 - T / T_b relative to the baseline latencies of paper_results (same rows)."""
    for b in BASELINES:
        df[f"red_vs_{b}"] = 1.0 - df["proposed_latency"].values / base[f"{b}_latency"].values
    return df


def snake(regime):
    return regime.replace(" ", "_").replace("-", "_")


def summarize(df, **setting):
    """Means over all realizations: channel uses, adoption ratios per task, share rate (some user adopts broadcast
    symbols), reductions (mean and median), shares of the three regimes, and the fraction of users at their largest
    admissible adoption ratio in each regime."""
    out = dict(setting, n_channel=len(df))
    out["proposed_cu_mean"] = float(df["proposed_cu"].mean())
    for col in ("delta_cls", "delta_ret"):
        out[f"proposed_{col}_mean"] = float(df[f"proposed_{col}"].mean())
    out["proposed_share_rate"] = float((df["proposed_delta"] > 0).mean())
    for b in BASELINES:
        r = df[f"red_vs_{b}"]
        out[f"red_vs_{b}_mean"] = float(r.mean())
        out[f"red_vs_{b}_median"] = q(r, 0.5)
    vc = df["proposed_regime"].value_counts(normalize=True)
    out.update({f"regime_{snake(g)}": float(vc.get(g, 0.0)) for g in REGIMES})
    for g in REGIMES:
        m = df["proposed_regime"] == g
        out[f"users_at_max_admissible_{snake(g)}"] = (float(df.loc[m, "proposed_users_at_max_admissible"].mean())
                                                      if m.any() else np.nan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=["ptot", "K", "rho", "retrieval"])
    ap.add_argument("--example", action="store_true", help="allocation example of Fig. 8(c)")
    ap.add_argument("--fits-from", default=None, help="directory holding fit_params*.json (default: the results root)")
    args = ap.parse_args()
    cfg, css = configs()
    s = cfg["sim"]
    L = cfg["jscc"]["L"]
    ft = profile_table("mixed", Path(args.fits_from) if args.fits_from else RESULTS_ROOT)
    lm, K, corr, rho = s["default_lm"], s["K"], s["default_corr"], s["rho"]
    ptot, ret, nch = s["p_tot_dbm"], s["retrieval_fraction"], s["n_channel"]
    seed = cfg["seed"] + 500
    od = out_dir("allocation")
    t0 = time.time()

    if args.example:                                      # one jointly limited realization with distinct ratios
        K = s["example_K"]
        rng = np.random.default_rng(seed)
        gains, dists = map(np.array, zip(*[draw_gains(rng, K, s) for _ in range(3000)]))
        pc, tasks = build_problem(ft, s, L, lm, K, corr, rho, ptot, ret, gains)
        idx, lat, lb = pc.dual_price_search()
        _, w, case = pc.evaluate(np.arange(len(gains)), idx)
        pick = [i for i in range(len(gains)) if case[i] >= 1 and len(set(idx[i])) >= min(K - 1, 4) and idx[i].min() == 0]
        i = pick[0] if pick else int(np.argmax(case))
        r = pc.result(i, idx[i])
        order = np.argsort(-gains[i])
        write_json({"p_tot_dbm": ptot, "L": L, "realization": int(i), "tasks": [tasks[k] for k in order],
                    "distance_m": (dists[i][order] * 1e3).tolist(), "gain_db": (10 * np.log10(gains[i][order])).tolist(),
                    "snr_bc_db": (10 * np.log10(pc.P * gains[i][order] / (pc.N0 * pc.B))).tolist(),
                    "deltas": r["deltas"][order].tolist(), "delta0": r["delta0"], "regime": r["regime"],
                    "w": r["w"][order].tolist(), "p_mw": (r["p"][order] * 1e3).tolist(),
                    "latency_ms": (r["latency"][order] * 1e3).tolist(), "gamma_th_db": r["gamma_th_db"][order].tolist(),
                    "eps_pd": float(lat[i] / lb[i] - 1)}, od / f"example_K{K}.json")
        print(f"realization {i}: tasks {[tasks[k] for k in order]}, adoption ratios {r['deltas'][order]}, {r['regime']}")
        return

    Kr = s["retrieval_K"]
    grid = {"ptot": ("p_tot_dbm", s["p_tot_dbm_sweep"]), "K": ("K", s["K_sweep"]), "rho": ("rho", s["rho_sweep"]),
            "retrieval": ("retrieval_fraction", [i / Kr for i in range(Kr + 1)])}[args.sweep]
    base = pd.read_csv(PAPER_RESULTS / "allocation" / f"per_realization_{args.sweep}.csv.gz", float_precision="round_trip")
    summaries, per = [], []
    for v in grid[1]:
        st = {"lm": lm, "K": Kr if args.sweep == "retrieval" else K, "corr": corr, "rho": rho, "p_tot_dbm": ptot,
              "retrieval_fraction": ret}
        st[grid[0]] = v
        p = st["p_tot_dbm"]
        df = run_setting(ft, s, L, lm, st["K"], st["corr"], st["rho"], p, st["retrieval_fraction"], nch, seed)
        b = base[np.isclose(base[grid[0]], v) & np.isclose(base["p_tot_dbm"], p)]
        assert len(b) == len(df) and (b["n"].values == df["n"].values).all()
        df = add_reductions(df, b)
        summaries.append(summarize(df, **st))
        df.insert(0, "p_tot_dbm", p)
        if grid[0] != "p_tot_dbm":
            df.insert(0, grid[0], v)
        per.append(df)
        r = summaries[-1]
        print(f"{grid[0]}={v} P={p:g}: reduction vs unicast {100 * r['red_vs_unicast_mean']:.1f}% (median "
              f"{100 * r['red_vs_unicast_median']:.1f}), vs all-user sharing {100 * r['red_vs_all_user_mean']:.1f}%, "
              f"vs Common ratio {100 * r['red_vs_common_ratio_mean']:.1f}%; regimes "
              f"{r['regime_bandwidth_limited']:.3f}/{r['regime_power_limited']:.3f}/{r['regime_jointly_limited']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if args.sweep == "ptot" and np.isclose(p, ptot):
            rows = []
            for name in BASELINES:
                x = np.sort(df[f"red_vs_{name}"].dropna().values)
                rows.append(pd.DataFrame({"baseline": name, "reduction": x, "cdf": np.arange(1, len(x) + 1) / len(x)}))
            pd.concat(rows).to_csv(od / "cdf_20dBm.csv", index=False)
    pd.DataFrame(summaries).to_csv(od / f"summary_{args.sweep}.csv", index=False)
    pd.concat(per, ignore_index=True).to_csv(od / f"per_realization_{args.sweep}.csv.gz", index=False,
                                             compression="gzip", float_format="%.6g")
    print(f"saved {od / f'summary_{args.sweep}.csv'} and per_realization_{args.sweep}.csv.gz ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
