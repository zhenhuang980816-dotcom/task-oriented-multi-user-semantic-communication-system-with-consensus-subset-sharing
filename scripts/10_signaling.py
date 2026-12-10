# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Signaling cost of the broadcast positions and adoption patterns (Section V-C, last two rows of Table II).

    python scripts/10_signaling.py --code-length
        signaling code length N_c(delta_0) of every broadcast level delta_0 > 0: per position, the symbol 0 (not
        broadcast) or 1 + the adoption pattern of the K = 4 users; static entropy code designed on the mixed-task
        calibration groups (two classification and two retrieval users, medium correlation) with every user at
        adoption ratio delta_0, mean code length measured on the held-out groups, times L
        -> signaling/code_length.csv
    python scripts/10_signaling.py --rc 4      (and --rc 6)
        the proposed system re-optimized by Algorithm 1 with the charged broadcast term
        zeta~(delta_0) = zeta(delta_0) + N_c(delta_0) / (R_c L) in the 5,000 channel realizations of the default
        setting, P_tot = 10..40 dBm; reductions relative to the baselines with the same charge (all-user sharing
        charged with its own position signaling, unicast uncharged), whose latencies are read from
        paper_results/signaling/per_realization_rc<R_c>.csv.gz (results only)
        -> signaling/summary_rc<R_c>.csv, signaling/per_realization_rc<R_c>.csv.gz
--fits-from / --code-length-from / --calib-from: directories holding fit_params*.json, signaling/code_length.csv, and
calib/ (default: the results root; paper_results for a replay).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from musc.paths import PAPER_RESULTS, RESULTS_ROOT, out_dir  # noqa: E402
from musc.signaling import ChargedProblem, charged_term  # noqa: E402
from musc.system import build_problem, draw_gains, profile_table  # noqa: E402
from musc.utils import configs  # noqa: E402

K = 4
BASELINES = ["unicast", "all_user", "common_ratio"]


def code_length(cfg, css, calib):
    import torch
    from musc.css import adoption_symbols, cross_entropy_bits
    from musc.jscc import load_jscc
    from musc.mixed import MixedGroup, MixedTolerances
    from musc.paths import LM, jscc_path
    from musc.store import evaluator_for
    from musc.utils import device
    dev = device()
    L = cfg["jscc"]["L"]
    jscc, _ = load_jscc(jscc_path(LM, L), dev)
    with torch.no_grad():
        ev_cls, f_cls, _ = evaluator_for(LM, "imagenet", dev)
        ev_ret, f_ret, _ = evaluator_for(LM, "coco", dev)
        enc = (ev_cls, ev_ret, jscc.encode(torch.as_tensor(f_cls, device=dev)),
               jscc.encode(torch.as_tensor(f_ret, device=dev)))
        g_cal, g_test = MixedGroup("cal", "medium", (2, 2), enc, dev), MixedGroup("test", "medium", (2, 2), enc, dev)
        tol = MixedTolerances(calib / "adoption_tolerance_mixed_medium_c2r2.csv")
        rows = []
        for d0 in [round(d, 3) for d in css["sweep"]["deltas"] if d > 0]:
            sc, st = tol.partition(g_cal, d0, [d0] * K), tol.partition(g_test, d0, [d0] * K)
            yc, yt = adoption_symbols(sc["mask"], sc["shared"]), adoption_symbols(st["mask"], st["shared"])
            rows.append({"delta0": d0, "n_c": L * cross_entropy_bits(yc, yt, 2 ** (K + 1))})
            print(rows[-1], flush=True)
    out = out_dir("signaling") / "code_length.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out)


def run(cfg, rc, fits_root, n_c_root):
    s = dict(cfg["sim"])
    L = cfg["jscc"]["L"]
    bt = pd.read_csv(Path(n_c_root) / "signaling" / "code_length.csv").set_index("delta0")
    ft = profile_table("mixed", fits_root)
    lm, corr, rho = s["default_lm"], s["default_corr"], s["rho"]
    rng = np.random.default_rng(cfg["seed"] + 500)                   # the realizations of scripts/07_allocate.py
    gains = np.array([draw_gains(rng, K, s)[0] for _ in range(s["n_channel"])])
    base = pd.read_csv(PAPER_RESULTS / "signaling" / f"per_realization_rc{rc:g}.csv.gz", float_precision="round_trip")
    rows, per = [], []
    t0 = time.time()
    for ptot in s["p_tot_dbm_sweep"]:
        pc, tasks = build_problem(ft, s, L, lm, K, corr, rho, ptot, s["retrieval_fraction"], gains)
        n_c = np.array([0.0] + [bt.loc[round(d, 3), "n_c"] for d in pc.phis[1:]])
        q = ChargedProblem.from_problem(pc, charged_term(pc.Z, n_c, np.full(pc.N, rc), L))
        idx_p, lat_p, lb_p = q.dual_price_search()
        d0 = pc.phis[idx_p.max(1)]
        df = pd.DataFrame({"p_tot_dbm": ptot, "n": np.arange(pc.N), "proposed_latency": lat_p, "proposed_delta0": d0,
                           "proposed_delta_cls": pc.phis[idx_p[:, :2]].mean(1),
                           "proposed_delta_ret": pc.phis[idx_p[:, 2:]].mean(1), "proposed_eps_pd": lat_p / lb_p - 1})
        b = base[np.isclose(base.p_tot_dbm, ptot)]
        assert len(b) == len(df) and (b["n"].values == df["n"].values).all()
        for name in BASELINES:
            df[f"red_vs_{name}"] = 1 - df.proposed_latency.values / b[f"{name}_latency"].values
        per.append(df)
        r = {"r_c": rc, "p_tot_dbm": ptot, "n": len(df)}
        for name in BASELINES:
            x = df[f"red_vs_{name}"].replace([np.inf, -np.inf], np.nan).dropna()
            r.update({f"red_vs_{name}_mean": x.mean(), f"red_vs_{name}_median": x.median()})
        r.update({"proposed_share_rate": float((d0 > 0).mean()), "delta0_mean": float(d0.mean()),
                  "delta_cls_mean": float(df.proposed_delta_cls.mean()), "delta_ret_mean": float(df.proposed_delta_ret.mean()),
                  "certified_rate": float((df.proposed_eps_pd < 1e-6).mean()), "eps_pd_max": float(df.proposed_eps_pd.max())})
        rows.append(r)
        print(f"R_c={rc:g} P={ptot:g}: vs unicast {100 * r['red_vs_unicast_mean']:.1f}%, vs all-user sharing "
              f"{100 * r['red_vs_all_user_mean']:.2f}%, vs Common ratio {100 * r['red_vs_common_ratio_mean']:.1f}%; "
              f"share {100 * r['proposed_share_rate']:.1f}% ({time.time() - t0:.0f}s)", flush=True)
    od = out_dir("signaling")
    pd.DataFrame(rows).to_csv(od / f"summary_rc{rc:g}.csv", index=False)
    pd.concat(per, ignore_index=True).to_csv(od / f"per_realization_rc{rc:g}.csv.gz", index=False, compression="gzip",
                                             float_format="%.6g")
    print(f"saved summary_rc{rc:g}.csv ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-length", action="store_true")
    ap.add_argument("--rc", type=float, help="control rate R_c in bits per channel use")
    ap.add_argument("--fits-from", default=None)
    ap.add_argument("--code-length-from", default=None)
    ap.add_argument("--calib-from", default=None)
    args = ap.parse_args()
    cfg, css = configs()
    if args.code_length:
        calib = (Path(args.calib_from) if args.calib_from else out_dir()) / "calib"
        code_length(cfg, css, calib)
    if args.rc:
        run(cfg, args.rc, Path(args.fits_from) if args.fits_from else RESULTS_ROOT,
            Path(args.code_length_from) if args.code_length_from else RESULTS_ROOT)


if __name__ == "__main__":
    main()
