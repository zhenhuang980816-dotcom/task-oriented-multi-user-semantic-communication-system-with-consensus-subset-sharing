# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Held-out validation of the allocated operating points (Section V-E, Fig. 9(b)).

    python scripts/09_closed_loop.py [--fits-from DIR] [--calib-from DIR] [--ptot P ...] [--realizations N]
For each P_tot = 10..40 dBm, the proposed system allocates 50 channel realizations of the default scenario (two
classification and two retrieval users, medium correlation, mixed-task profiles). Each allocation is replayed on the
mixed-task request groups of the held-out half: CSS at the selected broadcast level with the calibrated tolerances,
the broadcast stream received at the broadcast SNR of eq. (11) and the private streams at the private SNRs of eq. (15),
three noise realizations. The margin of user k is its measured mean task performance minus g_th = rho g_ref
(4 users x 50 realizations x 7 powers = 1,400 operating points).
Output: results/closed_loop.csv (one row per operating point).
--fits-from / --calib-from: directories holding fit_params*.json and calib/ (default: the results root).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from musc.css import two_phase_transmit  # noqa: E402
from musc.jscc import load_jscc  # noqa: E402
from musc.mixed import MixedGroup, MixedTolerances  # noqa: E402
from musc.paths import LM, RESULTS_ROOT, jscc_path, out_dir  # noqa: E402
from musc.store import evaluator_for  # noqa: E402
from musc.system import build_problem, draw_gains, profile_table  # noqa: E402
from musc.utils import configs, device, seed_everything  # noqa: E402

K = 4


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits-from", default=None)
    ap.add_argument("--calib-from", default=None)
    ap.add_argument("--ptot", type=float, nargs="+", help="subset of the transmit powers (dBm)")
    ap.add_argument("--realizations", type=int, nargs="+", help="subset of the realization indices")
    args = ap.parse_args()
    cfg, css = configs()
    s = cfg["sim"]
    cl = css["closed_loop"]
    reps = cfg["eval"]["noise_reps"]
    seed_everything(cfg["seed"])
    dev = device()
    torch.backends.cuda.matmul.allow_tf32 = True
    L = cfg["jscc"]["L"]
    ft = profile_table("mixed", Path(args.fits_from) if args.fits_from else RESULTS_ROOT)
    calib = (Path(args.calib_from) if args.calib_from else out_dir()) / "calib"
    jscc, _ = load_jscc(jscc_path(LM, L), dev)
    ev_cls, f_cls, _ = evaluator_for(LM, "imagenet", dev)
    ev_ret, f_ret, _ = evaluator_for(LM, "coco", dev)
    enc = (ev_cls, ev_ret, jscc.encode(torch.as_tensor(f_cls, device=dev)), jscc.encode(torch.as_tensor(f_ret, device=dev)))
    rows = []
    t0 = time.time()
    corr = cl["corr"]
    grp = MixedGroup("test", corr, (2, 2), enc, dev)
    tol = MixedTolerances(calib / f"adoption_tolerance_mixed_{corr}_c2r2.csv")
    cache = {}
    rng = np.random.default_rng(cfg["seed"] + cl["seed_offset"])
    gains = np.array([draw_gains(rng, K, s)[0] for _ in range(cl["n_real"])])
    for ptot in s["p_tot_dbm_sweep"]:
        if args.ptot and not any(np.isclose(ptot, x) for x in args.ptot):
            continue
        pc, tasks = build_problem(ft, s, L, s["default_lm"], K, corr, s["rho"], ptot, s["retrieval_fraction"], gains)
        idx, lat, _ = pc.dual_price_search()
        assert tasks == grp.tasks
        g_ref = ft.g_ref(s["default_lm"], tasks, K, corr)
        for n in range(len(gains)):
            if args.realizations and n not in args.realizations:
                continue
            r = pc.result(n, idx[n])
            dks, d0 = [float(x) for x in r["deltas"]], float(r["delta0"])
            part = tol.partition(grp, d0, dks, cache)
            snr_sh = 10 * np.log10(pc.P * gains[n] / (pc.N0 * pc.B))                      # eq. (11)
            snr_pr = 10 * np.log10(r["p"] * gains[n] / (pc.N0 * r["w"] * pc.B))           # eq. (15)
            meas = np.zeros(K)
            for rep in range(reps):
                gen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 37 * n + rep)
                hat = two_phase_transmit(grp.S, None, torch.as_tensor(snr_sh, dtype=torch.float32, device=dev)[None],
                                         torch.as_tensor(snr_pr, dtype=torch.float32, device=dev)[None], gen, part=part)
                meas += grp.score_users(jscc.decode(hat)) / reps
            for k in range(K):
                g_th = s["rho"] * g_ref[k]
                rows.append({"p_tot_dbm": ptot, "n": n, "user": k, "task": tasks[k], "delta": dks[k], "delta0": d0,
                             "snr_sh_db": snr_sh[k], "snr_pr_db": snr_pr[k], "g_th": g_th, "measured": float(meas[k]),
                             "margin": float(meas[k]) - g_th})
        d = pd.DataFrame(rows)
        d = d[d.p_tot_dbm == ptot]
        print(f"  closed loop P={ptot:g}: {len(d)} points, met {(d.margin >= 0).mean():.3f}, min margin "
              f"{d.margin.min():+.4f} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_ROOT / "closed_loop.csv", index=False)
    print(f"saved closed_loop.csv: {len(df)} operating points, met {(df.margin >= 0).mean():.4f}, "
          f"min margin {df.margin.min():+.4f}")


if __name__ == "__main__":
    main()
