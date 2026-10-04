# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Verification of the performance guarantee on the complete link (Section V).

For random channel realizations of the default setting, the SORs, bandwidth, and power are optimized by Algorithm 1,
and the optimized allocation is applied to the personalized CSS and the JSCC: the broadcast tokens are formed at the
broadcast level delta_0 = max_k delta_k, user k adopts the broadcast tokens within its own tolerance (SOR delta_k),
and receives the broadcast and private phases at its own SNRs. The task performance of user k is measured on its
task dataset (classification: ImageNet groups, retrieval: MSCOCO groups) and compared with its requirement.

    python scripts/06_closed_loop.py                 # every total transmit power of sim.p_tot_dbm_sweep
    python scripts/06_closed_loop.py --ptot 20
Output: results/closed_loop.csv (one row per user and channel realization; margin = measured - required).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from musc.css import calibrate_tolerance, consensus_subsets, personalize, transmit  # noqa: E402
from musc.fit import gompertz  # noqa: E402
from musc.groups import load_groups  # noqa: E402
from musc.jscc import load_jscc  # noqa: E402
from musc.paths import jscc_path, results_dir  # noqa: E402
from musc.store import evaluator_for  # noqa: E402
from musc.system import FitTable, build_problem, draw_gains, user_tasks  # noqa: E402
from musc.utils import device, load_config, load_json, seed_everything  # noqa: E402

_PARTS = {}


@torch.no_grad()
def measure(jscc, ev, S, grp, delta0, delta_k, snr_sh, snr_pr, reps, seed, dev, key):
    """Task performance of a user with SOR delta_k under the broadcast level delta0 and the SNR pair (sh, pr), averaged
    over all requests of the groups (the performance of a user depends only on its own SOR and SNRs)."""
    G, K = grp.shape
    if (key, delta0) not in _PARTS:                                        # CSS at the broadcast level
        _PARTS[(key, delta0)] = consensus_subsets(S, calibrate_tolerance(S, delta0))
    if (key, delta0, delta_k) not in _PARTS:                               # personalized SOR delta_k
        _PARTS[(key, delta0, delta_k)] = personalize(S, _PARTS[(key, delta0)], delta_k)
    part = _PARTS[(key, delta0, delta_k)]
    out = 0.0
    for r in range(reps):
        gen = torch.Generator(device=dev).manual_seed(seed + r)
        f_hat = jscc.decode(transmit(S, part, float(snr_sh), float(snr_pr), gen))
        out += ev.score(f_hat.reshape(G * K, -1), grp.reshape(-1))[1].float().mean().item() / reps
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="default")
    ap.add_argument("--n-real", type=int, default=100, help="channel realizations per total transmit power")
    ap.add_argument("--ptot", type=float, nargs="+", help="total transmit powers in dBm (default: sim.p_tot_dbm_sweep)")
    ap.add_argument("--fits", help="fitted parameters (default: results/fit_params.json); "
                                   "paper_results/fit_params.json uses the fits of the paper")
    args = ap.parse_args()
    cfg = load_config(args.config)
    s = cfg["sim"]
    L = cfg["jscc"]["L"]
    seed_everything(cfg["seed"])
    dev = device()
    torch.backends.cuda.matmul.allow_tf32 = True
    rd = results_dir()
    ft = FitTable(load_json(args.fits or rd / "fit_params.json"))
    lm, K, corr, rho = s["default_lm"], s["K"], s["default_corr"], s["rho"]
    rng = np.random.default_rng(cfg["seed"] + 900)
    gains, dists = map(np.array, zip(*[draw_gains(rng, K, s) for _ in range(args.n_real)]))
    tasks = user_tasks(K, s["retrieval_fraction"])

    jscc, _ = load_jscc(jscc_path(lm, L), dev)
    data = {}
    for task, ds in (("cls", "imagenet"), ("ret", "coco")):
        if task in tasks:
            ev, f, _ = evaluator_for(lm, ds, dev)
            grp = torch.as_tensor(load_groups(ds, corr, cfg, dev), device=dev)[:, :K]
            data[task] = (ev, jscc.encode(torch.as_tensor(f, device=dev))[grp], grp)

    rows = []
    for ptot in args.ptot or s["p_tot_dbm_sweep"]:
        pr, tasks = build_problem(ft, s, L, lm, K, corr, rho, ptot, s["retrieval_fraction"], gains)
        idx, lat, _ = pr.solve()
        g_th = rho * ft.g_ref(lm, tasks, K, corr)                          # requirement (without the fitting margin)
        params = ft.params(lm, tasks, K, corr, list(pr.phis))
        for n in range(args.n_real):
            if not np.isfinite(lat[n]):
                continue
            r = pr.result(n, idx[n])
            snr_sh = 10 * np.log10(pr.P * gains[n] / (pr.N0 * pr.B))
            snr_pr = 10 * np.log10(r["p"] * gains[n] / (pr.N0 * r["w"] * pr.B))
            for k in range(K):
                dk = float(r["deltas"][k])
                ev, S, grp = data[tasks[k]]
                m = measure(jscc, ev, S, grp, r["delta0"], dk, snr_sh[k], snr_pr[k], cfg["eval"]["noise_reps"],
                            cfg["seed"] + 31 * n + k, dev, tasks[k])
                eff = min(snr_sh[k], snr_pr[k]) if dk > 0 else snr_pr[k]       # effective SNR
                a, b, c = (x[k] for x in params[round(dk, 3)])
                rows.append({"p_tot_dbm": ptot, "n": n, "user": k, "task": tasks[k], "delta": dk, "delta0": r["delta0"],
                             "case": r["case"], "distance_m": dists[n][k] * 1e3, "snr_sh_db": snr_sh[k],
                             "snr_pr_db": snr_pr[k], "snr_th_db": r["gamma_th_db"][k],
                             "g_pred_at_eff": float(gompertz(eff, a, b, c)), "g_th": g_th[k], "measured": m,
                             "margin": m - g_th[k]})
        d = pd.DataFrame(rows)
        d = d[d.p_tot_dbm == ptot]
        print(f"  P_tot = {ptot:g} dBm: {len(d)} users, requirement met by {(d['margin'] >= 0).mean():.3f}, "
              f"minimum margin {d['margin'].min():+.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(rd / "closed_loop.csv", index=False)
    print(f"saved {rd / 'closed_loop.csv'}: requirement met by {(df['margin'] >= 0).mean():.3f} of {len(df)} users, "
          f"minimum margin {df['margin'].min():+.4f}")


if __name__ == "__main__":
    main()
