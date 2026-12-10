# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Task performance of CSS on mixed-task request groups (calibration half, Sections III-A and V-B).

    --sweep                 task performance of each task versus the SNR for every composition (n_cls, n_ret) of
                            scripts/03_make_request_groups.py, delta in Phi, SNR -15..25 dB plus the noiseless point;
                            all users at adoption ratio delta (mixed calibration of musc/mixed.py)
                            -> sweeps/mixed/sweep_cal_mixed_<corr>_c<n>r<m>_css.csv
    --adoption-tolerances   tau_0(delta_0) and the adoption tolerance tau_k(delta_0, delta_k) of each task for the
                            composition (2, 2) at the correlation level of the held-out validation (medium), used by
                            scripts/09_closed_loop.py and scripts/10_signaling.py
                            -> calib/adoption_tolerance_mixed_<corr>_c2r2.csv
    --only medium:2:2 ...   restrict --sweep to these settings
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from musc.css import adopt, adoption_tolerance_users, calibrate_tau_mixed, css_partition, two_phase_transmit  # noqa: E402
from musc.jscc import load_jscc  # noqa: E402
from musc.mixed import MixedGroup  # noqa: E402
from musc.paths import LM, jscc_path, out_dir  # noqa: E402
from musc.store import evaluator_for  # noqa: E402
from musc.utils import configs, device, seed_everything  # noqa: E402

MIXED_COMPOSITIONS = [(1, 1), (1, 2), (2, 2), (3, 2), (3, 3), (3, 4), (4, 4), (7, 1), (6, 2), (5, 3), (3, 5), (2, 6), (1, 7)]
MIXED_SETTINGS = [("medium", c) for c in MIXED_COMPOSITIONS] + [("high", (2, 2)), ("low", (2, 2))]


@torch.no_grad()
def sweep(cfg, css, jscc, enc, dev, settings):
    reps = cfg["eval"]["noise_reps"]
    g = cfg["eval"]["snr_db"]
    snrs = list(np.arange(g["start"], g["stop"] + 1e-9, g["step"]).astype(float))
    deltas = [round(d, 3) for d in css["sweep"]["deltas"]]
    od = out_dir("sweeps", "mixed")
    t0 = time.time()
    for corr, comp in settings:
        out = od / f"sweep_cal_mixed_{corr}_c{comp[0]}r{comp[1]}_css.csv"
        grp = MixedGroup("cal", corr, comp, enc, dev)
        rows = []
        for d in deltas:
            part, tau, thr = grp.css(d)
            zeta = part["shared"].float().mean().item()
            meas = {t: (part["mask"][:, u, :].float().mean().item()) for t, u in grp.users.items()}
            for snr in snrs + [float("inf")]:
                n_rep = reps if np.isfinite(snr) else 1
                vals = {t: [] for t in grp.users}
                for r in range(n_rep):
                    seed = cfg["seed"] + 7919 * int(round(snr + 100)) + r if np.isfinite(snr) else 0
                    gen = torch.Generator(device=dev).manual_seed(seed)
                    hat = two_phase_transmit(grp.S, None, snr, snr, gen, part=part)
                    for t, v in grp.score_tasks(jscc.decode(hat)).items():
                        vals[t].append(v)
                for t in grp.users:
                    rows.append({"partition": "CSS", "lm": LM, "task": t, "K": grp.K, "corr": corr, "n_cls": comp[0],
                                 "n_ret": comp[1], "delta": d, "snr_db": snr, "metric_mean": float(np.mean(vals[t])),
                                 "metric_std": float(np.std(vals[t])), "n_eval": len(grp.users[t]) * len(grp.gi) * n_rep,
                                 "tau0": tau, "tau_k": thr.get(t), "delta_measured": meas[t], "zeta": zeta, "half": "cal"})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"  mixed sweep {corr} {comp} done ({time.time() - t0:.0f}s)", flush=True)


@torch.no_grad()
def adoption_tolerances(css, enc, dev):
    deltas = [round(d, 3) for d in css["sweep"]["deltas"] if d > 0]
    for corr in [css["closed_loop"]["corr"]]:
        grp = MixedGroup("cal", corr, (2, 2), enc, dev)
        rows = []
        for d0 in deltas:
            tau0 = calibrate_tau_mixed(grp.S, list(grp.users.values()), d0)
            part0 = css_partition(grp.S, tau0)
            for t, u in grp.users.items():
                for dk in [d for d in deltas if d <= d0 + 1e-9]:
                    thr = adoption_tolerance_users(grp.S, part0, dk, u)
                    m = adopt(grp.S, part0, thr)["mask"][:, u, :].float().mean().item()
                    rows.append({"corr": corr, "n_cls": 2, "n_ret": 2, "task": t, "delta0": d0, "delta": dk, "tau0": tau0,
                                 "tau_k": thr, "delta_measured": m, "zeta0": part0["shared"].float().mean().item()})
        out = out_dir("calib") / f"adoption_tolerance_mixed_{corr}_c2r2.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"saved {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--adoption-tolerances", action="store_true")
    ap.add_argument("--only", nargs="+", help="sweep only these settings, e.g. medium:2:2 high:2:2")
    args = ap.parse_args()
    cfg, css = configs()
    seed_everything(cfg["seed"])
    dev = device()
    torch.backends.cuda.matmul.allow_tf32 = True
    jscc, _ = load_jscc(jscc_path(LM, cfg["jscc"]["L"]), dev)
    ev_cls, f_cls, _ = evaluator_for(LM, "imagenet", dev)
    ev_ret, f_ret, _ = evaluator_for(LM, "coco", dev)
    with torch.no_grad():
        enc = (ev_cls, ev_ret, jscc.encode(torch.as_tensor(f_cls, device=dev)),
               jscc.encode(torch.as_tensor(f_ret, device=dev)))
    if args.sweep:
        settings = MIXED_SETTINGS
        if args.only:
            want = {(o.split(":")[0], (int(o.split(":")[1]), int(o.split(":")[2]))) for o in args.only}
            settings = [x for x in MIXED_SETTINGS if x in want]
        sweep(cfg, css, jscc, enc, dev, settings)
    if args.adoption_tolerances:
        adoption_tolerances(css, enc, dev)


if __name__ == "__main__":
    main()
