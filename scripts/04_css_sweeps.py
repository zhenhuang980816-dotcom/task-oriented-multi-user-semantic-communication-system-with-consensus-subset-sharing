# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Task performance of CSS on single-task request groups versus the SNR (Sections III-A and V-B).

One mode per call; every measured point is the mean over the request groups of the per-user metric, averaged over
three noise realizations (one for the noiseless point). The calibration-half outputs feed the Gompertz fits
(scripts/06_fit_task_performance.py), and the held-out outputs validate them.

    --half cal --dataset D     sweep over (correlation, K, delta, SNR) on calibration groups: medium correlation with
                               K = 2..8, high and low correlation with K = 4, delta in Phi, SNR -15..25 dB in 1 dB steps
                               plus the noiseless point. The consensus tolerance tau_0 of every (correlation, K, delta)
                               is calibrated by bisection so that the mean adoption ratio equals delta (Section III-A).
                               -> sweeps/sweep_cal_<D>_css.csv, calib/tau0_<D>.csv
    --half test --dataset D    the same sweep on held-out groups with the calibration tau_0 (no re-calibration); the
                               adoption and broadcast ratios measured on the held-out groups are recorded
                               -> sweeps/sweep_test_<D>_css.csv, calib/tau0_test_measured_<D>.csv
    --adoption-tolerances --dataset D
                               adoption tolerances tau_k(delta_0, delta_k) of eq. (8) on calibration groups (K = 4,
                               medium and low correlation): mean adoption ratio delta_k under the broadcast stream of
                               level delta_0 -> calib/adoption_tolerance_<D>.csv
    --unequal-snr --dataset D  unequal broadcast and private SNRs on held-out groups (K = 4, medium correlation) for the
                               check of the effective SNR of eq. (19) -> sweeps/unequal_snr_test_<D>.csv
    --adoption-check --dataset D
                               held-out groups (K = 4, medium correlation): users at delta_k under the broadcast stream
                               of level delta_0 > delta_k versus all users at delta_k (Section V-B, 176 evaluations)
                               -> sweeps/adoption_check_test_<D>.csv
    --partition-points         CSS points of the partition comparison of Fig. 4 (K = 4, medium correlation, calibration
                               half, 10 dB, 0 dB, and noiseless; noise seeds of the comparison)
                               -> sweeps/partition_css_cal.csv
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from musc.css import adopt, adoption_tolerance, calibrate_tau, css_partition, css_stats, two_phase_transmit  # noqa: E402
from musc.jscc import load_jscc  # noqa: E402
from musc.paths import LM, jscc_path, load_groups, out_dir  # noqa: E402
from musc.store import evaluator_for  # noqa: E402
from musc.utils import configs, device, seed_everything, write_json  # noqa: E402


def tau0_table_path(dataset):
    return out_dir("calib") / f"tau0_{dataset}.csv"


def load_tau0(dataset, root):
    t = pd.read_csv(Path(root) / "calib" / f"tau0_{dataset}.csv")
    return {(r["corr"], int(r["K"]), round(float(r["delta"]), 3)): float(r["tau0"]) for _, r in t.iterrows()}


def load_adoption_tolerances(dataset, root):
    t = pd.read_csv(Path(root) / "calib" / f"adoption_tolerance_{dataset}.csv")
    return {(r["corr"], int(r["K"]), round(float(r["delta0"]), 3), round(float(r["delta"]), 3)): float(r["tau_k"])
            for _, r in t.iterrows()}


def snr_grid(cfg, args):
    if args.snrs:
        return [float(x) for x in args.snrs]
    g = cfg["eval"]["snr_db"]
    return list(np.arange(g["start"], g["stop"] + 1e-9, g["step"]).astype(float))


def measure(jscc, ev, grp, S, part, snr_sh, snr_pr, reps, seed, dev):
    """Mean and std (over noise realizations with seeds seed, seed + 1, ...) of the per-user metric of one setting."""
    G, K = grp.shape
    vals = []
    for r in range(reps):
        gen = torch.Generator(device=dev).manual_seed(seed + r)
        hat = two_phase_transmit(S, None, snr_sh, snr_pr, gen, part=part)
        f_hat = jscc.decode(hat).reshape(G * K, -1)
        vals.append(ev.score(f_hat, grp.reshape(-1))[1].float().mean().item())
    return float(np.mean(vals)), float(np.std(vals))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", choices=["cal", "test"])
    ap.add_argument("--dataset", choices=["imagenet", "coco"])
    ap.add_argument("--corr", nargs="+", help="restrict the sweep to these correlation levels")
    ap.add_argument("--K", type=int, nargs="+", help="with --corr: numbers of users (default 4)")
    ap.add_argument("--deltas", type=float, nargs="+")
    ap.add_argument("--snrs", type=float, nargs="+", help="finite SNRs (dB); the noiseless point is always added")
    ap.add_argument("--suffix", default="", help="output file suffix (partial sweeps)")
    ap.add_argument("--adoption-tolerances", action="store_true")
    ap.add_argument("--unequal-snr", action="store_true")
    ap.add_argument("--adoption-check", action="store_true")
    ap.add_argument("--partition-points", action="store_true")
    ap.add_argument("--calib-from", default=None,
                    help="directory holding calib/ (default: the results root; paper_results/ for a replay)")
    args = ap.parse_args()
    cfg, css = configs()
    sw = css["sweep"]
    seed_everything(cfg["seed"])
    dev = device()
    L = cfg["jscc"]["L"]
    reps = cfg["eval"]["noise_reps"]
    jscc, _ = load_jscc(jscc_path(LM, L), dev)
    calib_root = Path(args.calib_from) if args.calib_from else out_dir()
    deltas = [round(d, 3) for d in (args.deltas or sw["deltas"])]
    t0 = time.time()
    rows = []

    if args.partition_points:                              # CSS points of Fig. 4
        K = 4
        for ds in ("imagenet", "coco"):
            ev, f, spec = evaluator_for(LM, ds, dev)
            grp = torch.as_tensor(load_groups(ds, "cal", "medium"), device=dev)[:, :K]
            S = jscc.encode(torch.as_tensor(f, device=dev))[grp]
            G = len(grp)
            for d in deltas:
                tau = calibrate_tau(S, d) if d > 0 else 0.0
                part = css_partition(S, tau)
                zeta = css_stats(part)["zeta"]
                for snr in list(sw["partition_snr"]) + [float("inf")]:
                    vals = []
                    for r in range(reps if np.isfinite(snr) else 1):
                        gen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 101 * r + int(10 * d))
                        hat = two_phase_transmit(S, None, snr, snr, gen, part=part)
                        vals.append(ev.score(jscc.decode(hat).reshape(G * K, -1), grp.reshape(-1))[1].float().mean().item())
                    rows.append({"dataset": ds, "task": spec["task"], "partition": "CSS", "delta": d, "zeta": zeta,
                                 "cu": (zeta + K * (1 - d)) / K, "snr_db": snr, "metric": float(np.mean(vals)),
                                 "metric_std": float(np.std(vals)), "n_queries": G * K, "half": "cal"})
                print(f"  {ds} delta={d} done ({time.time() - t0:.0f}s)", flush=True)
        out = out_dir("sweeps") / "partition_css_cal.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"saved {out}")
        return

    # the measurements below use TF32 matrix products where the GPU supports them (as in the experiments of the paper;
    # the partition comparison above does not)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert args.dataset, "--dataset is required"
    ev, f, spec = evaluator_for(LM, args.dataset, dev)
    S_all = jscc.encode(torch.as_tensor(f, device=dev))

    def groups(half, corr):
        return torch.as_tensor(load_groups(args.dataset, half, corr), device=dev)

    if args.adoption_tolerances:                           # tau_k(delta_0, delta_k) on the calibration half
        tau = load_tau0(args.dataset, calib_root)
        for corr, K in itertools.product(sw["adoption_corr"], sw["adoption_K"]):
            S = S_all[groups("cal", corr)[:, :K]]
            for d0 in [d for d in deltas if d > 0]:
                part0 = css_partition(S, tau[(corr, K, d0)])
                zeta0 = part0["shared"].float().mean().item()
                for dk in [d for d in deltas if 0 < d <= d0 + 1e-9]:
                    thr = adoption_tolerance(S, part0, dk)
                    m = adopt(S, part0, thr)["mask"]
                    rows.append({"lm": LM, "dataset": args.dataset, "task": spec["task"], "corr": corr, "K": K,
                                 "delta0": d0, "delta": dk, "tau0": tau[(corr, K, d0)], "tau_k": thr,
                                 "delta_measured": m.float().mean().item(), "zeta0": zeta0})
            print(f"  adoption tolerances {corr} K={K} done ({time.time() - t0:.0f}s)", flush=True)
        out = out_dir("calib") / f"adoption_tolerance_{args.dataset}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"saved {out}")
        return

    if args.unequal_snr:                                   # broadcast SNR != private SNR, held-out half
        tau = load_tau0(args.dataset, calib_root)
        grid = sw["unequal_snr_grid"]
        corr, K = "medium", 4
        grp = groups("test", corr)[:, :K]
        S = S_all[grp]
        for d in sw["unequal_snr_deltas"]:
            d = round(d, 3)
            part = css_partition(S, tau[(corr, K, d)])
            st = css_stats(part)
            for sh, pr in itertools.product(grid, grid):
                seed = cfg["seed"] + 7919 * int(sh + 100) + int(pr + 100)
                m, s = measure(jscc, ev, grp, S, part, sh, pr, reps, seed, dev)
                rows.append({"partition": "CSS", "lm": LM, "task": spec["task"], "K": K, "corr": corr,
                             "delta": d, "snr_sh_db": sh, "snr_pr_db": pr, "metric_mean": m, "metric_std": s,
                             "n_eval": grp.numel() * reps, "delta_measured": st["delta"], "zeta": st["zeta"]})
            print(f"  unequal SNRs delta={d} done ({time.time() - t0:.0f}s)", flush=True)
        out = out_dir("sweeps") / f"unequal_snr_test_{args.dataset}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"saved {out}")
        return

    if args.adoption_check:                                # delta_k under level delta_0 versus all users at delta_k
        tau, thr = load_tau0(args.dataset, calib_root), load_adoption_tolerances(args.dataset, calib_root)
        corr, K = "medium", 4
        grp = groups("test", corr)[:, :K]
        S = S_all[grp]
        G = len(grp)
        score = lambda hat: ev.score(jscc.decode(hat).reshape(G * K, -1), grp.reshape(-1))[1].float().mean().item()  # noqa: E731
        common = {d: css_partition(S, tau[(corr, K, d)]) for d in deltas if d > 0}
        for d0 in sw["adoption_check_levels"]:
            part0 = common[d0]
            for dk in [d for d in deltas if 0 < d < d0 - 1e-9]:
                part = adopt(S, part0, thr[(corr, K, d0, dk)])
                for snr in (float("inf"), 10.0, 5.0, 0.0):
                    vals = {}
                    for name, p in (("metric_at_level", part), ("metric_all_at_delta_k", common[dk])):
                        gen = torch.Generator(device=dev).manual_seed(7)
                        vals[name] = score(two_phase_transmit(S, None, snr, snr, gen, part=p))
                    rows.append({"dataset": args.dataset, "task": spec["task"], "delta0": d0, "delta_k": dk,
                                 "snr": snr, **vals, "diff": vals["metric_at_level"] - vals["metric_all_at_delta_k"],
                                 "delta_k_measured_at_level": part["mask"].float().mean().item(),
                                 "delta_k_measured_all": common[dk]["mask"].float().mean().item()})
            print(f"  adoption check delta0={d0} done ({time.time() - t0:.0f}s)", flush=True)
        out = out_dir("sweeps") / f"adoption_check_test_{args.dataset}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"saved {out}")
        return

    # ---------------- task performance versus SNR ----------------
    assert args.half, "--half is required"
    if args.corr:
        settings = [(c, K) for c in args.corr for K in (args.K or [4])]
    else:
        settings = [("medium", K) for K in sw["medium_K"]] + [(c, K) for c in sw["other_corr"] for K in sw["other_corr_K"]]
    snrs = snr_grid(cfg, args)
    tau_cal = load_tau0(args.dataset, calib_root) if args.half == "test" else None
    tau_rows = []
    for corr, K in settings:
        grp = groups(args.half, corr)[:, :K]
        S = S_all[grp]
        for delta in deltas:
            tau = calibrate_tau(S, delta) if tau_cal is None else tau_cal[(corr, K, delta)]
            part = css_partition(S, tau)
            st = css_stats(part)
            tau_rows.append({"lm": LM, "dataset": args.dataset, "task": spec["task"], "corr": corr, "K": K,
                             "delta": delta, "tau0": tau, "delta_measured": st["delta"], "zeta": st["zeta"]})
            extra = {"partition": "CSS", "tau0": tau, "delta_measured": st["delta"], "zeta": st["zeta"], "half": args.half}
            for snr in snrs:
                seed = cfg["seed"] + 7919 * int(round(snr + 100))
                m, s = measure(jscc, ev, grp, S, part, snr, snr, reps, seed, dev)
                rows.append({"lm": LM, "task": spec["task"], "K": K, "corr": corr, "delta": delta,
                             "snr_db": snr, "metric_mean": m, "metric_std": s, "n_eval": grp.numel() * reps, **extra})
            m, _ = measure(jscc, ev, grp, S, part, float("inf"), float("inf"), 1, 0, dev)
            rows.append({"lm": LM, "task": spec["task"], "K": K, "corr": corr, "delta": delta,
                         "snr_db": float("inf"), "metric_mean": m, "metric_std": 0.0, "n_eval": grp.numel(), **extra})
        print(f"  {args.half} {corr} K={K}: done ({time.time() - t0:.0f}s)", flush=True)
    out = out_dir("sweeps") / f"sweep_{args.half}_{args.dataset}_css{args.suffix}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    if args.half == "cal" and not args.suffix:
        pd.DataFrame(tau_rows).to_csv(tau0_table_path(args.dataset), index=False)
    if args.half == "test":
        pd.DataFrame(tau_rows).to_csv(out_dir("calib") / f"tau0_test_measured_{args.dataset}{args.suffix}.csv",
                                      index=False)
    write_json({"half": args.half, "dataset": args.dataset, "settings": settings, "deltas": deltas, "snrs": snrs,
                "reps": reps, "seconds": time.time() - t0}, out_dir("logs") / f"{out.stem}.json")
    print(f"saved {out} ({len(rows)} rows, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
