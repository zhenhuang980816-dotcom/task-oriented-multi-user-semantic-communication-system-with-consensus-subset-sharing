# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Task performance of CSS versus the SOR and the SNR for every number of users and content correlation
(the measurements of the performance characterization in Section III-D).

    python scripts/03_css_sweep.py --model ViT-L-14 --dataset imagenet
    python scripts/03_css_sweep.py --model ViT-L-14 --dataset coco
    python scripts/03_css_sweep.py --model ViT-L-14 --dataset imagenet --corr class --K 4    # images of one class
    python scripts/03_css_sweep.py --model ViT-B-16 --dataset imagenet --corr class --K 4
For every SOR, the consensus tolerance is calibrated by bisection on the K users of each group, the tokens are sent
over the two-phase link with equal broadcast and private SNRs, and the task metric is averaged over all requests and
noise realizations. The noiseless point (snr_db = inf) gives the semantic distortion of the sharing alone. At the
SOR 0, the reference without any broadcast phase (partition `unicast`) is measured as well; scripts/04_fit.py pools
it with the CSS runs of the SOR 0, as in the paper.
Output: results/sweep_<model>_<dataset>.csv with the columns
    lm, task, K, corr, delta, snr_db, metric_mean, metric_std, n_eval, partition, tau, delta_measured, zeta
(rows of settings that are not rerun are kept, so that the sweep can be split over several runs).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from musc.css import calibrate_tolerance, consensus_subsets, sharing_stats, transmit, unicast_transmit  # noqa: E402
from musc.groups import load_groups  # noqa: E402
from musc.jscc import load_jscc  # noqa: E402
from musc.paths import jscc_path, results_dir  # noqa: E402
from musc.store import EVAL_SETS, evaluator_for  # noqa: E402
from musc.utils import device, load_config, seed_everything  # noqa: E402


@torch.no_grad()
def run_point(jscc, ev, S, grp, part, snr_db, reps, seed, dev):
    """Mean and standard deviation (over the noise realizations) of the task metric of all requests. part: a CSS
    partition, or None for the reference without broadcast."""
    G, K = grp.shape
    vals = []
    for r in range(reps):
        gen = torch.Generator(device=dev).manual_seed(seed + r)
        rx = unicast_transmit(S, snr_db, gen) if part is None else transmit(S, part, snr_db, snr_db, gen)
        f_hat = jscc.decode(rx).reshape(G * K, -1)
        vals.append(ev.score(f_hat, grp.reshape(-1))[1].float().mean().item())
    return float(np.mean(vals)), float(np.std(vals))


def measure(jscc, ev, S, grp, part, snrs, reps, seed, dev, base, extra):
    """Rows of one setting: every SNR of the grid and the noiseless point."""
    rows = []
    for snr in snrs:
        m, s = run_point(jscc, ev, S, grp, part, float(snr), reps, seed + 7919 * int(round(snr + 100)), dev)
        rows.append({**base, "snr_db": snr, "metric_mean": m, "metric_std": s, "n_eval": grp.numel() * reps, **extra})
    m, _ = run_point(jscc, ev, S, grp, part, float("inf"), 1, 0, dev)
    rows.append({**base, "snr_db": float("inf"), "metric_mean": m, "metric_std": 0.0, "n_eval": grp.numel(), **extra})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=list(EVAL_SETS))
    ap.add_argument("--L", type=int, help="tokens per image (default: jscc.L of the config)")
    ap.add_argument("--config", default="default")
    ap.add_argument("--corr", nargs="+", choices=["high", "medium", "low", "class"])
    ap.add_argument("--K", type=int, nargs="+")
    ap.add_argument("--deltas", type=float, nargs="+")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sw = cfg["sweep"]
    seed_everything(cfg["seed"])
    dev = device()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    jscc, _ = load_jscc(jscc_path(args.model, args.L or cfg["jscc"]["L"]), dev)
    ev, f, spec = evaluator_for(args.model, args.dataset, dev)
    S_all = jscc.encode(torch.as_tensor(f, device=dev))
    g = cfg["eval"]["snr_db"]
    snrs = np.arange(g["start"], g["stop"] + 1e-9, g["step"]).astype(float)
    reps = cfg["eval"]["noise_reps"]

    rows, t0 = [], time.time()
    for corr in args.corr or sw["corr"]:
        groups = torch.as_tensor(load_groups(args.dataset, corr, cfg, dev), device=dev)
        for K in args.K or sw["K"]:
            grp = groups[:, :K]
            S = S_all[grp]                                                    # (G, K, L, 2)
            for delta in args.deltas or sw["deltas"]:
                tau = calibrate_tolerance(S, delta)
                part = consensus_subsets(S, tau)
                st = sharing_stats(part)
                base = {"lm": args.model, "task": spec["task"], "K": K, "corr": corr, "delta": delta}
                rows += measure(jscc, ev, S, grp, part, snrs, reps, cfg["seed"], dev, base,
                                {"partition": "css", "tau": tau, "delta_measured": st["delta"], "zeta": st["zeta"]})
                if delta == 0:
                    rows += measure(jscc, ev, S, grp, None, snrs, reps, cfg["seed"], dev, base,
                                    {"partition": "unicast", "tau": float("nan"), "delta_measured": 0.0, "zeta": 0.0})
            print(f"  {corr:6s} K={K}: done ({time.time() - t0:.0f}s)", flush=True)

    out = results_dir() / f"sweep_{args.model}_{args.dataset}.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        key = ["corr", "K", "delta"]
        new = pd.concat([old[~old.set_index(key).index.isin(new.set_index(key).index)], new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"saved {out} ({len(rows)} rows, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
