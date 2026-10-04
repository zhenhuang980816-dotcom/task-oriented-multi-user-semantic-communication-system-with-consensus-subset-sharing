# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Train the JSCC on the CLIP embeddings and evaluate the task performance without sharing versus the SNR.

    python scripts/02_train_jscc.py --model ViT-L-14
    python scripts/02_train_jscc.py --model ViT-B-16
Outputs: cache/jscc/<model>/L<L>.pt, results/jscc_<model>_L<L>.csv (task performance versus the SNR without
sharing), results/jscc_<model>_L<L>_history.json (training curve).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from musc.channel import awgn  # noqa: E402
from musc.jscc import JSCC, save_jscc, train_jscc  # noqa: E402
from musc.paths import jscc_path, results_dir  # noqa: E402
from musc.store import evaluator_for, load_train_set  # noqa: E402
from musc.utils import device, load_config, run_info, save_json, seed_everything  # noqa: E402


def snr_grid(cfg):
    g = cfg["eval"]["snr_db"]
    return np.arange(g["start"], g["stop"] + 1e-9, g["step"]).astype(float)


@torch.no_grad()
def delta0_curve(jscc, ev, f, snrs, reps, seed, dev):
    """Task metric versus the SNR without sharing over all evaluation images, and the noiseless metric."""
    f = torch.as_tensor(f, device=dev)
    idx = torch.arange(len(f), device=dev)
    s = jscc.encode(f)
    rows = []
    for snr in snrs:
        vals = []
        for r in range(reps):
            g = torch.Generator(device=dev).manual_seed(seed + 1000 * r + int(round(snr * 10)) + 100000)
            vals.append(ev.score(jscc.decode(awgn(s, float(snr), g)), idx)[1].float().mean().item())
        rows.append((snr, float(np.mean(vals)), float(np.std(vals))))
    clean = ev.score(jscc.decode(s), idx)[1].float().mean().item()
    return rows, clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--L", type=int, help="tokens per image (default: jscc.L of the config)")
    ap.add_argument("--config", default="default")
    args = ap.parse_args()
    cfg = load_config(args.config)
    jc = dict(cfg["jscc"], seed=cfg["seed"])
    L = args.L or jc["L"]
    seed_everything(cfg["seed"])
    dev = device()
    torch.backends.cuda.matmul.allow_tf32 = True
    rd = results_dir()

    feats = load_train_set(args.model, jc["train_sets"])
    perm = np.random.default_rng(cfg["seed"]).permutation(len(feats))
    n_val = int(round(jc["val_fraction"] * len(feats)))
    f_val, f_tr = torch.from_numpy(feats[perm[:n_val]]), torch.from_numpy(feats[perm[n_val:]])
    print(f"[{args.model}] train {len(f_tr)} / val {len(f_val)} embeddings from {jc['train_sets']}, dim {feats.shape[1]}")

    seed_everything(cfg["seed"] + L)
    model = JSCC(feats.shape[1], L, jc["hidden"])
    t0 = time.time()
    model, hist = train_jscc(model, f_tr, f_val, jc, dev)
    dt = time.time() - t0
    save_jscc(model, jscc_path(args.model, L), extra={"train_sets": jc["train_sets"], "seconds": dt, **run_info()})
    save_json({"L": L, "history": hist, "seconds": dt, "config": jc}, rd / f"jscc_{args.model}_L{L}_history.json")
    print(f"[{args.model}] L={L}: trained in {dt:.0f}s, best validation loss {min(h['val_loss'] for h in hist):.5f}")

    rows = []
    for ds in ("imagenet", "coco"):
        ev, f, spec = evaluator_for(args.model, ds, dev)
        curve, clean = delta0_curve(model, ev, f, snr_grid(cfg), cfg["eval"]["noise_reps"], cfg["seed"], dev)
        rows += [{"lm": args.model, "L": L, "task": spec["task"], "dataset": ds, "metric": spec["metric"],
                  "snr_db": snr, "metric_mean": m, "metric_std": s, "noiseless_jscc": clean} for snr, m, s in curve]
        print(f"    {ds}: noiseless {spec['metric']} = {clean:.4f}; "
              + ", ".join(f"{snr:+.0f} dB {m:.3f}" for snr, m, _ in curve[::5]))
    pd.DataFrame(rows).to_csv(rd / f"jscc_{args.model}_L{L}.csv", index=False)


if __name__ == "__main__":
    main()
