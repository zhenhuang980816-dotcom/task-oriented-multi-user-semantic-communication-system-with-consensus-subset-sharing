# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Semantic encoder (JSCC encoder) and semantic decoder (JSCC decoder) of Section II-A, eqs. (1), (2), and (4).

Encoder: MLP D -> 1024 -> 1024 -> 2L (LayerNorm and GELU after each hidden layer); the output is read as L complex
symbols and scaled to unit average power, (1/L)||s||^2 = 1.
Decoder: MLP 2L -> 1024 -> 1024 -> D.
Training: per-sample SNR ~ U[snr_lo, snr_hi] dB over the equalized AWGN channel, cosine loss 1 - cos(f, f_hat) of
eq. (4); no task label is used.
"""
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .channel import awgn, power_normalize


def _mlp(d_in, d_hidden, d_out):
    return nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(),
        nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(),
        nn.Linear(d_hidden, d_out),
    )


class JSCC(nn.Module):
    def __init__(self, dim, n_symbols, hidden=1024):
        super().__init__()
        self.dim, self.L = dim, n_symbols
        self.enc = _mlp(dim, hidden, 2 * n_symbols)
        self.dec = _mlp(2 * n_symbols, hidden, dim)

    def encode(self, f):
        """f: (N, D) image embeddings -> unit-power symbols (N, L, 2), eq. (1)."""
        s = self.enc(f).view(-1, self.L, 2)
        return power_normalize(s)[0]

    def decode(self, s_hat):
        """s_hat: (..., L, 2) received symbols -> recovered embedding (..., D), eq. (2)."""
        return self.dec(s_hat.flatten(-2))

    def forward(self, f, snr_db, generator=None):
        return self.decode(awgn(self.encode(f), snr_db, generator))

    def config(self):
        return {"dim": self.dim, "n_symbols": self.L, "hidden": self.enc[0].out_features}


def cosine_loss(f, f_hat):
    """Training loss of eq. (4)."""
    return (1.0 - F.cosine_similarity(f, f_hat, dim=-1)).mean()


def train_jscc(model, f_train, f_val, cfg, device, log=print):
    """Train with AdamW and cosine annealing, early stopping on the validation loss.

    f_train / f_val: float tensors (N, D) (moved to device). cfg keys: lr, weight_decay, batch_size, max_epochs,
    patience, snr_lo, snr_hi, seed. Returns (best model, history).
    """
    model = model.to(device)
    f_train, f_val = f_train.to(device), f_val.to(device)
    g = torch.Generator(device=device).manual_seed(cfg["seed"])
    g_val = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)
    snr_val = torch.empty(len(f_val), device=device).uniform_(cfg["snr_lo"], cfg["snr_hi"], generator=g_val)
    noise_seed_val = cfg["seed"] + 2

    bs = cfg["batch_size"]
    steps = math.ceil(len(f_train) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["max_epochs"] * steps)

    def val_loss():
        model.eval()
        gv = torch.Generator(device=device).manual_seed(noise_seed_val)
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(f_val), 8192):
                f = f_val[i:i + 8192]
                s_hat = awgn(model.encode(f), snr_val[i:i + 8192], gv)
                tot += cosine_loss(f, model.decode(s_hat)).item() * len(f)
        model.train()
        return tot / len(f_val)

    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    model.train()
    for epoch in range(cfg["max_epochs"]):
        perm = torch.randperm(len(f_train), device=device, generator=g)
        run = 0.0
        for i in range(steps):
            f = f_train[perm[i * bs:(i + 1) * bs]]
            snr = torch.empty(len(f), device=device).uniform_(cfg["snr_lo"], cfg["snr_hi"], generator=g)
            s_hat = awgn(model.encode(f), snr, g)
            loss = cosine_loss(f, model.decode(s_hat))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
        vl = val_loss()
        hist.append({"epoch": epoch + 1, "train_loss": run / steps, "val_loss": vl, "lr": sched.get_last_lr()[0]})
        if vl < best - 1e-6:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if (epoch + 1) % 5 == 0 or epoch == 0:
            log(f"  epoch {epoch + 1:3d}  train {run / steps:.5f}  val {vl:.5f}  best {best:.5f}  ({time.time() - t0:.0f}s)")
        if bad >= cfg["patience"]:
            log(f"  early stop at epoch {epoch + 1}")
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def save_jscc(model, path, extra=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config(), "state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_jscc(path, device="cpu"):
    """Load a checkpoint written by save_jscc. The identity input-scaling buffers 'feat_mean' and 'feat_std' that the
    checkpoint of the paper also carries (zeros and ones for CLIP embeddings) are not used and are skipped."""
    ck = torch.load(path, map_location=device, weights_only=False)       # own checkpoints (config + versions)
    c = ck["config"]
    model = JSCC(c["dim"], c["n_symbols"], c["hidden"])
    model.load_state_dict({k: v for k, v in ck["state_dict"].items() if k not in ("feat_mean", "feat_std")})
    return model.to(device).eval(), ck.get("extra", {})
