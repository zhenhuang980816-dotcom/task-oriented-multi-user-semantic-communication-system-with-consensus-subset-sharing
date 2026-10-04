# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Joint source-channel encoder T_alpha and decoder R_beta (Section III-A).

Encoder: MLP D -> 1024 -> 1024 -> 2L (LayerNorm + GELU after each hidden layer), reshaped to L complex tokens and
normalized to (1/L)||s||^2 = 1. Decoder: the symmetric MLP 2L -> 1024 -> 1024 -> D.
Training: the SNR of every sample is drawn uniformly from [snr_lo, snr_hi] dB, equalized AWGN channel, and the loss
1 - cos(f, f_hat) between the original and recovered CLIP embeddings (no task labels).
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
    def __init__(self, dim, n_tokens, hidden=1024):
        super().__init__()
        self.dim, self.L = dim, n_tokens
        self.enc = _mlp(dim, hidden, 2 * n_tokens)
        self.dec = _mlp(2 * n_tokens, hidden, dim)

    def encode(self, f):
        """f: (N, D) -> unit-power tokens (N, L, 2)."""
        return power_normalize(self.enc(f).view(-1, self.L, 2))[0]

    def decode(self, s_hat):
        """s_hat: (..., L, 2) -> recovered embedding (..., D)."""
        return self.dec(s_hat.flatten(-2))

    def forward(self, f, snr_db, generator=None):
        return self.decode(awgn(self.encode(f), snr_db, generator))

    def config(self):
        return {"dim": self.dim, "n_tokens": self.L, "hidden": self.enc[0].out_features}


def cosine_loss(f, f_hat):
    return (1.0 - F.cosine_similarity(f, f_hat, dim=-1)).mean()


def train_jscc(model, f_train, f_val, cfg, device, log=print):
    """AdamW with cosine annealing and early stopping on the validation loss.

    f_train, f_val: float tensors (N, D). cfg keys: lr, weight_decay, batch_size, max_epochs, patience, snr_lo,
    snr_hi, seed. Returns (best model, history).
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
                tot += cosine_loss(f, model.decode(awgn(model.encode(f), snr_val[i:i + 8192], gv))).item() * len(f)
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
            loss = cosine_loss(f, model.decode(awgn(model.encode(f), snr, g)))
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
    """Load a checkpoint written by save_jscc. Checkpoints of the experiment code of the paper are read as well: they
    call the number of tokens n_symbols and carry an input standardization, which is the identity for CLIP embeddings
    and is dropped here (the standardized ResNet-50 control of the paper is not part of this repository)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    c, state = ck["config"], dict(ck["state_dict"])
    mean, std = state.pop("feat_mean", None), state.pop("feat_std", None)
    identity = (mean is None or not bool(mean.any())) and (std is None or bool((std == 1).all()))
    if c.get("standardize") or not identity:
        raise ValueError(f"{path}: JSCC with input standardization (ResNet-50 control), not supported")
    model = JSCC(c["dim"], c.get("n_tokens", c.get("n_symbols")), c["hidden"])
    model.load_state_dict(state)
    return model.to(device).eval(), ck.get("extra", {})
