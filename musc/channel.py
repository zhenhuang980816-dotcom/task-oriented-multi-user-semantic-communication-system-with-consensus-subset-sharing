# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Equalized AWGN channel for complex semantic tokens.

Complex tokens are stored as real tensors of shape (..., L, 2) (last axis: real and imaginary parts). After
equalization, a unit-power token stream received at SNR gamma is s + n with n ~ CN(0, 1/gamma), i.e. each real
component of the noise has variance 1/(2 gamma).
"""
import torch

EPS = 1e-12


def symbol_power(s):
    """Average power per complex token, (1/L)||s||^2, over the last two axes -> (..., 1, 1)."""
    return s.pow(2).sum(-1, keepdim=True).mean(-2, keepdim=True)


def power_normalize(s):
    """Scale each token vector to unit average power. Returns (normalized tokens, power)."""
    p = symbol_power(s)
    return s / p.clamp_min(EPS).sqrt(), p


def _snr_tensor(snr_db, s):
    """Broadcast an SNR (scalar or tensor over the leading axes of s) to shape (..., 1, 1)."""
    t = torch.as_tensor(snr_db, dtype=s.dtype, device=s.device)
    while t.dim() < s.dim():
        t = t.unsqueeze(-1)
    return t


def awgn(s, snr_db, generator=None):
    """Add CN(0, 1/gamma) noise to unit-power tokens s of shape (..., L, 2).

    snr_db: scalar or tensor broadcastable to s.shape[:-2] (per-sample SNR in dB); +inf gives a noiseless channel.
    """
    snr = _snr_tensor(snr_db, s)
    sigma = torch.sqrt(0.5 * 10.0 ** (-snr / 10.0))
    noise = torch.randn(s.shape, generator=generator, device=s.device, dtype=s.dtype)
    return s + sigma * noise
