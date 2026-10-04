# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Task-performance model and SNR threshold (Sections III-D and IV).

For a given task and SOR delta, the task performance versus the SNR x in dB is modeled by the Gompertz function
    g(x) = c exp(-exp(-a (x - b))),     a > 0, 0 < c <= 1,
whose parameters minimize the mean square error to the measured performance (trust region reflective algorithm).
The minimum SNR that guarantees g >= g_th is
    x_th = b - ln(ln(c / g_th)) / a,    unattainable (+inf) if c <= g_th.
"""
import warnings

import numpy as np
from scipy.optimize import curve_fit


def gompertz(x_db, a, b, c):
    return c * np.exp(-np.exp(-a * (np.asarray(x_db, dtype=float) - b)))


def fit_gompertz(snr_db, metric, a_max=10.0):
    """Fit (a, b, c). Returns a dict with the parameters, R^2, and RMSE."""
    x, y = np.asarray(snr_db, float), np.asarray(metric, float)
    c0 = float(np.clip(y.max(), 1e-4, 1.0))
    half = np.where(y >= c0 / 2)[0]
    b0 = float(x[half[0]]) if len(half) else float(x.mean())
    bounds = ([1e-4, x.min() - 40.0, 1e-6], [a_max, x.max() + 40.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (a, b, c), _ = curve_fit(gompertz, x, y, p0=(0.3, b0, c0), bounds=bounds, method="trf", maxfev=20000)
    pred = gompertz(x, a, b, c)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"a": float(a), "b": float(b), "c": float(c), "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "rmse": float(np.sqrt(np.mean((y - pred) ** 2)))}


def snr_threshold_db(a, b, c, g_th):
    """Minimum SNR (dB) with g >= g_th; +inf if unattainable (c <= g_th)."""
    a, b, c, g_th = map(np.asarray, (a, b, c, g_th))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = b - np.log(np.log(c / g_th)) / a
    return np.where(c > g_th, out, np.inf)
