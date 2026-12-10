# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Task performance function and SNR threshold (Section III-A).

Gompertz function of the SNR in dB, eq. (20):   g = c exp(-exp(-a (x_dB - b)))
with slope a > 0, SNR location b (dB), and upper asymptote 0 < c <= 1. The parameters minimize the MSE of eq. (21)
by the trust region reflective algorithm (scipy.optimize.curve_fit with bounds). The SNR threshold of a design
target g~ < c is the closed-form inverse of eq. (22):   x_th = b - ln(ln(c / g~)) / a.
"""
import warnings

import numpy as np
from scipy.optimize import curve_fit

MODEL = "gompertz"


def gompertz(x_db, a, b, c):
    """g = c exp(-exp(-a (x_dB - b))), eq. (20)."""
    return c * np.exp(-np.exp(-a * (np.asarray(x_db, dtype=float) - b)))


def perf(x_db, a, b, c):
    """Task performance predicted by the task performance function at the SNR x_db (dB)."""
    return gompertz(x_db, a, b, c)


def fit_perf(snr_db, metric, a_max=10.0):
    """Fit (a, b, c) of eq. (20) with a > 0 and 0 < c <= 1 by minimizing eq. (21). Returns the parameters and the
    fit quality (R^2, RMSE)."""
    x, y = np.asarray(snr_db, float), np.asarray(metric, float)
    c0 = float(np.clip(y.max(), 1e-4, 1.0))
    half = np.where(y >= c0 / 2)[0]
    b0 = float(x[half[0]]) if len(half) else float(x.mean())
    p0 = (0.3, b0, c0)
    bounds = ([1e-4, x.min() - 40.0, 1e-6], [a_max, x.max() + 40.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (a, b, c), _ = curve_fit(gompertz, x, y, p0=p0, bounds=bounds, maxfev=20000)
    pred = gompertz(x, a, b, c)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    return {"a": float(a), "b": float(b), "c": float(c), "r2": r2, "rmse": rmse, "model": MODEL}


def snr_threshold_db(a, b, c, g_th):
    """SNR threshold (dB) of eq. (22) for the design target g_th; +inf if unattainable (c <= g_th)."""
    a, b, c, g_th = map(np.asarray, (a, b, c, g_th))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = b - np.log(np.log(c / g_th)) / a
    return np.where(c > g_th, out, np.inf)
