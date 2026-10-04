# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""System-level simulation: users, channel realizations, fitted parameters, and the allocation problem P1."""
import numpy as np

from .opt import AllocationProblem, snr_thresholds


def dbm2w(x):
    return 10.0 ** ((np.asarray(x, float) - 30.0) / 10.0)


def user_tasks(K, retrieval_fraction):
    """Task of every user: 'cls' (zero-shot classification) or 'ret' (image-text retrieval)."""
    n_ret = int(round(K * retrieval_fraction))
    return ["cls"] * (K - n_ret) + ["ret"] * n_ret


def draw_gains(rng, K, s):
    """Channel gains |h_k|^2 and distances (km): users uniformly distributed (in area) in the ring
    [d_min, d_max] around the BS, path loss a + b log10(d / km) dB, and Rayleigh fading."""
    d = np.sqrt(rng.uniform(s["d_min_m"] ** 2, s["d_max_m"] ** 2, K)) / 1000.0
    pl_db = s["pathloss_db"]["a"] + s["pathloss_db"]["b"] * np.log10(d)
    return 10.0 ** (-pl_db / 10.0) * rng.exponential(1.0, K), d


CSS_PARTITIONS = ("css", "subset")      # "subset" is the name of the CSS partition in the files of the paper


class FitTable:
    """Fitted Gompertz parameters (a, b, c), measured noiseless performance, and broadcast ratio zeta of CSS for
    every (model, task, K, correlation, SOR), as written by scripts/04_fit.py. The fits of the paper
    (paper_results/fit_params.json, which also hold the comparison partitions and call the broadcast ratio beta)
    are read as well."""

    def __init__(self, records):
        records = [r for r in records if (r.get("partition") or "css") in CSS_PARTITIONS]
        if not records or any(r.get("model", "gompertz") != "gompertz" for r in records):
            raise ValueError("expected Gompertz fits of the CSS partition (scripts/04_fit.py)")
        self.t = {(r["lm"], r["task"], int(r["K"]), r["corr"], round(float(r["delta"]), 3)): r for r in records}
        self.snr_range = (min(r["snr_lo"] for r in records), max(r["snr_hi"] for r in records))

    def deltas(self, lm, task, K, corr):
        return sorted(k[4] for k in self.t if k[:4] == (lm, task, K, corr))

    def zeta(self, lm, tasks, K, corr, deltas):
        """Broadcast ratio of every SOR (the largest over the tasks of the users)."""
        return np.array([max(_zeta(self.t[(lm, tk, K, corr, d)]) for tk in set(tasks)) for d in deltas])

    def g_ref(self, lm, tasks, K, corr):
        """Reference performance of each user: the measured performance without sharing and channel noise."""
        return np.array([float(self.t[(lm, tk, K, corr, 0.0)]["noiseless"]) for tk in tasks])

    def params(self, lm, tasks, K, corr, deltas):
        """dict delta -> (a_k, b_k, c_k) arrays over the users (according to the task of each user)."""
        out = {}
        for d in deltas:
            rs = [self.t[(lm, tk, K, corr, d)] for tk in tasks]
            out[d] = tuple(np.array([r[x] for r in rs]) for x in ("a", "b", "c"))
        return out

    def thresholds(self, lm, tasks, K, corr, g_th, deltas):
        """SNR thresholds (dB) of every user for every SOR, shape (n_delta, K)."""
        return snr_thresholds(self.params(lm, tasks, K, corr, deltas), g_th, deltas, self.snr_range)


def _zeta(record):
    return float(record["zeta"] if "zeta" in record else record["beta"])


def build_problem(ft, s, L, lm, K, corr, rho, p_tot_dbm, retrieval_fraction, gains):
    """Allocation problem of one setting on the given channel realizations (N, K). The requirement of user k is
    g_th = rho * g_ref; the SNR thresholds are computed for g_th + fit_margin to absorb the fitting error."""
    tasks = user_tasks(K, retrieval_fraction)
    phis = np.array([d for d in ft.deltas(lm, "cls", K, corr) if d <= s["sor_max"] + 1e-9])
    g_th = rho * ft.g_ref(lm, tasks, K, corr) + s["fit_margin"]
    problem = AllocationProblem(gains, ft.thresholds(lm, tasks, K, corr, g_th, phis), ft.zeta(lm, tasks, K, corr, phis),
                                phis, P_tot=float(dbm2w(p_tot_dbm)), N0=float(dbm2w(s["n0_dbm_hz"])),
                                B=s["bandwidth_hz"], L=L, n_img=s["n_img"])
    return problem, tasks
