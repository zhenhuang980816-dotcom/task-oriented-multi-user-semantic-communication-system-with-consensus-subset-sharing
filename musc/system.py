# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Simulation setting of Section V-A and the instances of problem P1 of eq. (26).

    ProfileTable        fitted task performance functions (a, b, c), requirement reference g_ref, and broadcast ratio
                        zeta of CSS per (task, K, correlation, adoption ratio), from single-task request groups
    MixedProfileTable   the same with the profiles of mixed-task request groups for groups whose users perform both
                        tasks (same composition n_cls, n_ret); single-task groups keep the single-task profiles
    draw_gains          channel gains |h_k|^2: users uniform in area at 50 to 500 m, path loss 128.1 + 37.6 log10(d)
                        dB (d in km), Rayleigh fading
    build_problem       AllocationProblem of the proposed system: SNR thresholds of eq. (22) at the design target
                        g~_k = rho g_ref_k + Delta g and the broadcast ratio of every candidate broadcast level
"""
from pathlib import Path

import numpy as np

from .opt import AllocationProblem, threshold_table
from .utils import load_json

CSS = "CSS"                      # partition label of the fits of CSS (fit_params*.json)


def dbm2w(x):
    return 10.0 ** ((np.asarray(x, float) - 30.0) / 10.0)


class ProfileTable:
    """Fitted (a, b, c), g_ref, and broadcast ratio zeta per (lm, task, K, corr, delta) for one partition."""

    def __init__(self, records, partition=CSS):
        recs = [r for r in records if r.get("partition") == partition]
        assert all(r["model"] == "gompertz" for r in recs)
        self.partition = partition
        self.t = {(r["lm"], r["task"], int(r["K"]), r["corr"], round(float(r["delta"]), 3)): r for r in recs}
        self.snr_range = (min(r["snr_lo"] for r in recs), max(r["snr_hi"] for r in recs))   # measured SNR interval

    def zeta(self, lm, tasks, K, corr, deltas):
        """Broadcast ratio zeta(delta_0) per candidate broadcast level (largest over the tasks of the users)."""
        return np.array([max(float(self.t[(lm, tk, K, corr, d)]["zeta"]) for tk in set(tasks)) for d in deltas])

    def g_ref(self, lm, tasks, K, corr):
        """Reference performance g_ref of each user's task: measured after the noiseless JSCC without sharing."""
        return np.array([float(self.t[(lm, tk, K, corr, 0.0)]["noiseless"]) for tk in tasks])

    def deltas(self, lm, task, K, corr):
        return sorted(k[4] for k in self.t if k[:4] == (lm, task, K, corr))

    def params(self, lm, tasks, K, corr, deltas):
        """dict delta -> (a_k, b_k, c_k) arrays over the users (task of each user)."""
        out = {}
        for d in deltas:
            rs = [self.t[(lm, tk, K, corr, d)] for tk in tasks]
            out[d] = tuple(np.array([r[x] for r in rs]) for x in ("a", "b", "c"))
        return out

    def table(self, lm, tasks, K, corr, g_th, deltas):
        """SNR thresholds (dB) of eq. (22) of every user for every adoption ratio, (n, K)."""
        return threshold_table(self.params(lm, tasks, K, corr, deltas), g_th, deltas, self.snr_range)


class MixedProfileTable:
    """Profiles of mixed-task request groups (fit_params_mixed.json) for groups whose users perform both tasks:
    task performance functions, g_ref, and zeta calibrated on mixed calibration groups of the same composition
    (n_cls, n_ret), task, adoption ratio, K, and correlation. Single-task groups use the single-task profiles.
    Same interface as ProfileTable."""

    def __init__(self, hom_records, mixed_records, partition=CSS):
        self.hom = ProfileTable(hom_records, partition)
        self.partition = partition
        self.t = self.hom.t
        self.m = {(r["lm"], r["task"], int(r["K"]), r["corr"], int(r["n_cls"]), int(r["n_ret"]), round(float(r["delta"]), 3)): r
                  for r in mixed_records if r.get("partition") == partition}
        self.snr_range = self.hom.snr_range

    @staticmethod
    def comp(tasks):
        return sum(t == "cls" for t in tasks), sum(t == "ret" for t in tasks)

    def is_mixed(self, tasks):
        a, b = self.comp(tasks)
        return a > 0 and b > 0

    def rec(self, lm, tk, K, corr, d, tasks):
        if self.is_mixed(tasks):
            a, b = self.comp(tasks)
            return self.m[(lm, tk, K, corr, a, b, round(float(d), 3))]
        return self.hom.t[(lm, tk, K, corr, round(float(d), 3))]

    def zeta(self, lm, tasks, K, corr, deltas):
        if not self.is_mixed(tasks):
            return self.hom.zeta(lm, tasks, K, corr, deltas)
        return np.array([float(self.rec(lm, "cls", K, corr, d, tasks)["zeta"]) for d in deltas])

    def g_ref(self, lm, tasks, K, corr):
        return np.array([float(self.rec(lm, tk, K, corr, 0.0, tasks)["noiseless"]) for tk in tasks])

    def deltas(self, lm, task, K, corr):
        return self.hom.deltas(lm, task, K, corr)

    def params(self, lm, tasks, K, corr, deltas):
        out = {}
        for d in deltas:
            rs = [self.rec(lm, tk, K, corr, d, tasks) for tk in tasks]
            out[d] = tuple(np.array([r[x] for r in rs]) for x in ("a", "b", "c"))
        return out

    def table(self, lm, tasks, K, corr, g_th, deltas):
        return threshold_table(self.params(lm, tasks, K, corr, deltas), g_th, deltas, self.snr_range)


def profile_table(profiles, root):
    """Profile table of CSS from root/fit_params.json ('single') or with root/fit_params_mixed.json ('mixed')."""
    root = Path(root)
    fits = load_json(root / "fit_params.json")
    if profiles == "mixed":
        return MixedProfileTable(fits, load_json(root / "fit_params_mixed.json"))
    return ProfileTable(fits)


def user_tasks(K, retrieval_fraction):
    """Tasks of the K users: classification users first, then round(K x retrieval_fraction) retrieval users."""
    n_ret = int(round(K * retrieval_fraction))
    return ["cls"] * (K - n_ret) + ["ret"] * n_ret


def draw_gains(rng, K, s):
    """|h_k|^2 of K users uniform (in area) on the annulus [d_min, d_max]: path loss and Rayleigh fading.
    Returns the gains and the distances in km."""
    d = np.sqrt(rng.uniform(s["d_min_m"] ** 2, s["d_max_m"] ** 2, K)) / 1000.0
    pl_db = s["pathloss_db"]["a"] + s["pathloss_db"]["b"] * np.log10(d)
    return 10.0 ** (-pl_db / 10.0) * rng.exponential(1.0, K), d


def adoption_ratio_grid(ft, lm, K, corr, s):
    """Candidate adoption ratios Phi = {0, 0.1, ..., 0.8}."""
    return np.array([d for d in ft.deltas(lm, "cls", K, corr) if d <= s.get("adoption_ratio_max", 0.8) + 1e-9])


def build_problem(ft, s, L, lm, K, corr, rho, p_tot_dbm, ret_frac, gains):
    """AllocationProblem of the proposed system for the channel realizations `gains` (N, K); returns it and the tasks."""
    tasks = user_tasks(K, ret_frac)
    phis = adoption_ratio_grid(ft, lm, K, corr, s)
    g_th = rho * ft.g_ref(lm, tasks, K, corr) + s.get("fit_margin", 0.0)       # design target g~ = rho g_ref + Delta g
    pc = AllocationProblem(gains, ft.table(lm, tasks, K, corr, g_th, phis), ft.zeta(lm, tasks, K, corr, phis), phis,
                           P_tot=float(dbm2w(p_tot_dbm)), N0=float(dbm2w(s["n0_dbm_hz"])), B=s["bandwidth_hz"], L=L,
                           n_img=s["n_img"])
    return pc, tasks
