# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Mixed-task request groups: classification and retrieval users that share one broadcast stream (Section III-A).

A group of composition (n_cls, n_ret) holds n_cls ImageNet images (classification users, first) and n_ret MSCOCO images
(retrieval users). Calibration at a broadcast level delta_0 (calibration half): the consensus tolerance tau_0 at which
the smaller of the task-mean fractions of eligible positions equals delta_0, then one adoption tolerance tau_k per task
so that the users of each task adopt the mean adoption ratio delta_k.
"""
import numpy as np
import pandas as pd
import torch

from .css import adopt, adoption_tolerance_users, calibrate_tau_mixed, css_partition, no_sharing
from .paths import load_mixed


class MixedGroup:
    """Mixed-task request groups of one half, correlation level, and composition, with their symbols and evaluators.

    enc = (classification evaluator, retrieval evaluator, symbols of all ImageNet images, symbols of all MSCOCO images).
    """

    def __init__(self, half, corr, comp, enc, dev):
        ev_cls, ev_ret, S_cls, S_ret = enc
        gi, gc = load_mixed(half, corr, comp)
        self.gi, self.gc = torch.as_tensor(gi, device=dev), torch.as_tensor(gc, device=dev)
        self.S = torch.cat([S_cls[self.gi], S_ret[self.gc]], 1)
        self.nc, self.nr = comp
        self.K = self.nc + self.nr
        self.tasks = ["cls"] * self.nc + ["ret"] * self.nr
        self.users = {"cls": list(range(self.nc)), "ret": list(range(self.nc, self.K))}
        self.ev_cls, self.ev_ret = ev_cls, ev_ret

    def score_tasks(self, f_hat):
        """Mean metric of every task over its user positions and all groups."""
        D = f_hat.shape[-1]
        a = self.ev_cls.score(f_hat[:, :self.nc].reshape(-1, D), self.gi.reshape(-1))[1].float().mean().item()
        b = self.ev_ret.score(f_hat[:, self.nc:].reshape(-1, D), self.gc.reshape(-1))[1].float().mean().item()
        return {"cls": a, "ret": b}

    def score_users(self, f_hat):
        """Mean metric of every user position over all groups, (K,)."""
        out = []
        for k in range(self.K):
            if k < self.nc:
                out.append(self.ev_cls.score(f_hat[:, k], self.gi[:, k])[1].float().mean().item())
            else:
                out.append(self.ev_ret.score(f_hat[:, k], self.gc[:, k - self.nc])[1].float().mean().item())
        return np.array(out)

    def css(self, delta):
        """CSS with every user at adoption ratio delta: consensus at the mixed calibration tolerance and the adoption
        tolerance of each task reaching delta (calibration). Returns (partition, tau_0, {task: tau_k})."""
        if delta <= 0:
            part = css_partition(self.S, 0.0)
            return part, 0.0, {t: -1.0 for t in self.users}
        tau = calibrate_tau_mixed(self.S, list(self.users.values()), delta)
        part0 = css_partition(self.S, tau)
        thr = {t: adoption_tolerance_users(self.S, part0, delta, u) for t, u in self.users.items()}
        part = adopt(self.S, part0, [thr[t] for t in self.tasks])
        return part, tau, thr


class MixedTolerances:
    """Calibrated tolerances of the mixed-task groups with two classification and two retrieval users: tau_0(delta_0)
    and the adoption tolerance tau_k(delta_0, delta_k) of each task (calib/adoption_tolerance_mixed_<corr>_c2r2.csv)."""

    def __init__(self, path):
        t = pd.read_csv(path)
        self.tau0 = {round(r.delta0, 3): float(r.tau0) for _, r in t.iterrows()}
        self.thr = {(r.task, round(r.delta0, 3), round(r.delta, 3)): float(r.tau_k) for _, r in t.iterrows()}

    def partition(self, grp, d0, dks, cache=None):
        """Partition of the groups grp for the broadcast level d0 and the adoption ratios dks of the K users."""
        key = (round(d0, 3), tuple(round(x, 3) for x in dks))
        if cache is not None and key in cache:
            return cache[key]
        if d0 <= 0:
            out = no_sharing(grp.S)
        else:
            c = ("c", round(d0, 3))
            if cache is None or c not in cache:
                s0 = css_partition(grp.S, self.tau0[round(d0, 3)])
                if cache is not None:
                    cache[c] = s0
            else:
                s0 = cache[c]
            thr = [self.thr[(t, round(d0, 3), round(dk, 3))] if dk > 0 else -1.0 for t, dk in zip(grp.tasks, dks)]
            out = adopt(grp.S, s0, thr)
        if cache is not None:
            cache[key] = out
        return out
