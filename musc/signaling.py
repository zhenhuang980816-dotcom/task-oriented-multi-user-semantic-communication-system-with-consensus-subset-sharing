# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Signaling of the broadcast positions and adoption patterns charged to the broadcast phase (Section V-C, Table II).

With the control rate R_c (bits per channel use) and the signaling code length N_c(delta_0) (bits per request group),
the broadcast term of every candidate broadcast level becomes
    zeta~(delta_0) = zeta(delta_0) + N_c(delta_0) / (R_c L)        (level 0: no broadcast stream, no signaling).
Since the cost depends only on the broadcast level, Proposition 1, the dual-price search, and the bounds (37)-(38) are
unchanged; ChargedProblem re-optimizes with the charged term.
"""
import copy

import numpy as np

from .opt import AllocationProblem, solve_private_phase


def charged_term(Z, n_c, rc, L):
    """zeta~ (M, n) = zeta + N_c / (R_c L) for the positive levels; Z, n_c: (n,) per level, rc: (M,) per realization."""
    Zt = np.asarray(Z, float)[None, :] + np.asarray(n_c, float)[None, :] / (np.asarray(rc, float)[:, None] * L)
    Zt[:, 0] = 0.0
    return Zt


class ChargedProblem(AllocationProblem):
    """AllocationProblem whose broadcast term Z2 (N, n) may differ between realizations."""

    @classmethod
    def from_problem(cls, pr, Z2):
        q = copy.copy(pr)
        q.__class__ = cls
        q.Z2 = np.asarray(Z2, float)
        return q

    def evaluate(self, inst, idx):
        inst, idx = np.asarray(inst), np.asarray(idx)
        feas = self.ok[inst[:, None], idx, np.arange(self.K)[None]].all(-1)
        lat = np.full(len(idx), np.inf)
        w = np.full(idx.shape, np.nan)
        case = np.full(len(idx), -1)
        if feas.any():
            ii, jj = inst[feas], idx[feas]
            c = self.C[ii[:, None], jj, np.arange(self.K)[None]]
            a = self.a[jj]
            wf, cf = solve_private_phase(c, a, self.P)
            lat[feas] = self.unit * (self.Z2[ii, jj.max(-1)] + (a / wf).mean(-1))
            w[feas], case[feas] = wf, cf
        return lat, w, case

    def dual_price_search(self, iters=30, lam_iters=25):
        """Algorithm 1 with the realization-dependent broadcast term in the lower bound of eq. (37)."""
        Z, self.Z = self.Z, _PairZ(self.Z2, self.N, self.n)
        try:
            return super().dual_price_search(iters, lam_iters)
        finally:
            self.Z = Z


class _PairZ:
    """Indexing helper for AllocationProblem.dual_price_search, which reads Z[j0] for the (realization, level) pairs in
    realization-major order."""

    def __init__(self, Z2, N, n):
        self.Z2, self.N, self.n = Z2, N, n

    def __getitem__(self, j0):
        j0 = np.asarray(j0)
        assert j0.shape == (self.N * self.n,), "only the pair lower bound of dual_price_search may index Z here"
        return self.Z2[np.repeat(np.arange(self.N), self.n), j0]
