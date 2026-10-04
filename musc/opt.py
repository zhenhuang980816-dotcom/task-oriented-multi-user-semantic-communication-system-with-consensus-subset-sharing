# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Joint SOR, bandwidth, and power allocation (problem P1, Section IV).

User k adopts the SOR delta_k in Phi (0: no sharing); the broadcast level is delta_0 = max_k delta_k with the
broadcast ratio zeta(delta_0), and the latency of user k is
    t_k = N_img [zeta(delta_0) L / B + (1 - delta_k) L / (w_k B)].
The task-performance constraints become SNR constraints: the broadcast SNR must reach the threshold of delta_k
(C_sh, only if delta_k > 0), and P_k = c_k w_k with c_k = gamma_th_k(delta_k) N0 B / |h_k|^2 in the private phase.

Proposition 1 (given SORs, psi_k = 1 - delta_k): min sum_k psi_k / w_k s.t. sum_k w_k <= 1, sum_k c_k w_k <= P_tot
has the solution w_k = sqrt(psi_k / (lam + mu c_k)):
    (A) mu = 0 (power slack):       w_k = sqrt(psi_k) / sum_j sqrt(psi_j)
    (B) lam = 0 (bandwidth slack):  w_k = P_tot sqrt(psi_k / c_k) / sum_j sqrt(psi_j c_j)
    (C) otherwise both constraints are tight (nested bisection on lam and mu).
Algorithm 1 (Lagrangian dual decomposition): for every broadcast level, the bandwidth and power constraints are
dualized with prices (lam, mu); each user independently selects its SOR, and the concave dual function is maximized
by nested bisection on its supergradients. The SOR vectors met during the search are evaluated exactly by
Proposition 1 (primal recovery), and the dual function gives a lower bound that certifies the optimality.
"""
import numpy as np

from .fit import snr_threshold_db


def optimal_bandwidth(c, a, P_tot, iters=60):
    """Proposition 1 for a batch of problems: c, a of shape (M, K) (a = 1 - delta). Returns the bandwidth ratios
    w (M, K) and the case index (M,) with 0 = (A), 1 = (B), 2 = (C)."""
    c, a = np.asarray(c, float), np.asarray(a, float)
    sa = np.sqrt(a)
    wA = sa / sa.sum(-1, keepdims=True)
    caseA = (c * wA).sum(-1) <= P_tot
    wB = P_tot * np.sqrt(a / c) / np.sqrt(a * c).sum(-1, keepdims=True)
    caseB = ~caseA & (wB.sum(-1) <= 1.0)
    w = np.where(caseA[:, None], wA, wB)
    case = np.where(caseA, 0, np.where(caseB, 1, 2))
    m = case == 2
    if m.any():
        cm, am = c[m], a[m]
        lam_max = np.sqrt(am).sum(-1) ** 2                                # lam at mu = 0
        mu_lo, mu_hi = np.zeros(len(cm)), np.sqrt(am / cm).sum(-1) ** 2   # lam(mu_hi) = 0

        def lam_of(mu):                                                   # sum_k sqrt(a_k / (lam + mu c_k)) = 1
            lo, hi = np.zeros_like(mu), lam_max.copy()
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                big = np.sqrt(am / (mid[:, None] + mu[:, None] * cm)).sum(-1) > 1.0
                lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
            return hi

        for _ in range(iters):
            mu = 0.5 * (mu_lo + mu_hi)
            wm = np.sqrt(am / (lam_of(mu)[:, None] + mu[:, None] * cm))
            over = (cm * wm).sum(-1) > P_tot                              # power exceeded -> raise the price
            mu_lo, mu_hi = np.where(over, mu, mu_lo), np.where(over, mu_hi, mu)
        wm = np.sqrt(am / (lam_of(mu_hi)[:, None] + mu_hi[:, None] * cm))
        wm = wm / np.maximum(1.0, wm.sum(-1, keepdims=True))
        wm = wm / np.maximum(1.0, (cm * wm).sum(-1, keepdims=True) / P_tot)
        w[m] = wm
    return w, case


def snr_thresholds(params, g_th, deltas, snr_range=None):
    """SNR thresholds (dB) of every user for every SOR, shape (n_delta, K); +inf where the requirement is unattainable
    or the threshold lies outside the SNR range of the fit (no extrapolation).

    params: dict delta -> (a_k, b_k, c_k) arrays over the users; g_th: (K,) requirements.
    """
    TH = np.stack([snr_threshold_db(*(np.asarray(x, float) for x in params[d]), g_th) for d in deltas])
    if snr_range is not None:
        TH = np.where((TH < snr_range[0]) | (TH > snr_range[1]), np.inf, TH)
    return TH


class AllocationProblem:
    """P1 for a batch of N channel realizations of K users with common tasks.

    gain: (N, K) channel gains |h_k|^2; TH: (n, K) SNR thresholds in dB for the SORs phis (n,), phis[0] = 0;
    Z: (n,) broadcast ratio zeta(phi); P_tot [W], N0 [W/Hz], B [Hz], L tokens per image, n_img images per frame.
    Latencies are in seconds and averaged over the users.
    """

    def __init__(self, gain, TH, Z, phis, P_tot, N0, B, L, n_img=1):
        self.gain = np.atleast_2d(np.asarray(gain, float))
        self.TH, self.Z, self.phis = np.asarray(TH, float), np.asarray(Z, float), np.asarray(phis, float)
        self.P, self.N0, self.B, self.L, self.n_img = P_tot, N0, B, L, n_img
        self.N, self.K = self.gain.shape
        self.n = len(self.phis)
        self.a = 1.0 - self.phis
        th = 10.0 ** (self.TH / 10.0)
        self.C = th[None] * N0 * B / self.gain[:, None, :]                    # (N, n, K) power per unit bandwidth
        snr = P_tot * self.gain / (N0 * B)                                    # broadcast SNR (N, K)
        self.ok = np.isfinite(self.TH)[None] & ((self.phis[None, :, None] == 0) | (snr[:, None, :] >= th[None]))
        self.unit = n_img * L / B

    def evaluate(self, inst, idx):
        """Exact average latency of SOR index vectors. inst: (M,) realization indices; idx: (M, K) SOR indices.
        Returns latency (M,) (inf if infeasible), bandwidth ratios (M, K), and case index (M,)."""
        inst, idx = np.asarray(inst), np.asarray(idx)
        feas = self.ok[inst[:, None], idx, np.arange(self.K)[None]].all(-1)
        lat = np.full(len(idx), np.inf)
        w = np.full(idx.shape, np.nan)
        case = np.full(len(idx), -1)
        if feas.any():
            ii, jj = inst[feas], idx[feas]
            c = self.C[ii[:, None], jj, np.arange(self.K)[None]]
            a = self.a[jj]
            wf, cf = optimal_bandwidth(c, a, self.P)
            lat[feas] = self.unit * (self.Z[jj.max(-1)] + (a / wf).mean(-1))
            w[feas], case[feas] = wf, cf
        return lat, w, case

    def result(self, i, idx):
        """SORs, bandwidth, power, and per-user latency of realization i under the SOR index vector idx."""
        lat, w, case = self.evaluate([i], np.asarray(idx)[None])
        jj = np.asarray(idx)
        c = self.C[i, jj, np.arange(self.K)]
        return {"idx": jj.copy(), "deltas": self.phis[jj], "delta0": float(self.phis[jj.max()]),
                "w": w[0], "p": c * w[0], "case": "ABC"[case[0]] if case[0] >= 0 else None,
                "latency": self.unit * (self.Z[jj.max()] + self.a[jj] / w[0]), "avg_latency": float(lat[0]),
                "gamma_th_db": self.TH[jj, np.arange(self.K)]}

    def solve(self, iters=30, lam_iters=25):
        """Algorithm 1 for all realizations. Returns the SOR indices (N, K), the average latency (N,), and the lower
        bound given by the dual function (N,)."""
        N, K, n = self.N, self.K, self.n
        lev = np.arange(n)
        # one subproblem per (realization, broadcast level j0): user k may take the feasible SORs j <= j0
        allowed = self.ok[:, None] & (lev[None, None, :, None] <= lev[None, :, None, None])     # (N, n0, n, K)
        allowed = allowed.reshape(N * n, n, K)
        inst = np.repeat(np.arange(N), n)
        j0 = np.tile(lev, N)
        Cf = np.where(np.isfinite(self.C), self.C, 0.0)[inst]                                     # (M, n, K)
        valid = allowed.any(1).all(-1)
        A = self.a[None, :, None]

        def pick(lam, mu, sel):
            """Each user's SOR minimizing a_j (lam + mu c_kj), its bandwidth, and the dual function value."""
            v = np.where(allowed[sel], A * (lam[:, None, None] + mu[:, None, None] * Cf[sel]), np.inf)
            idx = v.argmin(1)                                                                   # (m, K)
            ak, ck = self.a[idx], np.take_along_axis(Cf[sel], idx[:, None, :], 1)[:, 0]
            w = np.sqrt(ak / np.maximum(lam[:, None] + mu[:, None] * ck, 1e-300))
            dual = 2.0 * np.sqrt(ak * (lam[:, None] + mu[:, None] * ck)).sum(-1) - lam - mu * self.P
            return idx, w, ck, dual

        def lam_of(mu, sel):
            """Bandwidth price at which the bandwidth constraint holds with equality (bisection)."""
            lo, hi = np.zeros(len(mu)), np.full(len(mu), float(K * K))
            for _ in range(lam_iters):
                mid = 0.5 * (lo + hi)
                big = pick(mid, mu, sel)[1].sum(-1) > 1.0
                lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
            return hi

        M = len(inst)
        sel_all = np.flatnonzero(valid)
        cand, lb = [], np.full(M, -np.inf)
        # mu = 0 (Corollary 1): every user takes its largest feasible SOR <= j0, and the bandwidth constraint gives
        # lam = (sum_k sqrt(a_k))^2 in closed form; this solution is optimal if the power constraint is then slack
        idx0 = np.where(allowed[sel_all], np.arange(n)[None, :, None], -1).max(1)                   # (m, K)
        ak0 = self.a[idx0]
        c0 = np.take_along_axis(Cf[sel_all], idx0[:, None, :], 1)[:, 0]
        lam0 = np.sqrt(ak0).sum(-1) ** 2
        w0 = np.sqrt(ak0 / lam0[:, None])
        cand.append((sel_all, idx0))
        lb[sel_all] = lam0                                                     # V(lam0, 0) = (sum_k sqrt(a_k))^2
        tight = sel_all[(c0 * w0).sum(-1) > self.P]
        if len(tight):
            ch = Cf[tight] * allowed[tight]
            # sum_k c_k w_k <= sum_k max_j sqrt(a_j c_kj / mu) <= P once mu >= (sum_k max_j sqrt(a_j c_kj) / P)^2
            mu_hi = (np.sqrt(self.a[None, :, None] * ch).max(1).sum(-1) / self.P) ** 2 * (1 + 1e-9)
            mu_lo = mu_hi * 1e-15
            for _ in range(iters):
                mu = np.sqrt(mu_lo * mu_hi)
                lam = lam_of(mu, tight)
                idx, w, ck, d = pick(lam, mu, tight)
                lb[tight] = np.maximum(lb[tight], d)
                cand.append((tight, idx))                                      # SOR vectors met during the search
                over = (ck * w).sum(-1) > self.P
                mu_lo, mu_hi = np.where(over, mu, mu_lo), np.where(over, mu_hi, mu)
            for mu in (mu_lo, mu_hi):
                lam = lam_of(mu, tight)
                idx, w, ck, d = pick(lam, mu, tight)
                lb[tight] = np.maximum(lb[tight], d)
                cand.append((tight, idx))
        # primal recovery: exact evaluation of the distinct candidates, best one per realization
        ci = np.concatenate([inst[sel] for sel, _ in cand])
        cx = np.concatenate([idx for _, idx in cand])
        key = np.unique(np.concatenate([ci[:, None], cx], 1), axis=0)
        ci, cx = key[:, 0], key[:, 1:]
        lat, _, _ = self.evaluate(ci, cx)
        order = np.lexsort((lat, ci))
        first = order[np.r_[True, ci[order][1:] != ci[order][:-1]]]
        best_lat, best_idx = np.full(N, np.inf), np.zeros((N, K), int)
        best_lat[ci[first]], best_idx[ci[first]] = lat[first], cx[first]
        pair_lb = self.unit * (self.Z[j0] + lb / K)
        pair_lb[~valid] = np.inf
        lower = pair_lb.reshape(N, n).min(-1)
        return best_idx, best_lat, lower
