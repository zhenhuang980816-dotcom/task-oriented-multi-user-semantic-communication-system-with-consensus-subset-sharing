# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Joint adoption ratio and resource allocation via the dual-price search (Section IV, Algorithm 1).

Optimal bandwidth and power for given adoption ratios (Proposition 1, Section IV-A). With psi_k = 1 - delta_k and
kappa_k = gamma_th_k(delta_k) N0 B / |h_k|^2 (array names a = psi, c = kappa), problem P2 of eq. (27),
    min_w  sum_k psi_k / w_k   s.t.  sum_k w_k <= 1,  sum_k kappa_k w_k <= P_tot,  w_k > 0,
has the closed-form solution of eq. (29) in three regimes, separated by the transition powers of eq. (28):
    bandwidth-limited  P_tot >= P_bw:   w_k = sqrt(psi_k) / sum_j sqrt(psi_j)
    power-limited      P_tot <= P_pw:   w_k = P_tot sqrt(psi_k / kappa_k) / sum_j sqrt(psi_j kappa_j)
    jointly limited    otherwise:       w_k = sqrt(psi_k / (lam + mu kappa_k)), with (lam, mu) of eq. (30)
and P_k = kappa_k w_k.

Adoption ratio selection (Sections IV-B and IV-C). For every candidate broadcast level delta_0 the users select their
adoption ratios independently under the bandwidth price lam and the power price mu, eqs. (32)-(34); the
bandwidth-limited allocation of eq. (35) is kept when it meets the power budget, otherwise the power price is searched
by geometric bisection in [1e-15 mu_u, mu_u] with mu_u of eq. (39) and the bandwidth price by bisection in [0, K^2].
The recorded vectors are evaluated exactly by Proposition 1 at their actual broadcast level; the largest recorded
dual value W(delta_0) gives the lower bound T_LB of eq. (37) and the certificate eps_PD of eq. (38).
"""
import numpy as np

from .fit import snr_threshold_db

REGIMES = ("bandwidth-limited", "power-limited", "jointly limited")   # index 0, 1, 2 of the regime arrays


def solve_private_phase(c, a, P_tot, iters=60):
    """Proposition 1 for a batch of problems P2 over the leading axis: c = kappa, a = psi, both of shape (M, K).

    Returns w (M, K) and the regime index (M,): 0 bandwidth-limited, 1 power-limited, 2 jointly limited (eq. (30)
    solved by nested bisection in mu and lam).
    """
    c, a = np.asarray(c, float), np.asarray(a, float)
    sa = np.sqrt(a)
    wA = sa / sa.sum(-1, keepdims=True)
    caseA = (c * wA).sum(-1) <= P_tot                               # P_tot >= P_bw
    rac = np.sqrt(a * c).sum(-1, keepdims=True)
    wB = P_tot * np.sqrt(a / c) / rac
    caseB = ~caseA & (wB.sum(-1) <= 1.0)                            # P_tot <= P_pw
    w = np.where(caseA[:, None], wA, wB)
    case = np.where(caseA, 0, np.where(caseB, 1, 2))
    m = case == 2
    if m.any():
        cm, am = c[m], a[m]
        lam_max = np.sqrt(am).sum(-1) ** 2                          # lam at mu = 0
        mu_lo, mu_hi = np.zeros(len(cm)), np.sqrt(am / cm).sum(-1) ** 2   # lam(mu_hi) = 0

        def lam_of(mu):                                             # sum_k sqrt(a_k / (lam + mu c_k)) = 1
            lo, hi = np.zeros_like(mu), lam_max.copy()
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                big = np.sqrt(am / (mid[:, None] + mu[:, None] * cm)).sum(-1) > 1.0
                lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
            return hi

        for _ in range(iters):
            mu = 0.5 * (mu_lo + mu_hi)
            wm = np.sqrt(am / (lam_of(mu)[:, None] + mu[:, None] * cm))
            over = (cm * wm).sum(-1) > P_tot                          # power exceeded -> raise the price
            mu_lo, mu_hi = np.where(over, mu, mu_lo), np.where(over, mu_hi, mu)
        wm = np.sqrt(am / (lam_of(mu_hi)[:, None] + mu_hi[:, None] * cm))
        wm = wm / np.maximum(1.0, wm.sum(-1, keepdims=True))
        wm = wm / np.maximum(1.0, (cm * wm).sum(-1, keepdims=True) / P_tot)
        w[m] = wm
    return w, case


def threshold_table(params, g_th, deltas, snr_range=None):
    """SNR thresholds (dB) of eq. (22) of every user for every adoption ratio: (n_delta, K). +inf where the design
    target is unattainable or the threshold lies outside the measured SNR interval (set Phi_k^cal of Section III-A)."""
    TH = np.stack([snr_threshold_db(*(np.asarray(x, float) for x in params[d]), g_th) for d in deltas])
    if snr_range is not None:
        TH = np.where((TH < snr_range[0]) | (TH > snr_range[1]), np.inf, TH)
    return TH


class AllocationProblem:
    """Problem P1 of eq. (26) for a batch of channel realizations with common tasks (thresholds) and broadcast ratios.

    gain: (N, K) channel gains |h_k|^2; TH: (n, K) SNR thresholds in dB for the adoption ratios phis (n,), phis[0] = 0
    (the grid Phi); Z: (n,) broadcast ratio zeta(delta_0) of each candidate broadcast level. Latencies are payload
    latencies of eq. (18) in seconds for n_img images per user, averaged over the users.
    """

    def __init__(self, gain, TH, Z, phis, P_tot, N0, B, L, n_img=1):
        self.gain = np.atleast_2d(np.asarray(gain, float))                    # (N, K)
        self.TH, self.Z, self.phis = np.asarray(TH, float), np.asarray(Z, float), np.asarray(phis, float)
        self.P, self.N0, self.B, self.L, self.n_img = P_tot, N0, B, L, n_img
        self.N, self.K = self.gain.shape
        self.n = len(self.phis)
        self.a = 1.0 - self.phis                                               # psi = 1 - delta
        th = 10.0 ** (self.TH / 10.0)
        self.C = th[None] * N0 * B / self.gain[:, None, :]                     # (N, n, K) kappa_k(delta)
        snr = P_tot * self.gain / (N0 * B)                                     # broadcast SNR of eq. (11), (N, K)
        # adoption ratio delta of user k is admissible if delta = 0 or the broadcast constraint (24) holds
        self.ok = np.isfinite(self.TH)[None] & ((self.phis[None, :, None] == 0) | (snr[:, None, :] >= th[None]))
        self.unit = n_img * L / B

    # ---------- exact evaluation of adoption ratio vectors (Proposition 1) ----------
    def evaluate(self, inst, idx):
        """inst: (M,) realization indices; idx: (M, K) indices into phis. Returns the average payload latency (M,)
        (inf if infeasible), the bandwidth ratios w (M, K), and the regime index (M,)."""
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
            lat[feas] = self.unit * (self.Z[jj.max(-1)] + (a / wf).mean(-1))
            w[feas], case[feas] = wf, cf
        return lat, w, case

    def result(self, i, idx):
        """Allocation of realization i for the adoption ratio indices idx (K,)."""
        lat, w, case = self.evaluate([i], np.asarray(idx)[None])
        jj = np.asarray(idx)
        c = self.C[i, jj, np.arange(self.K)]
        return {"idx": jj.copy(), "deltas": self.phis[jj], "delta0": float(self.phis[jj.max()]),
                "w": w[0], "p": c * w[0], "regime": REGIMES[case[0]] if case[0] >= 0 else None,
                "latency": self.unit * (self.Z[jj.max()] + self.a[jj] / w[0]), "avg_latency": float(lat[0]),
                "gamma_th_db": self.TH[jj, np.arange(self.K)]}

    # ---------- Algorithm 1 ----------
    def dual_price_search(self, iters=30, lam_iters=25):
        """Algorithm 1 for all realizations at once.

        For every pair (realization, candidate broadcast level j0) the admissible sets Phi_k(delta_0) are the adoption
        ratios up to phis[j0] that are admissible; at prices (lam, mu) every user picks its response of eq. (34) (ties:
        smaller adoption ratio) with bandwidth of eq. (32), and the dual value is eq. (33). The pair (lam_bar, 0) of
        eq. (35) is recorded first; if its allocation violates the power budget, mu is searched by geometric bisection
        (iters steps) and, for every mu, lam by bisection in [0, K^2] (lam_iters steps), recording the responses after
        every inner search and at both final outer ends. The recorded vectors are evaluated exactly (Proposition 1) at
        their actual broadcast level (T_UB = best), and T_LB of eq. (37) uses the largest recorded dual value W(delta_0).
        Returns (idx (N, K), average payload latency T_UB (N,), lower bound T_LB (N,)); eps_PD = T_UB / T_LB - 1.
        """
        N, K, n = self.N, self.K, self.n
        lev = np.arange(n)
        # pairs (realization, broadcast level): admissible sets Phi_k(delta_0)
        allowed = self.ok[:, None] & (lev[None, None, :, None] <= lev[None, :, None, None])     # (N, n0, n, K)
        allowed = allowed.reshape(N * n, n, K)
        inst = np.repeat(np.arange(N), n)
        j0 = np.tile(lev, N)
        Cf = np.where(np.isfinite(self.C), self.C, 0.0)[inst]                                     # (M, n, K)
        valid = allowed.any(1).all(-1)                                                          # level in F
        A = self.a[None, :, None]

        def pick(lam, mu, sel):
            """Responses of eq. (34), bandwidths of eq. (32), and the dual value of eq. (33)."""
            v = np.where(allowed[sel], A * (lam[:, None, None] + mu[:, None, None] * Cf[sel]), np.inf)
            idx = v.argmin(1)                                                                   # (m, K)
            ak, ck = self.a[idx], np.take_along_axis(Cf[sel], idx[:, None, :], 1)[:, 0]
            w = np.sqrt(ak / np.maximum(lam[:, None] + mu[:, None] * ck, 1e-300))
            dual = 2.0 * np.sqrt(ak * (lam[:, None] + mu[:, None] * ck)).sum(-1) - lam - mu * self.P
            return idx, w, ck, dual

        def lam_of(mu, sel):
            """Bandwidth price by bisection in [0, K^2] (sign of the bandwidth residual)."""
            lo, hi = np.zeros(len(mu)), np.full(len(mu), float(K * K))
            for _ in range(lam_iters):
                mid = 0.5 * (lo + hi)
                big = pick(mid, mu, sel)[1].sum(-1) > 1.0
                lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
            return hi

        M = len(inst)
        sel_all = np.flatnonzero(valid)
        cand, lb = [], np.full(M, -np.inf)                                # recorded vectors, W(delta_0)
        # bandwidth-limited allocation (35) at the largest admissible adoption ratios: lam_bar = (sum_k sqrt(psi_k))^2,
        # optimal for P3(delta_0) if the power budget holds
        idx0 = np.where(allowed[sel_all], np.arange(n)[None, :, None], -1).max(1)                   # (m, K)
        ak0 = self.a[idx0]
        c0 = np.take_along_axis(Cf[sel_all], idx0[:, None, :], 1)[:, 0]
        lam0 = np.sqrt(ak0).sum(-1) ** 2
        w0 = np.sqrt(ak0 / lam0[:, None])
        d0 = lam0                                                     # V(lam_bar, 0) = lam_bar
        cand.append((sel_all, idx0))
        lb[sel_all] = d0
        tight = sel_all[(c0 * w0).sum(-1) > self.P]
        if len(tight):
            ch = Cf[tight] * allowed[tight]
            # upper end mu_u of eq. (39): every response meets the power budget
            mu_hi = (np.sqrt(self.a[None, :, None] * ch).max(1).sum(-1) / self.P) ** 2 * (1 + 1e-9)
            mu_lo = mu_hi * 1e-15
            for _ in range(iters):
                mu = np.sqrt(mu_lo * mu_hi)
                lam = lam_of(mu, tight)
                idx, w, ck, d = pick(lam, mu, tight)
                lb[tight] = np.maximum(lb[tight], d)
                cand.append((tight, idx))                            # vectors recorded along the price search
                over = (ck * w).sum(-1) > self.P
                mu_lo, mu_hi = np.where(over, mu, mu_lo), np.where(over, mu_hi, mu)
            for mu in (mu_lo, mu_hi):
                lam = lam_of(mu, tight)
                idx, w, ck, d = pick(lam, mu, tight)
                lb[tight] = np.maximum(lb[tight], d)
                cand.append((tight, idx))
        # resource recovery: exact evaluation of the (distinct) recorded vectors, best per realization (T_UB)
        ci = np.concatenate([inst[sel] for sel, _ in cand])
        cx = np.concatenate([idx for _, idx in cand])
        key = np.unique(np.concatenate([ci[:, None], cx], 1), axis=0)
        ci, cx = key[:, 0], key[:, 1:]
        lat, _, _ = self.evaluate(ci, cx)
        order = np.lexsort((lat, ci))                                # per realization, smallest latency first
        first = order[np.r_[True, ci[order][1:] != ci[order][:-1]]]
        best_lat, best_idx = np.full(N, np.inf), np.zeros((N, K), int)
        best_lat[ci[first]], best_idx[ci[first]] = lat[first], cx[first]
        pair_lb = self.unit * (self.Z[j0] + lb / K)                  # eq. (37) for every level
        pair_lb[~valid] = np.inf
        lower = pair_lb.reshape(N, n).min(-1)
        return best_idx, best_lat, lower
