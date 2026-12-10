# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Consensus subset sharing (CSS, Section II-B), its calibration (Section III-A), and the two-phase link (Section II-C).

Symbols use the real layout (G, K, L, 2) for G request groups of K users (see channel.py). For position l:
    1) consensus test, eq. (6): user k is eligible if |s_kl - mean_l|^2 <= tau_0 p_bar, with the mean over all users
       and p_bar the mean symbol power of the group; one refinement repeats the test around the mean of the initial
       subset (the refined mean is 0 for an empty subset);
    2) broadcast set, eq. (7): positions whose consensus subset has at least two users; the broadcast symbol is the
       mean of the subset;
    3) adoption set, eq. (8): at a given broadcast level, user k adopts the broadcast positions whose consensus value
       lies within tau_k p_bar of its own symbol (tau_k <= tau_0).
The adoption ratio delta_k and the broadcast ratio zeta of eq. (9) are means over the calibration request groups.
The partition dict holds mask (G, K, L) (adopted positions), shared (G, L) (broadcast positions), and m (G, L, 2)
(broadcast symbols).
"""
import torch

from .channel import awgn


# ---------------------------------------------------------------------------------------------------------
# CSS partition, eqs. (6)-(7)
# ---------------------------------------------------------------------------------------------------------
def css_partition(S, tau):
    """Consensus subsets for the consensus tolerance tau (= tau_0) with one refinement. S: (G, K, L, 2).

    mask[g, k, l]: user k is in the consensus subset of position l (adopts it at the broadcast level of tau);
    shared[g, l]: position l is broadcast (at least two users); m[g, l]: broadcast symbol (subset mean).
    """
    pbar = S.pow(2).sum(-1).mean((1, 2))                                           # (G,)
    thr = tau * pbar[:, None, None]
    m = S.mean(1)
    mask = S.sub(m[:, None]).pow(2).sum(-1) <= thr
    cnt = mask.sum(1)
    m = (mask[..., None] * S).sum(1) / cnt.clamp_min(1)[..., None]                 # one consensus refinement
    mask = S.sub(m[:, None]).pow(2).sum(-1) <= thr
    shared = mask.sum(1) >= 2
    mask = mask & shared[:, None]
    cnt = mask.sum(1)
    m = (mask[..., None] * S).sum(1) / cnt.clamp_min(1)[..., None]
    return {"mask": mask, "shared": shared, "m": m}


def no_sharing(S):
    """Partition without a broadcast stream (broadcast level 0): every symbol is sent privately."""
    G, Kx, L = S.shape[:3]
    return {"mask": torch.zeros(G, Kx, L, dtype=torch.bool, device=S.device),
            "shared": torch.zeros(G, L, dtype=torch.bool, device=S.device), "m": S.mean(1)}


def css_stats(part):
    """Adoption ratio delta (adopted positions / L, mean over users and groups), broadcast ratio zeta (broadcast
    positions / L), and the empirical entropy (bits per position) of the per-position adoption pattern."""
    mask, shared = part["mask"], part["shared"]
    delta = mask.float().mean().item()
    zeta = shared.float().mean().item()
    K = mask.shape[1]
    code = (mask.long() * (2 ** torch.arange(K, device=mask.device))[None, :, None]).sum(1).reshape(-1)
    p = torch.bincount(code, minlength=2 ** K).float()
    p = p[p > 0] / p.sum()
    return {"delta": delta, "zeta": zeta, "pattern_bits": float(-(p * p.log2()).sum())}


# ---------------------------------------------------------------------------------------------------------
# calibration of the tolerances (Section III-A)
# ---------------------------------------------------------------------------------------------------------
def calibrate_tau(S, delta_target, iters=40):
    """Consensus tolerance tau_0 at which the mean adoption ratio of single-task groups equals delta_target
    (bisection; the adoption ratio increases with tau_0). All users adopt their consensus subsets."""
    if delta_target <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    while css_partition(S, hi)["mask"].float().mean().item() < delta_target and hi < 1e4:
        hi *= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if css_partition(S, mid)["mask"].float().mean().item() < delta_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def task_adoption_ratio(mask, users):
    """Mean adoption ratio of the user positions `users` (list of indices) over all groups."""
    return mask[:, users, :].float().mean().item()


def calibrate_tau_mixed(S, task_users, delta, iters=40):
    """Consensus tolerance tau_0 of mixed-task groups: the smaller of the task-mean fractions of eligible positions
    equals delta (every task can then reach delta with its adoption tolerance). task_users: list of user-position
    lists, one per task present in the groups."""
    if delta <= 0:
        return 0.0

    def smallest(tau):
        mask = css_partition(S, tau)["mask"]
        return min(task_adoption_ratio(mask, u) for u in task_users)

    lo, hi = 0.0, 1.0
    while smallest(hi) < delta and hi < 1e4:
        hi *= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if smallest(mid) < delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _norm_dist(S, m):
    """(G, K, L) deviation of every symbol from the broadcast symbol, normalized by the mean symbol power p_bar."""
    pbar = S.pow(2).sum(-1).mean((1, 2))[:, None, None]
    return (S - m[:, None]).pow(2).sum(-1) / pbar


def adoption_tolerance(S, part0, delta_k, iters=40):
    """Adoption tolerance tau_k of eq. (8) giving the mean adoption ratio delta_k under the broadcast stream part0
    (consensus at the broadcast level), by bisection; -1 (no adoption) for delta_k = 0."""
    if delta_k <= 0:
        return -1.0
    dist = _norm_dist(S, part0["m"])
    lo, hi = 0.0, float(dist[part0["mask"]].max()) + 1e-6
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (part0["mask"] & (dist <= mid)).float().mean().item() < delta_k:
            lo = mid
        else:
            hi = mid
    return hi


def adoption_tolerance_users(S, part0, delta_k, users, iters=40):
    """Adoption tolerance tau_k giving the mean adoption ratio delta_k over the user positions `users` (one task of
    mixed-task groups) under the broadcast stream part0."""
    if delta_k <= 0:
        return -1.0
    dist = _norm_dist(S, part0["m"])
    m0 = part0["mask"][:, users, :]
    d0 = dist[:, users, :]
    lo, hi = 0.0, float(d0[m0].max()) + 1e-6 if m0.any() else 1e-6
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (m0 & (d0 <= mid)).float().mean().item() < delta_k:
            lo = mid
        else:
            hi = mid
    return hi


def adopt(S, part0, thr):
    """Adoption sets of eq. (8) for the adoption tolerances thr (scalar for all users, or K per-user values; negative:
    no adoption). The broadcast positions and symbols of part0 are kept."""
    dist = _norm_dist(S, part0["m"])
    t = torch.as_tensor(thr, dtype=dist.dtype, device=dist.device)
    t = t.reshape(1, -1, 1) if t.dim() == 1 else t
    return {"mask": part0["mask"] & (dist <= t), "shared": part0["shared"], "m": part0["m"]}


# ---------------------------------------------------------------------------------------------------------
# two-phase link, eqs. (10)-(16)
# ---------------------------------------------------------------------------------------------------------
def two_phase_transmit(S, tau, snr_sh_db, snr_pr_db, generator=None, part=None):
    """Two-phase link; returns the combined received symbols of eq. (16), (G, K, L, 2).

    Broadcast stream: broadcast symbols scaled to unit power (one scale factor per group), received by every user with
    its own noise at the broadcast SNR; private streams: each user's non-adopted symbols scaled to unit power (one
    scale factor per user) at the private SNR. part: precomputed partition (css_partition(S, tau) if None).
    """
    G, K, L, _ = S.shape
    part = css_partition(S, tau) if part is None else part
    mask, shared, m = part["mask"], part["shared"], part["m"]
    p_bc = (m.pow(2).sum(-1) * shared).sum(1) / shared.sum(1).clamp_min(1)          # (G,)
    rx_bc = m[:, None].expand(G, K, L, 2)
    a_bc = p_bc.clamp_min(1e-12).sqrt()[:, None, None, None]
    rx_bc = a_bc * awgn(rx_bc / a_bc, snr_sh_db, generator)
    priv = ~mask
    p_pr = (S.pow(2).sum(-1) * priv).sum(2) / priv.sum(2).clamp_min(1)             # (G, K)
    a_pr = p_pr.clamp_min(1e-12).sqrt()[..., None, None]
    rx_pr = a_pr * awgn(S / a_pr, snr_pr_db, generator)
    return torch.where(mask[..., None], rx_bc, rx_pr)


# ---------------------------------------------------------------------------------------------------------
# signaling of the broadcast positions and adoption patterns (Section V-C, Table II)
# ---------------------------------------------------------------------------------------------------------
def adoption_symbols(mask, shared):
    """(G, L) signaling symbol per position: 0 = not broadcast, 1 + adoption pattern of the K users if broadcast."""
    K = mask.shape[1]
    code = (mask.long() * (2 ** torch.arange(K, device=mask.device))[None, :, None]).sum(1)
    return torch.where(shared, 1 + code, torch.zeros_like(code))


def cross_entropy_bits(train_sym, test_sym, n_sym, alpha=0.5):
    """Mean code length (bits per position) on test_sym of one static entropy code for all positions, designed on
    train_sym with add-alpha counts."""
    c = torch.bincount(train_sym.reshape(-1), minlength=n_sym).double() + alpha
    q = c / c.sum()
    return float(-q[test_sym.reshape(-1)].log2().mean())
