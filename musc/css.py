# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Consensus subset sharing (CSS) of semantic tokens and the two-phase transmission (Sections II-B and III-C).

For the l-th token, the users whose tokens are close to the cross-user mean form the consensus subset K_l
    K_l = {k : |s_kl - m_l|^2 <= tau * P_bar},
where tau is the consensus tolerance and P_bar the average token power; the shared token is refined as the mean over
K_l and K_l is updated once with the refined value. A token is broadcast (index set I_sh) iff at least two users
adopt it, and user k adopts the broadcast tokens of the subsets it belongs to (index set S_k). The tolerance that
gives an SOR delta is found by bisection.

Personalized SORs: the broadcast tokens are formed at the broadcast level delta_0 = max_k delta_k (tolerance tau_0),
and user k adopts only the broadcast tokens within its own tolerance tau_k <= tau_0, so that every user has its own
SOR delta_k while the broadcast tokens stay unchanged.

Tokens of G groups of K users are tensors S of shape (G, K, L, 2) (see channel.py). A partition is a dict
    mask   (G, K, L) bool   user k adopts token l from the broadcast (l in S_k)
    shared (G, L)    bool   token l is broadcast (l in I_sh)
    m      (G, L, 2)        broadcast value of token l (consensus mean)
"""
import torch

from .channel import awgn, power_normalize


def consensus_subsets(S, tau):
    """CSS partition with consensus tolerance tau (one consensus refinement)."""
    pbar = S.pow(2).sum(-1).mean((1, 2))                                           # (G,) average token power
    thr = tau * pbar[:, None, None]
    m = S.mean(1)                                                                  # cross-user mean
    mask = S.sub(m[:, None]).pow(2).sum(-1) <= thr
    cnt = mask.sum(1)
    m = (mask[..., None] * S).sum(1) / cnt.clamp_min(1)[..., None]                 # refined shared token
    mask = S.sub(m[:, None]).pow(2).sum(-1) <= thr                                 # updated consensus subsets
    shared = mask.sum(1) >= 2                                                      # broadcast iff |K_l| >= 2
    mask = mask & shared[:, None]
    cnt = mask.sum(1)
    m = (mask[..., None] * S).sum(1) / cnt.clamp_min(1)[..., None]
    return {"mask": mask, "shared": shared, "m": m}


def sharing_stats(part):
    """Average SOR of the users (adopted tokens / L) and broadcast ratio zeta (broadcast tokens / L)."""
    return {"delta": part["mask"].float().mean().item(), "zeta": part["shared"].float().mean().item()}


def calibrate_tolerance(S, delta, iters=40):
    """Consensus tolerance tau whose CSS partition gives the average SOR delta (bisection; the SOR increases
    with tau)."""
    if delta <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    while consensus_subsets(S, hi)["mask"].float().mean().item() < delta and hi < 1e4:
        hi *= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if consensus_subsets(S, mid)["mask"].float().mean().item() < delta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def personalize(S, part0, delta_k, iters=40):
    """Personalized CSS: keep the broadcast tokens of part0 (broadcast level delta_0) and let the users adopt only
    the broadcast tokens within a smaller tolerance tau_k, giving the SOR delta_k <= delta_0."""
    if delta_k <= 0:
        return {"mask": torch.zeros_like(part0["mask"]), "shared": part0["shared"], "m": part0["m"]}
    pbar = S.pow(2).sum(-1).mean((1, 2))[:, None, None]
    dist = (S - part0["m"][:, None]).pow(2).sum(-1) / pbar                     # (G, K, L) normalized deviation
    lo, hi = 0.0, float(dist[part0["mask"]].max()) + 1e-6
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (part0["mask"] & (dist <= mid)).float().mean().item() < delta_k:
            lo = mid
        else:
            hi = mid
    return {"mask": part0["mask"] & (dist <= hi), "shared": part0["shared"], "m": part0["m"]}


def transmit(S, part, snr_sh_db, snr_pr_db, generator=None):
    """Two-phase link; returns the combined received tokens of every user (G, K, L, 2).

    Broadcast phase: the shared tokens (power-normalized once per group) reach user k with its own noise at the
    broadcast SNR snr_sh_db. Private phase: the tokens that user k does not adopt (power-normalized per user) at the
    private SNR snr_pr_db. SNRs are scalars or tensors broadcastable to (G, K). The receiver places the adopted
    broadcast tokens and its private tokens back to their positions (semantic combination).
    """
    G, K, L, _ = S.shape
    mask, shared, m = part["mask"], part["shared"], part["m"]
    p_bc = (m.pow(2).sum(-1) * shared).sum(1) / shared.sum(1).clamp_min(1)         # (G,)
    a_bc = p_bc.clamp_min(1e-12).sqrt()[:, None, None, None]
    rx_bc = a_bc * awgn(m[:, None].expand(G, K, L, 2) / a_bc, snr_sh_db, generator)
    priv = ~mask
    p_pr = (S.pow(2).sum(-1) * priv).sum(2) / priv.sum(2).clamp_min(1)             # (G, K)
    a_pr = p_pr.clamp_min(1e-12).sqrt()[..., None, None]
    rx_pr = a_pr * awgn(S / a_pr, snr_pr_db, generator)
    return torch.where(mask[..., None], rx_bc, rx_pr)


def unicast_transmit(S, snr_db, generator=None):
    """The SOR-0 reference without any broadcast phase: the tokens of every user, power-normalized per user, over its
    private link. The tokens are sent in the order of increasing cross-user dispersion (as the all-user partition of
    the paper sends its private tokens), so that the noise realizations equal those of the SOR-0 runs of the paper."""
    G, K, L, _ = S.shape
    disp = (S - S.mean(1, keepdim=True)).pow(2).sum(-1).mean(1)                    # (G, L)
    order = torch.argsort(disp, dim=-1, stable=True)[:, None, :, None].expand(G, K, L, 2)
    s, p = power_normalize(torch.gather(S, 2, order))
    out = torch.empty_like(S)
    out.scatter_(2, order, awgn(s, snr_db, generator) * p.sqrt())
    return out
