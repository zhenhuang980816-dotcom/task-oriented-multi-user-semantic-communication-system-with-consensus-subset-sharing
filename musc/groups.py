# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Calibration and held-out halves of the evaluation images, and request groups of K users (Section V-A).

Every evaluation set (ImageNet validation set, MSCOCO 5k test set) is split at random into a calibration half and a
held-out half; request groups are drawn inside one half only. Correlation levels:
    high / medium: spherical k-means of the half's CLIP embeddings (mean cluster size 20 / 200); a cluster is drawn
                   with probability proportional to its size and the K_max members uniformly inside it;
    low:           K_max distinct random images of the half.
Groups are drawn once with K_max = 8 users; the group of K users is its first K columns, so settings with different K
are nested. Mixed-task groups hold n_cls ImageNet images (classification users) and n_ret MSCOCO images (retrieval
users) drawn from one cluster of a joint k-means of both datasets (high / medium) or at random (low).
"""
import numpy as np
import torch

HALVES = ("cal", "test")                       # calibration half, held-out half
CORR_ID = {"high": 1, "medium": 2, "low": 3}
DS_ID = {"imagenet": 0, "coco": 1}


@torch.no_grad()
def kmeans_cosine(emb, n_clusters, device, iters=30, seed=0):
    """Spherical k-means on unit vectors; returns the cluster index of every item."""
    x = torch.nn.functional.normalize(torch.as_tensor(emb, device=device, dtype=torch.float32), dim=1)
    g = torch.Generator(device=device).manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g, device=device)[:n_clusters]].clone()
    for _ in range(iters):
        a = (x @ c.T).argmax(1)
        c = torch.nn.functional.normalize(torch.zeros_like(c).index_add_(0, a, x) + 1e-8, dim=1)
    return a.cpu().numpy()


def make_cluster_groups(n_groups, k_max, assign, seed):
    """Cluster chosen with probability proportional to its size, members uniform inside it."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(assign == c) for c in range(int(assign.max()) + 1)]
    members = [m for m in members if len(m) >= k_max]
    sizes = np.array([len(m) for m in members], dtype=float)
    pick = rng.choice(len(members), n_groups, p=sizes / sizes.sum())
    return np.stack([rng.choice(members[j], k_max, replace=False) for j in pick]).astype(np.int64)


def split_indices(n, seed):
    """Random half split of the image indices 0..n-1: (calibration half, held-out half), each sorted."""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def group_seed(base, dataset, half, corr):
    """Seed of the request groups of one (dataset, half, correlation level)."""
    return int(base + 1000 * (1 + HALVES.index(half)) + 10 * DS_ID[dataset] + CORR_ID[corr])


def half_groups(emb_half, idx_half, n_groups, k_max, corr, seed, dev, cluster_size):
    """Request groups made only of the images of one half; returns global image indices (n_groups, k_max).

    high / medium: spherical k-means of the half (mean cluster size cluster_size[corr]), cluster drawn with probability
    proportional to its size and members uniformly inside it; low: k_max distinct random images of the half."""
    n = len(idx_half)
    rng = np.random.default_rng(seed)
    if corr in ("high", "medium"):
        assign = kmeans_cosine(emb_half, max(2, n // cluster_size[corr]), dev, seed=seed)
        local = make_cluster_groups(n_groups, k_max, assign, seed)
    elif corr == "low":
        local = np.stack([rng.choice(n, k_max, replace=False) for _ in range(n_groups)])
    else:
        raise ValueError(corr)
    return np.asarray(idx_half)[local].astype(np.int64)


def mixed_groups(emb_a, idx_a, emb_b, idx_b, n_groups, n_a, n_b, seed, dev, cluster_size=None):
    """Mixed-task groups: n_a images of dataset A and n_b of dataset B in every group.

    cluster_size=None: random images (low correlation). Otherwise a joint spherical k-means of A and B with mean
    cluster size cluster_size; clusters with at least n_a images of A and n_b of B are eligible, a cluster is drawn with
    probability proportional to its number of B images, and the members are drawn uniformly inside it.
    Returns (groups_a (G, n_a), groups_b (G, n_b), info)."""
    rng = np.random.default_rng(seed)
    if cluster_size is None:
        ga = np.stack([rng.choice(len(idx_a), n_a, replace=False) for _ in range(n_groups)])
        gb = np.stack([rng.choice(len(idx_b), n_b, replace=False) for _ in range(n_groups)])
        return np.asarray(idx_a)[ga], np.asarray(idx_b)[gb], {"rule": "random"}
    E = np.concatenate([emb_a, emb_b]).astype(np.float32)
    src = np.r_[np.zeros(len(emb_a), int), np.ones(len(emb_b), int)]
    n_cl = max(2, len(E) // cluster_size)
    assign = kmeans_cosine(E, n_cl, dev, seed=seed)
    clusters = []
    for c in range(int(assign.max()) + 1):
        m = np.flatnonzero(assign == c)
        a, b = m[src[m] == 0], m[src[m] == 1] - len(emb_a)
        if len(a) >= n_a and len(b) >= n_b:
            clusters.append((a, b))
    w = np.array([len(b) for _, b in clusters], float)
    pick = rng.choice(len(clusters), n_groups, p=w / w.sum())
    ga = np.stack([rng.choice(clusters[j][0], n_a, replace=False) for j in pick])
    gb = np.stack([rng.choice(clusters[j][1], n_b, replace=False) for j in pick])
    n_b_cov = int(sum(len(b) for _, b in clusters))
    info = {"rule": "joint k-means", "n_clusters": int(n_cl), "eligible_clusters": len(clusters),
            "b_images_in_eligible": n_b_cov, "a_images_in_eligible": int(sum(len(a) for a, _ in clusters))}
    return np.asarray(idx_a)[ga], np.asarray(idx_b)[gb], info
