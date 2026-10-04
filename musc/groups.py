# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Groups of users that request semantically related images (content correlation).

Each group lists the images requested by K_max users; the group of K users is its first K columns, so that the
settings with different K are nested. Groups are formed in the clean CLIP embedding space of one model
(`sweep.grouping_model`) and reused by every model, SOR, and SNR (paired comparison):
    high / medium : spherical k-means with clusters of about `cluster_size[corr]` images (20 and 200); a cluster is
                    picked with probability proportional to its size and the K_max images are drawn uniformly in it
    low           : K_max images drawn at random from the whole evaluation set
    class         : the images of a group belong to the same ImageNet class
No image appears twice in a group; groups may overlap.
"""
import os

import numpy as np
import torch

from .paths import groups_dir
from .store import EVAL_SETS, load_emb

CORR_SEED = {"high": 1, "medium": 2, "low": 3, "class": 4}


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
    """Cluster chosen with probability proportional to its size, members drawn uniformly inside it."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(assign == c) for c in range(int(assign.max()) + 1)]
    members = [m for m in members if len(m) >= k_max]
    sizes = np.array([len(m) for m in members], dtype=float)
    pick = rng.choice(len(members), n_groups, p=sizes / sizes.sum())
    return np.stack([rng.choice(members[j], k_max, replace=False) for j in pick]).astype(np.int64)


def make_groups(n_groups, k_max, corr, n_items, seed, labels=None):
    """Random groups ('low') or groups of one class ('class'): an anchor image plus k_max - 1 other images."""
    rng = np.random.default_rng(seed)
    anchors = rng.integers(0, n_items, n_groups)
    groups = np.empty((n_groups, k_max), dtype=np.int64)
    groups[:, 0] = anchors
    for g, a in enumerate(anchors):
        if corr == "low":
            m = rng.choice(n_items - 1, k_max - 1, replace=False)
            groups[g, 1:] = m + (m >= a)
        elif corr == "class":
            pool = np.flatnonzero(labels == labels[a])
            pool = pool[pool != a]
            groups[g, 1:] = rng.choice(pool, k_max - 1, replace=False)
        else:
            raise ValueError(corr)
    return groups


def load_groups(dataset, corr, cfg, device):
    """(n_groups, K_max) image indices of the evaluation set of `dataset`; built once and cached."""
    sw = cfg["sweep"]
    path = groups_dir() / f"{dataset}_{corr}_K{sw['K_max']}.npy"
    if path.exists():
        return np.load(path)
    split = EVAL_SETS[dataset]["split"]
    seed = cfg["seed"] + CORR_SEED[corr] + 10 * list(EVAL_SETS).index(dataset)
    if corr in ("high", "medium"):
        emb = load_emb(sw["grouping_model"], split)
        assign = kmeans_cosine(emb, max(2, len(emb) // sw["cluster_size"][corr]), device, seed=seed)
        groups = make_cluster_groups(sw["n_groups"][dataset], sw["K_max"], assign, seed)
    else:
        labels = load_emb(sw["grouping_model"], f"{split}_labels") if corr == "class" else None
        n_items = len(load_emb(sw["grouping_model"], split, mmap=True))
        groups = make_groups(sw["n_groups"][dataset], sw["K_max"], corr, n_items, seed, labels=labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.npy")       # parallel runs may build the same file
    np.save(tmp, groups)
    os.replace(tmp, path)
    return groups
