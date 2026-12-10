# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Default locations of the datasets, caches, and results. Each root can be overridden by an environment variable.

    MUSC_DATA_ROOT     datasets                                                   (default: <repo>/data)
    MUSC_CACHE_ROOT    CLIP embeddings and the JSCC checkpoint                    (default: <repo>/cache)
    MUSC_RESULTS_ROOT  request groups, sweeps, fits, allocations, closed loop     (default: <repo>/results)

The results of the paper are shipped in <repo>/paper_results (see paper_results/README.md).
"""
import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"
PAPER_RESULTS = REPO_ROOT / "paper_results"


def _env_path(name, default):
    return Path(os.environ.get(name, default)).expanduser()


DATA_ROOT = _env_path("MUSC_DATA_ROOT", REPO_ROOT / "data")
CACHE_ROOT = _env_path("MUSC_CACHE_ROOT", REPO_ROOT / "cache")
RESULTS_ROOT = _env_path("MUSC_RESULTS_ROOT", REPO_ROOT / "results")

LM = "ViT-L-14"                                   # CLIP image encoder of the paper (D = 768)
TASK_OF = {"imagenet": "cls", "coco": "ret"}      # ImageNet: zero-shot classification, MSCOCO: image-to-text retrieval
DATASET_OF = {"cls": "imagenet", "ret": "coco"}


def emb_dir(model):
    """Cached image and text embeddings of one CLIP model."""
    return CACHE_ROOT / "emb" / model


def jscc_path(model=LM, L=80):
    """Checkpoint of the JSCC trained on the embeddings of `model` with L symbols per image."""
    return CACHE_ROOT / "jscc" / model / f"L{L}.pt"


def out_dir(*parts):
    """Directory under the results root (created if missing)."""
    d = RESULTS_ROOT.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


# calibration / held-out halves and request groups (scripts/03_make_request_groups.py)
def split_file(dataset):
    return RESULTS_ROOT / "split" / f"split_{dataset}.npz"


def load_split(dataset):
    z = np.load(split_file(dataset))
    return {"cal": z["cal"], "test": z["test"]}


def groups_file(dataset, half, corr):
    return RESULTS_ROOT / "split" / f"groups_{dataset}_{half}_{corr}.npy"


def load_groups(dataset, half, corr):
    return np.load(groups_file(dataset, half, corr))


def mixed_file(half, corr, comp=(2, 2)):
    """Mixed-task request groups of composition comp = (n_cls, n_ret)."""
    if tuple(comp) == (2, 2) and corr in ("medium", "low"):
        return RESULTS_ROOT / "split" / f"mixed_{half}_{corr}.npz"
    return RESULTS_ROOT / "split" / f"mixed_{half}_{corr}_c{comp[0]}r{comp[1]}.npz"


def load_mixed(half, corr, comp=(2, 2)):
    """(ImageNet image indices (G, n_cls), MSCOCO image indices (G, n_ret)) of the mixed-task request groups."""
    z = np.load(mixed_file(half, corr, comp))
    return z["imagenet"], z["coco"]
