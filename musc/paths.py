# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Default locations of the datasets, caches, and results; each can be overridden by an environment variable.

    MUSC_DATA_ROOT     datasets                                                (default: <repo>/data)
    MUSC_CACHE_ROOT    embeddings, JSCC checkpoints, user groups               (default: <repo>/cache)
    MUSC_RESULTS_ROOT  sweeps, fitted parameters, allocation and verification  (default: <repo>/results)
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"


def _env_path(name, default):
    return Path(os.environ.get(name, default)).expanduser()


DATA_ROOT = _env_path("MUSC_DATA_ROOT", REPO_ROOT / "data")
CACHE_ROOT = _env_path("MUSC_CACHE_ROOT", REPO_ROOT / "cache")
RESULTS_ROOT = _env_path("MUSC_RESULTS_ROOT", REPO_ROOT / "results")


def emb_dir(model):
    """Cached image and text embeddings of one CLIP model."""
    return CACHE_ROOT / "emb" / model


def jscc_path(model, L):
    """Checkpoint of the JSCC trained on the embeddings of `model` with L tokens per image."""
    return CACHE_ROOT / "jscc" / model / f"L{L}.pt"


def groups_dir():
    return CACHE_ROOT / "groups"


def results_dir():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    return RESULTS_ROOT
