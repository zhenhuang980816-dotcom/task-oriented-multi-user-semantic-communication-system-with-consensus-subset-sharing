# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Seeding, configuration loading, json io, and device selection."""
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from .paths import CONFIG_ROOT


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(name="default"):
    """A configuration name in configs/ (e.g. 'default') or the path of a yaml file."""
    path = Path(name)
    if not path.suffix:
        path = CONFIG_ROOT / f"{name}.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_info():
    """Software versions stored next to the embeddings and checkpoints."""
    info = {"torch": str(torch.__version__), "cuda": str(torch.version.cuda)}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        import open_clip
        info["open_clip"] = open_clip.__version__
    except ImportError:
        pass
    return info
