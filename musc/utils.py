# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Seeding, configuration loading, json io, device selection, and software versions."""
import json
import os
import platform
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


def configs():
    """(configs/default.yaml, configs/css.yaml) as dicts."""
    return load_config("default"), load_config("css")


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=False)


def write_json(obj, path):
    """json with NumPy scalars written as floats."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_info():
    """Software versions stored next to the embeddings and the JSCC checkpoint."""
    info = {"torch": str(torch.__version__), "cuda": str(torch.version.cuda)}      # plain str (checkpoint-safe)
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        import open_clip
        info["open_clip"] = open_clip.__version__
    except ImportError:
        pass
    return info


def platform_info():
    """CPU model, Python and NumPy versions, and thread settings of the running process (run-time records)."""
    cpu = None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    return {"cpu_model": cpu, "python": platform.python_version(), "numpy": np.__version__,
            "machine": platform.machine(),
            "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                           "NUMEXPR_NUM_THREADS")}}
