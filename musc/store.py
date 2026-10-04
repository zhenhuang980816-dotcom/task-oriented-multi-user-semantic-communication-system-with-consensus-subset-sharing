# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Cached embeddings (CACHE_ROOT/emb/<model>/<name>.npy) and the task evaluator of each dataset."""
import json

import numpy as np

from .paths import emb_dir
from .tasks import TaskEvaluator

# evaluation set, task, and metric of each dataset
EVAL_SETS = {
    "imagenet": {"split": "imagenet_val", "task": "cls", "metric": "top1"},
    "coco": {"split": "coco_test", "task": "ret", "metric": "R@1"},
}


def emb_path(model, name):
    return emb_dir(model) / f"{name}.npy"


def has_emb(model, name):
    return emb_path(model, name).exists()


def save_emb(model, name, arr, meta=None):
    d = emb_dir(model)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{name}.npy", np.asarray(arr))
    if meta is not None:
        with open(d / f"{name}_meta.json", "w") as f:
            json.dump(meta, f, indent=2)


def load_emb(model, name, mmap=False):
    return np.load(emb_path(model, name), mmap_mode="r" if mmap else None)


def load_train_set(model, names):
    return np.concatenate([load_emb(model, n) for n in names]).astype(np.float32)


def evaluator_for(model, dataset, device):
    """Returns (evaluator, evaluation embeddings (N, D), dataset spec)."""
    spec = EVAL_SETS[dataset]
    f = load_emb(model, spec["split"]).astype(np.float32)
    if dataset == "coco":
        ev = TaskEvaluator("retrieval", device, cap_emb=load_emb(model, "text_coco_test"),
                           cap2img=load_emb(model, "coco_test_cap2img"))
    else:
        ev = TaskEvaluator("zeroshot", device, labels=load_emb(model, f"{spec['split']}_labels"),
                           text_emb=load_emb(model, f"text_{dataset}"))
    return ev, f, spec
