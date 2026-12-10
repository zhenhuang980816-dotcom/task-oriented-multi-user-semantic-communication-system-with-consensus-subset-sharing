# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Training of the JSCC encoder and decoder by eq. (4) (Section II-A, Section V-A).

    python scripts/02_train_jscc.py
The JSCC maps a CLIP ViT-L/14 image embedding (D = 768) to L = 80 complex symbols. It is trained on the embeddings of
the ImageNet training subset and the MSCOCO Karpathy training set (5% held out for validation) with per-sample SNRs
drawn uniformly from -10 to 20 dB, AdamW with cosine annealing, and early stopping on the validation loss.
Outputs: cache/jscc/ViT-L-14/L80.pt (checkpoint used by every later script), results/jscc_history_L80.json.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from musc.jscc import JSCC, save_jscc, train_jscc  # noqa: E402
from musc.paths import LM, jscc_path, out_dir  # noqa: E402
from musc.store import load_train_set  # noqa: E402
from musc.utils import device, load_config, run_info, save_json, seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, help="symbols per image (default: jscc.L of configs/default.yaml)")
    args = ap.parse_args()
    cfg = load_config("default")
    jc = dict(cfg["jscc"], seed=cfg["seed"])
    L = args.L or jc["L"]
    seed_everything(cfg["seed"])
    dev = device()
    torch.backends.cuda.matmul.allow_tf32 = True

    names = jc["train_sets"]
    feats = load_train_set(LM, names)
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(feats))
    n_val = int(round(jc["val_fraction"] * len(feats)))
    f_val, f_tr = torch.from_numpy(feats[perm[:n_val]]), torch.from_numpy(feats[perm[n_val:]])
    print(f"[{LM}] train {len(f_tr)} / val {len(f_val)} embeddings from {names}, dim {feats.shape[1]}")

    seed_everything(cfg["seed"] + L)
    model = JSCC(feats.shape[1], L, jc["hidden"])
    t0 = time.time()
    model, hist = train_jscc(model, f_tr, f_val, jc, dev)
    dt = time.time() - t0
    save_jscc(model, jscc_path(LM, L), extra={"train_sets": names, "seconds": dt, **run_info()})
    save_json({"L": L, "history": hist, "seconds": dt, "config": jc}, out_dir() / f"jscc_history_L{L}.json")
    print(f"[{LM}] L={L}: trained in {dt:.0f}s, best validation loss {min(h['val_loss'] for h in hist):.5f}; "
          f"saved {jscc_path(LM, L)}")


if __name__ == "__main__":
    main()
