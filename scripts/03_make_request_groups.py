# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Calibration and held-out halves of the evaluation images and the request groups of Section V-A.

    python scripts/03_make_request_groups.py
The ImageNet validation set (50,000 images) and the MSCOCO test set (5,000 images) are each split by a seeded
permutation of the image indices into a calibration half and a held-out half. Request groups of K_max = 8 users are
drawn inside one half only (see musc/groups.py):
    single-task groups  high, medium, and low correlation for both halves of both datasets
    mixed-task groups   two classification and two retrieval users for both halves (medium and low correlation),
                        and the further compositions (n_cls, n_ret) of the calibration half used for the mixed-task
                        task performance functions (medium correlation; high and low correlation for (2, 2))
Outputs (results/split/): split_<dataset>.npz, groups_<dataset>_<half>_<corr>.npy, mixed_<half>_<corr>[_c<n>r<m>].npz,
split_summary.json.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from musc.groups import group_seed, half_groups, mixed_groups, split_indices  # noqa: E402
from musc.paths import LM, groups_file, mixed_file, out_dir, split_file  # noqa: E402
from musc.store import EVAL_SETS, load_emb  # noqa: E402
from musc.utils import configs, device, write_json  # noqa: E402

# compositions (n_cls, n_ret) of the mixed-task calibration groups; the index j sets the seed of each setting
MIXED_COMPOSITIONS = [(1, 1), (1, 2), (2, 2), (3, 2), (3, 3), (3, 4), (4, 4), (7, 1), (6, 2), (5, 3), (3, 5), (2, 6), (1, 7)]
MIXED_SETTINGS = [("medium", c) for c in MIXED_COMPOSITIONS] + [("high", (2, 2)), ("low", (2, 2))]
MIXED_CLUSTER = {"high": 20, "medium": 200, "low": None}
CORR_ID = {"high": 1, "medium": 2, "low": 3}


def main():
    cfg, css = configs()
    dev = device()
    t0 = time.time()
    out = out_dir("split")
    gs = css["groups"]
    summary = {"split_seed": css["split"]["seed"], "group_seed": gs["seed"], "K_max": gs["K_max"],
               "cluster_size": gs["cluster_size"], "datasets": {}}
    emb, splits = {}, {}
    for j, ds in enumerate(css["split"]["datasets"]):
        e = load_emb(LM, EVAL_SETS[ds]["split"]).astype(np.float32)
        cal, test = split_indices(len(e), css["split"]["seed"] + j)
        np.savez(split_file(ds), cal=cal, test=test)
        emb[ds], splits[ds] = e, {"cal": cal, "test": test}
        info = {"n_images": int(len(e)), "n_cal": int(len(cal)), "n_test": int(len(test)),
                "permutation_seed": int(css["split"]["seed"] + j), "groups": {}}
        for half in ("cal", "test"):
            idx = splits[ds][half]
            for corr in ("high", "medium", "low"):
                seed = group_seed(gs["seed"], ds, half, corr)
                g = half_groups(e[idx], idx, gs["n_groups"][ds], gs["K_max"], corr, seed, dev, gs["cluster_size"])
                assert np.isin(g, idx).all(), "group outside its half"
                np.save(groups_file(ds, half, corr), g)
                info["groups"][f"{half}_{corr}"] = {"seed": seed, "shape": list(g.shape),
                                                    "distinct_images": int(len(np.unique(g)))}
                print(f"{ds} {half} {corr}: {g.shape}, {len(np.unique(g))} distinct images ({time.time() - t0:.0f}s)",
                      flush=True)
        summary["datasets"][ds] = info
    assert len(np.intersect1d(splits["imagenet"]["cal"], splits["imagenet"]["test"])) == 0
    assert len(np.intersect1d(splits["coco"]["cal"], splits["coco"]["test"])) == 0

    # mixed-task groups with two classification and two retrieval users (both halves, medium and low correlation)
    mx = css["mixed"]
    summary["mixed"] = {}
    for h, half in enumerate(("cal", "test")):
        for c, corr in enumerate(("medium", "low")):
            seed = mx["seed"] + 10 * h + c
            ga, gb, info = mixed_groups(emb["imagenet"][splits["imagenet"][half]], splits["imagenet"][half],
                                        emb["coco"][splits["coco"][half]], splits["coco"][half], mx["n_groups"],
                                        mx["n_imagenet"], mx["n_coco"], seed, dev,
                                        cluster_size=mx["cluster_size"] if corr == "medium" else None)
            np.savez(mixed_file(half, corr), imagenet=ga, coco=gb)
            info.update(seed=seed, n_groups=int(len(ga)), distinct_imagenet=int(len(np.unique(ga))),
                        distinct_coco=int(len(np.unique(gb))))
            summary["mixed"][f"{half}_{corr}"] = info
            print(f"mixed {half} {corr}: {info}", flush=True)

    # further compositions of the mixed-task calibration groups (drawn with TF32 matrix products allowed, which
    # matters on GPUs with TF32 support only)
    torch.backends.cuda.matmul.allow_tf32 = True
    for j, (corr, comp) in enumerate(MIXED_SETTINGS):
        p = mixed_file("cal", corr, comp)
        if comp == (2, 2) and corr in ("medium", "low"):
            continue                                       # drawn above
        seed = mx["seed"] + 1000 + 10 * j + CORR_ID[corr]
        ga, gb, info = mixed_groups(emb["imagenet"][splits["imagenet"]["cal"]], splits["imagenet"]["cal"],
                                    emb["coco"][splits["coco"]["cal"]], splits["coco"]["cal"], mx["n_groups"], comp[0],
                                    comp[1], seed, dev, cluster_size=MIXED_CLUSTER[corr])
        np.savez(p, imagenet=ga, coco=gb)
        info.update(seed=seed, distinct_imagenet=int(len(np.unique(ga))), distinct_coco=int(len(np.unique(gb))))
        summary["mixed"][f"cal_{corr}_c{comp[0]}r{comp[1]}"] = info
        print(f"mixed cal {corr} {comp}: {info}", flush=True)
    summary["seconds"] = time.time() - t0
    write_json(summary, out / "split_summary.json")
    print(f"saved {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
