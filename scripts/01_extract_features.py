# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Frozen CLIP image and text embeddings, and the zero-shot performance of CLIP without communication.

    python scripts/01_extract_features.py --model ViT-L-14 --datasets imagenet_val imagenet_train100 coco_test coco_train
    python scripts/01_extract_features.py --model ViT-B-16 --datasets imagenet_val imagenet_train100 coco_test coco_train
Outputs: cache/emb/<model>/<dataset>.npy (L2-normalized image embeddings), the ImageNet labels, the class and caption
text embeddings, and results/clean_<model>.json (top-1 accuracy and Recall@k without communication).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from musc import data as D  # noqa: E402
from musc.features import class_text_embeddings, encode_loader, encode_texts, imagenet_prompts, load_clip  # noqa: E402
from musc.paths import REPO_ROOT, results_dir  # noqa: E402
from musc.store import evaluator_for, has_emb, save_emb  # noqa: E402
from musc.utils import device, load_config, run_info, save_json, seed_everything  # noqa: E402

DATASETS = ("imagenet_val", "imagenet_train100", "coco_test", "coco_train")


def image_source(name, cfg):
    """Image files, labels (ImageNet) and caption data (MSCOCO test) of one embedding set."""
    if name == "imagenet_val":
        files, labels, _ = D.imagenet_split("val")
        return files, labels, {}
    if name == "imagenet_train100":
        ex = cfg["extract"]
        lst = ex.get("imagenet_train_list")
        files, labels, _ = D.imagenet_split("train", file_list=REPO_ROOT / lst if lst else None,
                                            per_class=ex["imagenet_train_per_class"], seed=cfg["seed"])
        return files, labels, {}
    files, caps, cap2img, _ = D.coco_karpathy(name.split("_")[1])
    return files, None, ({"captions": caps, "cap2img": cap2img} if name == "coco_test" else {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="open_clip model name, e.g. ViT-L-14 or ViT-B-16")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--config", default="default")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    dev = device()
    torch.backends.cuda.matmul.allow_tf32 = True
    model, preprocess, tokenizer = load_clip(args.model, dev)

    for name in args.datasets:
        files, labels, extra = image_source(name, cfg)
        if labels is not None:
            save_emb(args.model, f"{name}_labels", labels)
        if "cap2img" in extra:
            save_emb(args.model, "coco_test_cap2img", extra["cap2img"])
        if has_emb(args.model, name) and not args.overwrite:
            print(f"[{args.model}] {name}: cached ({len(files)} images)")
            continue
        loader = DataLoader(D.ImageListDataset(files, preprocess), batch_size=cfg["extract"]["batch_size"],
                            shuffle=False, num_workers=cfg["extract"]["num_workers"], pin_memory=True)
        t0 = time.time()
        f = encode_loader(model.encode_image, loader, dev, desc=f"{args.model}/{name}")
        save_emb(args.model, name, f, meta={"n": len(files), "dim": int(f.shape[1]), **run_info()})
        print(f"[{args.model}] {name}: {f.shape} in {time.time() - t0:.0f}s")

    # text embeddings of the user-side task modules
    if any(n.startswith("imagenet") for n in args.datasets) and (args.overwrite or not has_emb(args.model, "text_imagenet")):
        names, templates = imagenet_prompts()
        save_emb(args.model, "text_imagenet", class_text_embeddings(model, tokenizer, names, templates, dev))
    if "coco_test" in args.datasets and (args.overwrite or not has_emb(args.model, "text_coco_test")):
        _, caps, _, _ = D.coco_karpathy("test")
        save_emb(args.model, "text_coco_test", encode_texts(model, tokenizer, caps, dev))

    # zero-shot performance without communication
    out = {}
    if has_emb(args.model, "imagenet_val") and has_emb(args.model, "text_imagenet"):
        ev, f, _ = evaluator_for(args.model, "imagenet", dev)
        f = torch.as_tensor(f, device=dev)
        out["imagenet_top1"] = float(ev.score(f, torch.arange(len(f), device=dev))[1].float().mean())
    if has_emb(args.model, "coco_test") and has_emb(args.model, "text_coco_test"):
        ev, f, _ = evaluator_for(args.model, "coco", dev)
        f = torch.as_tensor(f, device=dev)
        for k, v in ev.score(f, torch.arange(len(f), device=dev), ks=(1, 5, 10)).items():
            out[f"coco_i2t_R@{k}"] = float(v.float().mean())
    save_json({**out, "info": run_info()}, results_dir() / f"clean_{args.model}.json")
    print(f"[{args.model}] without communication: {out}")


if __name__ == "__main__":
    main()
