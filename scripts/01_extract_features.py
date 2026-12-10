# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Frozen CLIP ViT-L/14 image and text embeddings (Section II-A, Section V-A).

    python scripts/01_extract_features.py
Outputs (cache/emb/ViT-L-14/): L2-normalized image embeddings of the ImageNet validation set (imagenet_val), the
ImageNet training subset (imagenet_train100), and the MSCOCO Karpathy test and training sets (coco_test, coco_train);
the ImageNet labels; the prompt-ensembled class text embeddings (text_imagenet); the caption embeddings of the MSCOCO
test set (text_coco_test) with the image index of every caption. The zero-shot performance of CLIP without
communication is written to results/clean_ViT-L-14.json.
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
from musc.paths import LM, REPO_ROOT, out_dir  # noqa: E402
from musc.store import evaluator_for, has_emb, save_emb  # noqa: E402
from musc.utils import device, load_config, run_info, save_json, seed_everything  # noqa: E402

DATASETS = ("imagenet_val", "imagenet_train100", "coco_test", "coco_train")


def image_source(name, cfg):
    """Image files, labels (ImageNet), and caption data (MSCOCO test set) of one embedding set."""
    if name == "imagenet_val":
        files, labels, _ = D.imagenet_split("val")
        return files, labels, {}
    if name == "imagenet_train100":
        files, labels, _ = D.imagenet_split("train", file_list=REPO_ROOT / cfg["extract"]["imagenet_train_list"])
        return files, labels, {}
    files, caps, cap2img, _ = D.coco_karpathy(name.split("_")[1])
    return files, None, ({"captions": caps, "cap2img": cap2img} if name == "coco_test" else {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config("default")
    seed_everything(cfg["seed"])
    dev = device()
    torch.backends.cuda.matmul.allow_tf32 = True
    model, preprocess, tokenizer = load_clip(LM, dev)

    for name in args.datasets:
        files, labels, extra = image_source(name, cfg)
        if labels is not None:
            save_emb(LM, f"{name}_labels", labels)
        if "cap2img" in extra:
            save_emb(LM, "coco_test_cap2img", extra["cap2img"])
        if has_emb(LM, name) and not args.overwrite:
            print(f"[{LM}] {name}: cached ({len(files)} images)")
            continue
        loader = DataLoader(D.ImageListDataset(files, preprocess), batch_size=cfg["extract"]["batch_size"],
                            shuffle=False, num_workers=cfg["extract"]["num_workers"], pin_memory=True)
        t0 = time.time()
        f = encode_loader(model.encode_image, loader, dev, desc=f"{LM}/{name}")
        dt = time.time() - t0
        save_emb(LM, name, f, meta={"n": len(files), "dim": int(f.shape[1]), "seconds": dt, "normalized": True,
                                    **run_info()})
        print(f"[{LM}] {name}: {f.shape} in {dt:.0f}s")

    # text embeddings of the task modules of the users (zero-shot classification, image-to-text retrieval)
    if any(n.startswith("imagenet") for n in args.datasets) and (args.overwrite or not has_emb(LM, "text_imagenet")):
        names, templates = imagenet_prompts()
        save_emb(LM, "text_imagenet", class_text_embeddings(model, tokenizer, names, templates, dev),
                 meta={"n_classes": len(names), "n_templates": len(templates)})
    if "coco_test" in args.datasets and (args.overwrite or not has_emb(LM, "text_coco_test")):
        _, caps, _, _ = D.coco_karpathy("test")
        save_emb(LM, "text_coco_test", encode_texts(model, tokenizer, caps, dev), meta={"n_captions": len(caps)})

    # zero-shot performance without communication
    out = {}
    if has_emb(LM, "imagenet_val") and has_emb(LM, "text_imagenet"):
        ev, f, _ = evaluator_for(LM, "imagenet", dev)
        f = torch.as_tensor(f, device=dev)
        out["imagenet_top1"] = float(ev.score(f, torch.arange(len(f), device=dev))[1].float().mean())
    if has_emb(LM, "coco_test") and has_emb(LM, "text_coco_test"):
        ev, f, _ = evaluator_for(LM, "coco", dev)
        f = torch.as_tensor(f, device=dev)
        for k, v in ev.score(f, torch.arange(len(f), device=dev), ks=(1, 5, 10)).items():
            out[f"coco_i2t_R@{k}"] = float(v.float().mean())
    save_json({**out, "info": run_info()}, out_dir() / f"clean_{LM}.json")
    print(f"[{LM}] without communication: {out}")


if __name__ == "__main__":
    main()
