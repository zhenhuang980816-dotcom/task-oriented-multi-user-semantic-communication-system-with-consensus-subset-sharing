# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Image datasets. Images are read lazily; only file lists, labels, and captions are built here.

Expected layout under DATA_ROOT (see README.md):
    imagenet/val/<wnid>/*.JPEG        ImageNet-1k validation set (50,000 images in 1,000 class folders)
    imagenet/train/<wnid>/*.JPEG      ImageNet-1k training set (a fixed subset of 100 images per class is used)
    coco/train2014/*.jpg, coco/val2014/*.jpg
    coco/dataset_coco.json            Karpathy split of MSCOCO 2014
The sorted wnid order of the class folders is the standard ImageNet label order of the CLIP class names.

The images are ordered as in the experiments of the paper, so that the same seeds give the same halves and request
groups: the validation images by file name (ILSVRC2012_val_00000001.JPEG, ...), the training subset by class and by
file name within a class. The training subset of the paper is listed in splits/imagenet_train100.txt.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .paths import DATA_ROOT

IMG_EXT = {".jpeg", ".jpg", ".png"}


class ImageListDataset(Dataset):
    """Returns (transformed image, index) for a list of image files."""

    def __init__(self, files, transform):
        self.files, self.transform = list(files), transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as im:
            return self.transform(im.convert("RGB")), i


def imagenet_split(split, root=None, file_list=None):
    """Image files, labels, and wnids of an ImageNet split.

    split 'val': all images of the class folders. split 'train': the images listed in file_list, a text file with one
    '<wnid>/<file name>' per line (training subset of the paper: splits/imagenet_train100.txt, 100 images per class).
    """
    base = Path(root or DATA_ROOT) / "imagenet" / split
    wnids = sorted(p.name for p in base.iterdir() if p.is_dir())
    if len(wnids) != 1000:
        raise RuntimeError(f"expected 1000 class folders in {base}, found {len(wnids)}")
    y = {w: i for i, w in enumerate(wnids)}
    if split == "train":
        if file_list is None:
            raise ValueError("the ImageNet training subset needs its file list (splits/imagenet_train100.txt)")
        rel = [line.strip() for line in Path(file_list).read_text().splitlines() if line.strip()]
        files = [base / r for r in rel]
        missing = [f for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} listed images missing under {base}, e.g. {missing[0]}")
        labels = [y[Path(r).parent.name] for r in rel]
    else:
        files, labels = [], []
        for w in wnids:
            fs = sorted(p for p in (base / w).iterdir() if p.suffix.lower() in IMG_EXT)
            files += fs
            labels += [y[w]] * len(fs)
    order = sorted(range(len(files)), key=lambda i: files[i].name if split == "val" else (labels[i], files[i].name))
    return [files[i] for i in order], np.asarray([labels[i] for i in order], dtype=np.int64), wnids


def coco_karpathy(split, root=None):
    """MSCOCO 2014 under the Karpathy split.

    split: 'test' (5,000 images), 'val' (5,000 images), or 'train' (train + restval).
    Returns image files, captions (flat list), cap2img (image index of every caption), and the COCO ids.
    """
    base = Path(root or DATA_ROOT) / "coco"
    with open(base / "dataset_coco.json") as f:
        images = json.load(f)["images"]
    keep = {"train": {"train", "restval"}, "val": {"val"}, "test": {"test"}}[split]
    files, caps, cap2img, ids = [], [], [], []
    for im in images:
        if im["split"] not in keep:
            continue
        idx = len(files)
        files.append(base / im["filepath"] / im["filename"])
        ids.append(im["cocoid"])
        for s in im["sentences"]:
            caps.append(s["raw"].strip())
            cap2img.append(idx)
    return files, caps, np.asarray(cap2img, dtype=np.int64), np.asarray(ids, dtype=np.int64)
