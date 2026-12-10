# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""User-side task modules of eq. (3) (Section II-A).

Zero-shot classification: argmax of the cosine similarity with the class text embeddings (top-1 accuracy).
Image-to-text retrieval: rank all candidate captions by cosine similarity; a query is a hit at rank k if any of its
ground-truth captions is among the top k (Recall@1 for k = 1).
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def zeroshot_correct(f_hat, text_emb, labels, chunk=16384):
    """f_hat: (N, D); text_emb: (C, D) L2-normalized; labels: (N,) -> bool (N,)."""
    out = []
    t = text_emb.to(f_hat.dtype)
    for i in range(0, len(f_hat), chunk):
        q = F.normalize(f_hat[i:i + chunk], dim=-1)
        out.append((q @ t.T).argmax(-1) == labels[i:i + chunk])
    return torch.cat(out)


@torch.no_grad()
def retrieval_hits(f_hat, img_ids, cap_emb, cap2img, ks=(1, 5), chunk=4096):
    """Image-to-text retrieval.

    f_hat: (N, D) recovered query embeddings; img_ids: (N,) index of each query image in the test set;
    cap_emb: (M, D) normalized caption embeddings; cap2img: (M,) image index of every caption.
    Returns {k: bool (N,)}.
    """
    kmax = max(ks)
    hits = {k: [] for k in ks}
    t = cap_emb.to(torch.float16 if f_hat.is_cuda else f_hat.dtype)
    for i in range(0, len(f_hat), chunk):
        q = F.normalize(f_hat[i:i + chunk].float(), dim=-1).to(t.dtype)
        top = (q @ t.T).topk(kmax, dim=-1).indices                # (n, kmax)
        match = cap2img[top] == img_ids[i:i + chunk, None]        # (n, kmax)
        for k in ks:
            hits[k].append(match[:, :k].any(-1))
    return {k: torch.cat(v) for k, v in hits.items()}


class TaskEvaluator:
    """Evaluates a batch of recovered embeddings for one dataset.

    kind: 'zeroshot' (ImageNet classification) or 'retrieval' (MSCOCO image-to-text retrieval).
    score(f_hat, item_idx) returns the per-query hit (bool) of top-1 accuracy or Recall@k.
    """

    def __init__(self, kind, device, labels=None, text_emb=None, cap_emb=None, cap2img=None):
        self.kind = kind
        to = lambda x: None if x is None else torch.as_tensor(x).to(device)
        self.labels, self.text_emb = to(labels), to(text_emb)
        self.cap_emb, self.cap2img = to(cap_emb), to(cap2img)
        if self.text_emb is not None:
            self.text_emb = F.normalize(self.text_emb.float(), dim=-1)
        if self.cap_emb is not None:
            self.cap_emb = F.normalize(self.cap_emb.float(), dim=-1)

    def score(self, f_hat, item_idx, ks=(1,)):
        if self.kind == "zeroshot":
            return {1: zeroshot_correct(f_hat.float(), self.text_emb, self.labels[item_idx])}
        if self.kind == "retrieval":
            return retrieval_hits(f_hat, item_idx, self.cap_emb, self.cap2img, ks=ks)
        raise ValueError(self.kind)
