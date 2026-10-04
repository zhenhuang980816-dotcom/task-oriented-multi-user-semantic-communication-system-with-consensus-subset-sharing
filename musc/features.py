# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Frozen CLIP image and text encoders (open_clip, OpenAI weights)."""
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def load_clip(name, device):
    """CLIP model, image preprocessing, and tokenizer. The OpenAI weights were trained with QuickGELU, which recent
    open_clip versions only enable on request (without it the zero-shot accuracy drops by several points)."""
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained="openai", device=device,
                                                                 force_quick_gelu=True)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(name)


@torch.no_grad()
def encode_loader(encode_fn, loader, device, amp=True, desc="encode"):
    """Run the frozen image encoder over a DataLoader yielding (images, index). Returns L2-normalized (N, D)."""
    feats, idxs = [], []
    for x, idx in tqdm(loader, desc=desc, mininterval=30):
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and x.is_cuda):
            f = encode_fn(x)
        feats.append(F.normalize(f.float(), dim=-1).cpu())
        idxs.append(idx)
    feats, idxs = torch.cat(feats), torch.cat(idxs)
    out = torch.empty_like(feats)
    out[idxs] = feats
    return out.numpy()


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, batch_size=512):
    out = []
    for i in range(0, len(texts), batch_size):
        tok = tokenizer(texts[i:i + batch_size]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=tok.is_cuda):
            f = model.encode_text(tok)
        out.append(F.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def class_text_embeddings(model, tokenizer, classnames, templates, device):
    """Prompt-ensembled class embeddings: mean of the normalized template embeddings, renormalized."""
    out = []
    for c in tqdm(classnames, desc="class prompts", mininterval=30):
        e = encode_texts(model, tokenizer, [t(c) for t in templates], device)
        m = e.mean(0)
        out.append(m / np.linalg.norm(m))
    return np.stack(out).astype(np.float32)


def imagenet_prompts():
    """ImageNet class names and the prompt templates (e.g. 'a photo of a {class}.') released with CLIP."""
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES
    return list(IMAGENET_CLASSNAMES), list(OPENAI_IMAGENET_TEMPLATES)
