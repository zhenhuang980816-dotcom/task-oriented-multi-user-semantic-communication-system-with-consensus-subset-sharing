# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Multi-user semantic token communication based on large models.

paths     default locations of the datasets, caches, and results
utils     seeding, configuration, json io
data      ImageNet-1k (zero-shot classification) and MSCOCO with the Karpathy split (image-text retrieval)
features  frozen CLIP image and text encoders
tasks     user-side zero-shot task modules (classification, retrieval)
store     cached embeddings and the task evaluator of each dataset
groups    groups of users with high, medium, and low content correlation
channel   equalized AWGN channel for complex semantic tokens
jscc      joint source-channel encoder and decoder (MLPs, cosine loss)
css       consensus subset sharing (CSS) with personalized semantic overlap ratios (SORs) and the two-phase link
fit       Gompertz task-performance model g(delta, SNR) and the SNR threshold
opt       closed-form bandwidth and power allocation (Proposition 1) and Lagrangian dual decomposition (Algorithm 1)
system    channel realizations, fitted-parameter table, and the allocation problem of a setting
"""
