# Multi-User Semantic Communication Based on Large Models

Code for the paper **"Multi-User Semantic Communication Based on Large Models"**.

Author: Huang Zhen · Last modified: 2026-10-04

A base station serves multiple users that request semantically related images for zero-shot tasks (image classification on ImageNet-1k and image-text retrieval on MSCOCO). The CLIP image embedding of every image is encoded by a joint source-channel encoder into semantic tokens. With **consensus subset sharing (CSS)**, each token is shared only among the users that reach a consensus on it: the shared token is broadcast once, every user adopts the broadcast tokens within its own tolerance (a personalized **semantic overlap ratio, SOR**), and the remaining tokens are sent privately on orthogonal sub-bands. The task performance of each user is characterized as a Gompertz function of its SOR and SNR, and the SORs, bandwidth, and power are jointly optimized to minimize the average latency under the task-performance requirements by a **Lagrangian dual decomposition** (Algorithm 1) with closed-form bandwidth and power allocation (Proposition 1).

## Repository structure

| Path | Contents |
|---|---|
| `musc/css.py` | Consensus subset sharing, personalized SORs, and the two-phase (broadcast + private) link |
| `musc/jscc.py` | Joint source-channel encoder and decoder (MLPs) and their training with the cosine loss |
| `musc/fit.py` | Gompertz task-performance model, least-squares fitting, and the SNR threshold |
| `musc/opt.py` | Closed-form bandwidth and power allocation (Proposition 1) and Lagrangian dual decomposition (Algorithm 1) |
| `musc/system.py` | Channel realizations, table of fitted parameters, and the allocation problem of a setting |
| `musc/groups.py` | Groups of users with high, medium, and low content correlation (and of one ImageNet class) |
| `musc/features.py`, `musc/tasks.py`, `musc/store.py`, `musc/data.py`, `musc/channel.py` | CLIP encoders, zero-shot task modules, embedding cache, datasets, equalized AWGN channel |
| `scripts/01_extract_features.py` – `scripts/06_closed_loop.py` | The experiment pipeline (see below) |
| `configs/default.yaml` | All settings of the experiments in Section V |
| `splits/imagenet_train100.txt` | The 100,000 ImageNet training images (100 per class) on which the JSCC of the paper was trained |
| `paper_results/` | Results behind every figure and table of the paper (see `paper_results/README.md`) |

## Installation

Python 3.10 or newer and a CUDA GPU (the feature extraction, the JSCC training, and the CSS measurements run on the GPU; the allocation runs on the CPU):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The CLIP weights (open_clip, OpenAI weights of ViT-L/14 and ViT-B/16) are downloaded by open_clip on first use.

## Data

Place the datasets under `data/` (or set `MUSC_DATA_ROOT`):

```
data/imagenet/val/<wnid>/*.JPEG      ImageNet-1k (ILSVRC 2012) validation set, 50,000 images in 1,000 class folders
data/imagenet/train/<wnid>/*.JPEG    ImageNet-1k training set in class folders (100 images per class are used)
data/coco/train2014/*.jpg            MSCOCO 2014 training images
data/coco/val2014/*.jpg              MSCOCO 2014 validation images
data/coco/dataset_coco.json          Karpathy split (caption_datasets.zip of Karpathy and Fei-Fei)
```

The official ImageNet validation archive can be arranged into class folders with the devkit, e.g. by `torchvision.datasets.ImageNet(root, split="val")`. Embeddings, JSCC checkpoints, and user groups are written to `cache/` (`MUSC_CACHE_ROOT`) and all results to `results/` (`MUSC_RESULTS_ROOT`).

The images are ordered as in the experiments of the paper, so that the same seeds give the same user groups: the validation images by file name (`ILSVRC2012_val_00000001.JPEG`, ...), and the training subset by class and by file name within a class. The training subset is the one listed in `splits/imagenet_train100.txt` (`extract.imagenet_train_list`); with `imagenet_train_list: null` it is drawn again by the procedure that produced it (per class, `random.Random(2026).sample` of the name-sorted files).

## Reproducing the experiments

```bash
# 1. CLIP image and text embeddings (ViT-L/14 is the large model; ViT-B/16 is used for comparison)
python scripts/01_extract_features.py --model ViT-L-14
python scripts/01_extract_features.py --model ViT-B-16

# 2. JSCC with L = 80 tokens per image, trained without task labels at SNRs drawn from [-10, 20] dB
python scripts/02_train_jscc.py --model ViT-L-14
python scripts/02_train_jscc.py --model ViT-B-16

# 3. task performance of CSS versus the SOR and the SNR (K = 2-8 users; high, medium, and low correlation)
python scripts/03_css_sweep.py --model ViT-L-14 --dataset imagenet
python scripts/03_css_sweep.py --model ViT-L-14 --dataset coco
#    users requesting images of the same class (comparison of the feature extractors)
python scripts/03_css_sweep.py --model ViT-L-14 --dataset imagenet --corr class --K 4
python scripts/03_css_sweep.py --model ViT-B-16 --dataset imagenet --corr class --K 4

# 4. Gompertz fit of every (model, task, K, correlation, SOR); the SOR-0 runs of CSS and of the reference
#    without broadcast are pooled, as in the paper
python scripts/04_fit.py

# 5. joint SOR, bandwidth, and power allocation (Algorithm 1), 5,000 channel realizations per setting
python scripts/05_allocate.py --sweep ptot        # total transmit power 10-40 dBm
python scripts/05_allocate.py --sweep K           # number of users 2-8
python scripts/05_allocate.py --sweep rho         # requirement ratio 0.8-0.95
python scripts/05_allocate.py --sweep retrieval   # fraction of retrieval users (K = 8)
python scripts/05_allocate.py --sweep corr        # content correlation
python scripts/05_allocate.py --single            # allocation example with K = 8 users

# 6. verification of the performance guarantee on the complete link
python scripts/06_closed_loop.py
```

| Step | Output in `results/` | Results of the paper |
|---|---|---|
| 1 | `clean_<model>.json` | zero-shot performance of CLIP without communication |
| 2 | `jscc_<model>_L80.csv` | task performance of the JSCC without sharing versus the SNR |
| 3 | `sweep_<model>_<dataset>.csv` | task performance of CSS versus the SOR, the SNR, the content correlation, and the feature extractor; broadcast ratio of CSS |
| 4 | `fit_params.csv` | fitted parameters of the Gompertz model and their coefficients of determination |
| 5 | `alloc_<sweep>.csv`, `alloc_<sweep>_channels.csv`, `alloc_single.json` | average latency, optimal SORs, sharing rate, number of channel uses, and allocation of the proposed scheme; certification of Algorithm 1 by the dual bound |
| 6 | `closed_loop.csv` | measured task performance minus the requirement of every user |

## Notes

- All random choices are seeded (`seed` in `configs/default.yaml`): the user groups, the noise realizations of every SNR, and the channel realizations, which are identical for all settings of an allocation sweep.
- As in the paper, the average latency and the number of channel uses in `alloc_<sweep>.csv` are computed over the channel realizations in which all compared schemes of the paper satisfy the requirements of all users (column `eval_subset` of `alloc_<sweep>_channels.csv`); `latency_ms_all` averages over the realizations in which the proposed scheme is feasible. The comparison schemes themselves are not part of this repository, nor is the ResNet-50 control of the feature-extractor comparison (its measurements are in `paper_results/`).
- The requirement of user k is g_th = rho × (its measured task performance without sharing and channel noise); the SNR thresholds are computed for g_th + Δg with the fitting margin Δg = 0.005.

## Replaying the results of the paper

`paper_results/` holds the measurements and fitted parameters of the paper, so the fit and the allocation can be replayed on the CPU without the GPU steps:

```bash
# fit of the measurements of the paper: reproduces paper_results/fit_params.json (910 settings, to the solver tolerance)
python scripts/04_fit.py --sweeps paper_results --out results/replay
# allocation with the fitted parameters of the paper: reproduces the proposed scheme in paper_results/sim_<sweep>.csv
python scripts/05_allocate.py --sweep ptot --fits paper_results/fit_params.json    # also K, rho, retrieval, corr
python scripts/05_allocate.py --single --fits paper_results/fit_params.json        # paper_results/sim_single.json
```

The columns of `alloc_<sweep>.csv` correspond to those of `sim_<sweep>.csv` as listed in `paper_results/README.md`; the replay reproduces them exactly. `scripts/06_closed_loop.py --fits paper_results/fit_params.json` runs the closed-loop verification with the fitted parameters of the paper (it needs the embeddings and the JSCC). JSCC checkpoints written by the experiment code of the paper are read by `musc/jscc.py` as well (place them at `cache/jscc/<model>/L80.pt`).

## Version history

- 2026-10-04: results of the paper added (`paper_results/`); replay of the fit and the allocation from them; images ordered
  as in the paper and the training subset of the paper listed in `splits/`; SOR-0 runs pooled in the fit, as in the paper;
  checkpoints of the paper readable.
- 2026-10-01: first public version.

## Citation

If you use this code, please cite the paper "Multi-User Semantic Communication Based on Large Models" by Huang Zhen.

## License

This code is released under the [MIT License](LICENSE). The datasets (ImageNet-1k, MSCOCO) and the pretrained CLIP weights are subject to their own terms of use.
