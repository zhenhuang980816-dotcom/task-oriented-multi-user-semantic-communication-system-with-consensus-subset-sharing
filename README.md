# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
**Author:** Huang Zhen | **Last modified:** 2026-12-10

Code of the proposed task-oriented multi-user semantic communication system with consensus subset sharing (CSS). A base station (BS) delivers related images to K users, each of which performs zero-shot classification (ImageNet-1k) or image-to-text retrieval (MSCOCO) with the frozen CLIP ViT-L/14 model. A JSCC encoder maps the CLIP embedding of each image to L = 80 complex symbols with aligned positions across users. At each symbol position, CSS forms the consensus subset of the users whose symbols lie within the consensus tolerance τ0 of the (refined) mean and broadcasts the mean over that subset; each user adopts broadcast symbols within its adoption tolerance τ_k, and the fraction of its L symbols taken from the broadcast stream is its adoption ratio δ_k. The remaining symbols are sent privately on orthogonal sub-bands. The tolerances are calibrated on the calibration half of the images, the task performance at each adoption ratio is characterized by a Gompertz task performance function of the effective SNR, and each task requirement becomes a closed-form SNR threshold. The average payload latency is minimized over the adoption ratios, bandwidth, and power by the dual-price search (Algorithm 1): a bandwidth price λ and a power price μ decouple the users at every candidate broadcast level δ0, the optimal bandwidth and power follow in closed form in the bandwidth-limited, power-limited, and jointly limited regimes (Proposition 1), and the recorded price pairs give the lower bound T_LB of eq. (37) and the primal-dual gap ε_PD of eq. (38). The allocations are validated on request groups of the held-out half.

## Repository structure

| Path | Contents |
|---|---|
| `musc/features.py`, `musc/tasks.py`, `musc/store.py`, `musc/data.py` | Frozen CLIP encoders, zero-shot task modules of eq. (3), embedding cache, datasets (Section II-A) |
| `musc/jscc.py` | JSCC encoder and decoder of eqs. (1), (2) and their training with the cosine loss of eq. (4) |
| `musc/channel.py` | Equalized AWGN channel of the broadcast and private phases (Section II-C) |
| `musc/css.py` | CSS symbol partition: consensus test of eq. (6) with one refinement, broadcast set of eq. (7), adoption set of eq. (8); calibration of τ0 and τ_k (Section III-A); two-phase transmission; signaling code length of the adoption patterns |
| `musc/groups.py`, `musc/mixed.py` | Calibration and held-out halves, request groups of high, medium, and low correlation, mixed-task request groups and their calibration |
| `musc/fit.py` | Gompertz task performance function of eq. (20), fit of eq. (21), SNR threshold of eq. (22) |
| `musc/opt.py` | Proposition 1 (eqs. (28)–(30)), dual-price search (Algorithm 1) over the admissible sets Φ_k(δ0), bounds of eqs. (37)–(38) |
| `musc/system.py` | Simulation setting of Section V-A: task performance profiles, channel realizations, instances of problem P1 |
| `musc/signaling.py` | Signaling-charged broadcast term ζ̃(δ0) = ζ(δ0) + N_c(δ0)/(R_c L) for the last two rows of Table II |
| `musc/paths.py`, `musc/utils.py` | Data, cache, and results locations; seeding, configuration, json io |
| `scripts/01_*.py` – `scripts/11_*.py` | Experiment pipeline and the numbers of the paper (see below) |
| `configs/default.yaml` | CLIP, JSCC, SNR grid, and simulation settings of Section V-A |
| `configs/css.yaml` | Halves, request groups, CSS sweeps, held-out checks, closed loop, and algorithm check settings |
| `splits/imagenet_train100.txt` | The 100,000 ImageNet training images (100 per class) on which the JSCC of the paper was trained |
| `paper_results/` | Results behind every figure, table, and number of the paper, and the request groups of the paper (see `paper_results/README.md`) |

## Installation

Python 3.10 or newer. Feature extraction, JSCC training, and the CSS measurements (scripts 01–05, 09, and `10_signaling.py --code-length`) run on a CUDA GPU; the fits and the allocation (scripts 06–08, `10_signaling.py --rc`, 11) run on the CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The OpenAI CLIP ViT-L/14 weights are downloaded by open_clip on first use.

## Data

Place the datasets under `data/` (or set `MUSC_DATA_ROOT`):

```
data/imagenet/val/<wnid>/*.JPEG      ImageNet-1k (ILSVRC 2012) validation set, 50,000 images in 1,000 class folders
data/imagenet/train/<wnid>/*.JPEG    ImageNet-1k training set in class folders (the images of splits/imagenet_train100.txt)
data/coco/train2014/*.jpg            MSCOCO 2014 training images
data/coco/val2014/*.jpg              MSCOCO 2014 validation images
data/coco/dataset_coco.json          Karpathy split of MSCOCO 2014 (5,000 test images; train and restval for training)
```

The ImageNet validation archive can be arranged into class folders with the devkit, e.g. by `torchvision.datasets.ImageNet(root, split="val")`. The images are ordered as in the experiments of the paper, so that the same seeds give the same halves and request groups: the validation images by file name, the training subset as listed in `splits/imagenet_train100.txt`. Embeddings and the JSCC checkpoint are written to `cache/` (`MUSC_CACHE_ROOT`), all other outputs to `results/` (`MUSC_RESULTS_ROOT`).

## Reproducing the experiments

```bash
# Section II-A: CLIP embeddings and JSCC (L = 80, trained without task labels at SNRs drawn from [-10, 20] dB)
python scripts/01_extract_features.py
python scripts/02_train_jscc.py

# Section V-A: calibration and held-out halves, request groups (single-task and mixed-task)
python scripts/03_make_request_groups.py
# or use the request groups of the paper instead (see Notes): mkdir -p results && cp -r paper_results/split results/

# Sections III-A and V-B: CSS on single-task request groups
python scripts/04_css_sweeps.py --half cal --dataset imagenet          # and --dataset coco
python scripts/04_css_sweeps.py --half test --dataset imagenet         # held-out half, calibration tau_0
python scripts/04_css_sweeps.py --adoption-tolerances --dataset imagenet
python scripts/04_css_sweeps.py --unequal-snr --dataset imagenet
python scripts/04_css_sweeps.py --adoption-check --dataset imagenet
python scripts/04_css_sweeps.py --partition-points

# Sections III-A and V-B: CSS on mixed-task request groups
python scripts/05_mixed_task_sweeps.py --sweep
python scripts/05_mixed_task_sweeps.py --adoption-tolerances

# Sections III-A and V-B: Gompertz task performance functions and their held-out check
python scripts/06_fit_task_performance.py

# Sections V-C to V-E: dual-price search over 5,000 channel realizations, algorithm check, held-out closed loop
python scripts/07_allocate.py --sweep ptot        # also --sweep K, --sweep rho, --sweep retrieval
python scripts/07_allocate.py --example
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/08_algorithm_check.py
python scripts/09_closed_loop.py

# Section V-C, Table II: signaling code length and the signaling-charged re-optimization
python scripts/10_signaling.py --code-length
python scripts/10_signaling.py --rc 4             # and --rc 6

# every number of the paper
python scripts/11_paper_numbers.py
```

| Script | Outputs (in `results/` unless stated) | Used in the paper |
|---|---|---|
| `01_extract_features.py` | `cache/emb/ViT-L-14/`, `clean_ViT-L-14.json` | CLIP embeddings of all later steps |
| `02_train_jscc.py` | `cache/jscc/ViT-L-14/L80.pt`, `jscc_history_L80.json` | JSCC of all later steps |
| `03_make_request_groups.py` | `split/` | halves and request groups of Section V-A (those of the paper: `paper_results/split/`) |
| `04_css_sweeps.py --half cal` | `sweeps/sweep_cal_<D>_css.csv`, `calib/tau0_<D>.csv` | Fig. 4(c), (d); Fig. 5(a), (b), (d); Table I (via 06); calibration accuracy of Section III-A |
| `04_css_sweeps.py --half test` | `sweeps/sweep_test_<D>_css.csv` | Fig. 5(c) (via 06) |
| `04_css_sweeps.py --adoption-tolerances` | `calib/adoption_tolerance_<D>.csv` | calibration accuracy of Section III-A |
| `04_css_sweeps.py --unequal-snr` | `sweeps/unequal_snr_test_<D>.csv` | unequal phase SNRs, Section V-B (via 06) |
| `04_css_sweeps.py --adoption-check` | `sweeps/adoption_check_test_<D>.csv` | 176 evaluations of Section V-B |
| `04_css_sweeps.py --partition-points` | `sweeps/partition_css_cal.csv` | CSS curves of Fig. 4(a), (b) |
| `05_mixed_task_sweeps.py` | `sweeps/mixed/*_css.csv`, `calib/adoption_tolerance_mixed_medium_c2r2.csv` | mixed-task profiles (via 06); tolerances of 09 and 10 |
| `06_fit_task_performance.py` | `fit_params*.json/.csv`, `table_fit_params.tex`, `model_check*.csv`, `unequal_snr_check_test.*` | Fig. 5; Table I; R², threshold errors, and held-out checks of Section V-B |
| `07_allocate.py` | `allocation/summary_<sweep>.csv`, `per_realization_<sweep>.csv.gz`, `cdf_20dBm.csv`, `example_K8.json` | Figs. 6, 7, 8; first five rows of Table II; Sections V-C and V-D |
| `08_algorithm_check.py` | `algorithm_check*.csv`, `algorithm_check_platform.json` | Algorithm 1 in Fig. 9(a); optimality, primal-dual gaps, and run times of Section V-E |
| `09_closed_loop.py` | `closed_loop.csv` | Fig. 9(b); 1,400 held-out operating points of Section V-E |
| `10_signaling.py` | `signaling/code_length.csv`, `signaling/summary_rc<R_c>.csv`, `per_realization_rc<R_c>.csv.gz` | last two rows of Table II |
| `11_paper_numbers.py` | printed | every number of the abstract, the introduction, Sections III–V, Tables I–II, and the conclusion |

The comparison schemes of the paper are not part of this code. Where a script needs their results, it reads them from `paper_results/` (results only): the all-user sharing sweeps that are pooled with CSS at δ = 0 in the fits of `06`, the latencies of Common ratio, all-user sharing, and unicast for the reductions in `07` and `10`, and the reference solutions (exhaustive search for K ≤ 6, best evaluated solution for K = 7, 8) for the optimality gaps in `08`.

## Replaying the results of the paper on the CPU

`paper_results/` holds the measurements, fits, and allocations of the paper, so the CPU steps can be replayed without the datasets and the GPU:

```bash
# Gompertz fits of the calibration-half sweeps of the paper: fit parameters and Table I
python scripts/06_fit_task_performance.py --sweeps-from paper_results
# dual-price search with the fits of the paper: latency, adoption ratios, regimes, T_LB, and eps_PD of every realization
python scripts/07_allocate.py --sweep ptot --fits-from paper_results      # also K, rho, retrieval
python scripts/07_allocate.py --example --fits-from paper_results         # allocation example of Fig. 8(c)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/08_algorithm_check.py --fits-from paper_results
# signaling-charged rows of Table II
python scripts/10_signaling.py --rc 4 --fits-from paper_results --code-length-from paper_results    # and --rc 6
# every number of the paper from paper_results/
python scripts/11_paper_numbers.py
```

The replays write to `results/` and reproduce the corresponding files of `paper_results/` (column correspondence in `paper_results/README.md`): the fit parameters, Table I, and the held-out checks exactly; the latencies, adoption ratios, regimes, T_LB, and ε_PD of the proposed system exactly; the latency reductions to within 1e-5, since the baseline latencies are stored with six significant digits. Run times depend on the CPU (the paper uses one thread of an Intel Xeon Gold 6148). `scripts/09_closed_loop.py --fits-from paper_results` and `scripts/10_signaling.py --code-length` also need the embeddings, the JSCC checkpoint, and the request groups (`paper_results/split/`).

## Notes

- Latency statistics: the latency reduction of realization n relative to baseline b is 1 − T_n/T_b,n, where T and T_b are the average payload latencies of the proposed system and the baseline. Means and medians are taken over all 5,000 channel realizations of a setting (all schemes are feasible in every realization), not over a feasible subset. The reductions relative to all-user sharing and Common ratio isolate the symbol partition and the per-user adoption ratios, respectively, and are reported separately.
- Requirement: g_th = ρ g_ref, where g_ref is the task performance after the noiseless JSCC without sharing (calibration half). The SNR thresholds of eq. (22) are computed for the design target g̃ = ρ g_ref + Δg with Δg = 0.005; thresholds outside the measured SNR interval of −15 to 25 dB are treated as inadmissible. The margin of an operating point on the held-out half is its measured mean task performance minus g_th.
- Seeds: every random choice is seeded (`seed: 2026` in `configs/default.yaml` and the seeds in `configs/css.yaml`): the halves and request groups, the noise realizations of every SNR, and the channel realizations, which are identical for all settings of a sweep. The seed of every stage is documented in its script.
- Request groups: the k-means of `03_make_request_groups.py` accumulates the cluster centroids by atomic additions on the GPU, so a rerun can move single images between clusters near a tie and then draws different groups for that setting. `paper_results/split/` holds the halves and request groups of the paper; with them in `results/split/`, scripts 04, 05, 09, and `10_signaling.py --code-length` reproduce the measurements of the paper.
- GPU arithmetic: the runs of the paper used V100 GPUs. TF32 matrix products are enabled where the runs of the paper enabled them, which matters only on GPUs with TF32 support.
- Comparison schemes (all-user sharing, No refinement, Random sharing, Pair-wise sharing, Common ratio, unicast, exhaustive search, GA, random search, greedy search) and the logistic function of Fig. 5(c) are not part of this code; their results are in `paper_results/`.

## License

This code is released under the [MIT License](LICENSE). The datasets (ImageNet-1k, MSCOCO) and the pretrained CLIP weights are subject to their own terms of use.
