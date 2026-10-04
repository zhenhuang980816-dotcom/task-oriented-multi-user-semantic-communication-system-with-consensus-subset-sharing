# Results of the paper

Author: Huang Zhen · Last modified: 2026-10-04

The results behind every figure and table of the paper (CLIP ViT-L/14 unless stated otherwise). They were produced by the complete experiment code, which also runs the comparison schemes of the paper; the scripts of this repository write their own outputs to `results/`, so these files are kept apart.

## Files

| File | Content | Paper |
|---|---|---|
| `partition_baselines.csv` | Channel uses and task performance of CSS (with and without refinement) and of the comparison partitions (all-user, pairwise and random sharing) | Fig. 2(a), (b) |
| `sweep_<model>_<dataset>[_class][_subset].csv` | Task performance versus the SOR and the SNR for K = 2–8 users and three content correlations; `_subset` is CSS (column `partition` = `subset`), the files without it are all-user (MDMA-based) sharing; `_class` are users requesting images of one ImageNet class (feature-extractor comparison, including ResNet-50) | Fig. 2(c)–(f), Fig. 3(a), (b) |
| `fit_params.csv`, `fit_params.json` | Fitted Gompertz parameters a, b, c, R², RMSE, broadcast ratio ζ and the SNR range of every setting | Fig. 3, fitted-parameter table |
| `effsnr_check.json` | Check of the effective SNR against the fitted model at unequal broadcast and private SNRs | Sec. V-B |
| `sim_ptot.csv`, `sim_K.csv`, `sim_rho.csv`, `sim_retrieval.csv` | Average latency, probability of satisfying the requirements, number of channel uses and SORs of all schemes versus the total transmit power, the number of users, the requirement ratio and the fraction of retrieval users (5,000 channel realizations per point) | Fig. 4, Fig. 5(a), (c) |
| `sim_corr.csv` | Optimal SORs versus the content correlation | Fig. 5(b) |
| `sim_single.json` | Allocation example with K = 8 users | Fig. 6(a) |
| `algorithms_summary.csv` | Optimality gap and run time of Algorithm 1 against exhaustive search (K ≤ 6, best found for K = 7, 8), greedy search, a genetic algorithm and random search | Fig. 6(b), (c) |
| `closed_loop.csv` | Measured task performance minus the requirement of every user when the optimized allocation is applied to the complete link (7 power points × 100 channel realizations × 4 users) | Fig. 7 |

## Correspondence with the scripts of this repository

| File here | Output of | Name written by the script |
|---|---|---|
| `sweep_*_subset.csv` (CSS) | `scripts/03_css_sweep.py` | `sweep_<model>_<dataset>.csv`, rows with `partition` = `css` |
| SOR-0 rows of the other `sweep_*.csv` (no broadcast at the SOR 0) | `scripts/03_css_sweep.py` | rows with `partition` = `unicast` |
| `fit_params.csv`, `fit_params.json` | `scripts/04_fit.py` | same |
| `sim_<sweep>.csv`, `sim_single.json` | `scripts/05_allocate.py` | `alloc_<sweep>.csv`, `alloc_single.json` (proposed scheme only) |
| `closed_loop.csv` | `scripts/06_closed_loop.py` | same |

`partition_baselines.csv`, `algorithms_summary.csv`, the comparison-scheme columns of `sim_*.csv`, the all-user sharing runs at SORs above 0 (`sweep_*.csv` without `_subset`) and the ResNet-50 measurements (`sweep_resnet50_*.csv`) come from the comparison schemes and controls, which are not part of this repository.

## Columns of `sim_*.csv`

`n_all_feasible` is the number of channel realizations in which all compared schemes satisfy the requirements of all users (out of `n_channel`).

- Averages over these realizations: `<scheme>_latency_ms`, `<scheme>_cu_allfeas` (channel uses normalized by those without sharing), `<scheme>_delta_allfeas`, `<scheme>_delta_cls_allfeas`, `<scheme>_delta_ret_allfeas`, and `gain_vs_<scheme>` = 1 − (latency of the proposed scheme) / (latency of `<scheme>`).
- Averages over the realizations in which `<scheme>` itself is feasible: `<scheme>_delta_mean`, `<scheme>_delta_cls_mean`, `<scheme>_delta_ret_mean`.
- Rates over all realizations: `<scheme>_feasible_rate` and `<scheme>_share_rate` (realizations with an average SOR above 0).
- Proposed scheme only: the allocation cases of Proposition 1 (`case_A`, `case_B`, `case_C`) and the optimality gap to the dual bound (`gap_mean`, `gap_max`, and `certified_rate`, the share of realizations with a gap below 1e-6).

`scripts/05_allocate.py --fits paper_results/fit_params.json` replays the proposed scheme; its `alloc_<sweep>.csv` holds the same numbers under these names:

| `alloc_<sweep>.csv` | `sim_<sweep>.csv` |
|---|---|
| `n_eval_subset` | `n_all_feasible` |
| `feasible_rate`, `latency_ms`, `cu` | `Proposed_feasible_rate`, `Proposed_latency_ms`, `Proposed_cu_allfeas` |
| `delta_mean`, `delta_cls`, `delta_ret` | `Proposed_delta_mean`, `Proposed_delta_cls_mean`, `Proposed_delta_ret_mean` |
| `share_rate` | `Proposed_share_rate` |
| `case_A`, `case_B`, `case_C`, `gap_mean`, `gap_max`, `certified_rate` | same names |

In `fit_params.*` and `sweep_*.csv`, the broadcast ratio ζ is called `beta`; `scripts/04_fit.py` and `musc/system.py` read these files as they are.
