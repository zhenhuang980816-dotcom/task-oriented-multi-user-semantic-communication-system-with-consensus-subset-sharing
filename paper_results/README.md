# Results of the paper
**Author:** Huang Zhen | **Last modified:** 2026-12-10

The results behind every figure, table, and number of the paper, and the request groups on which they were measured. All values are those of the runs of the paper, copied unchanged; columns that the paper does not use are omitted, and the names of columns and schemes follow the paper (mapping at the end). Results of the comparison schemes are included as results only; their code is not part of this repository. `scripts/11_paper_numbers.py` prints every number of the paper from these files.

Per-realization files are gzipped CSV and hold six significant digits; summaries hold full precision. Latency reductions are 1 − T/T_b per channel realization, with T and T_b the average payload latencies of the proposed system and baseline b (in seconds for `n_img` = 1,000 images per user, a common scale factor); summary means and medians are taken over all 5,000 realizations of a setting. Task performance values are fractions (top-1 accuracy for classification, Recall@1 for retrieval); SNRs are in dB, `inf` denotes the noiseless point.

## Files

| File | Contents | Paper | Written by |
|---|---|---|---|
| `split/split_<dataset>.npz`, `split/groups_<dataset>_<half>_<corr>.npy`, `split/mixed_<half>_<corr>[_c<n>r<m>].npz` | calibration and held-out halves (image indices) and the request groups of the paper (K_max = 8 image indices per single-task group; ImageNet and MSCOCO indices per mixed-task group) | Section V-A; inputs of every measurement | `03_make_request_groups.py` |
| `sweeps/sweep_cal_<dataset>_css.csv` | CSS on calibration request groups: task performance per (correlation, K, δ, SNR), τ0, measured adoption ratio, broadcast ratio ζ | Figs. 4(c), (d), 5(a), (b), (d); Table I | `04_css_sweeps.py --half cal` |
| `sweeps/sweep_cal_<dataset>_alluser.csv` | all-user sharing on the same groups | Figs. 4(c), (d); pooled with CSS at δ = 0 in the fits | comparison scheme |
| `sweeps/sweep_test_<dataset>_css.csv` | CSS on held-out request groups with the calibration τ0 | Fig. 5(c) | `04_css_sweeps.py --half test` |
| `sweeps/mixed/sweep_cal_mixed_<corr>_c<n>r<m>_css.csv` | CSS on mixed-task calibration groups of n classification and m retrieval users, per task | mixed-task profiles (Sections III-A, V-B) | `05_mixed_task_sweeps.py --sweep` |
| `sweeps/mixed/sweep_cal_mixed_<corr>_c<n>r<m>_alluser.csv` | all-user sharing on the same groups | pooled with CSS at δ = 0 in the fits | comparison scheme |
| `sweeps/partition_cal.csv` | partition schemes at K = 4, medium correlation, calibration half: normalized channel uses `cu`, task performance at 10 dB, 0 dB, and noiseless | Figs. 4(a), (b) | CSS rows: `04_css_sweeps.py --partition-points`; other rows: comparison schemes |
| `sweeps/adoption_check_test_<dataset>.csv` | users at δ_k under the broadcast stream of level δ0 > δ_k versus all users at δ_k (held-out half) | Section V-B (176 evaluations) | `04_css_sweeps.py --adoption-check` |
| `sweeps/unequal_snr_test_<dataset>.csv` | CSS with unequal broadcast and private SNRs (held-out half) | Section V-B, eq. (19) | `04_css_sweeps.py --unequal-snr` |
| `calib/tau0_<dataset>.csv` | consensus tolerance τ0 per (correlation, K, δ) and the matched adoption ratio | Section III-A | `04_css_sweeps.py --half cal` |
| `calib/adoption_tolerance_<dataset>.csv` | adoption tolerance τ_k per (δ0, δ_k) and the matched adoption ratio | Section III-A | `04_css_sweeps.py --adoption-tolerances` |
| `calib/adoption_tolerance_mixed_medium_c2r2.csv` | τ0(δ0) and τ_k(δ0, δ_k) per task, mixed-task groups (2, 2), medium correlation | Section III-A; inputs of `09` and `10` | `05_mixed_task_sweeps.py --adoption-tolerances` |
| `fit_params.json`, `fit_params.csv` | Gompertz parameters a, b, c, R², RMSE, g_ref (`noiseless`), ζ per (partition, task, K, correlation, δ), single-task groups | Fig. 5(a), (b), (d); Table I; Section V-B | `06_fit_task_performance.py` |
| `fit_params_mixed.json`, `fit_params_mixed.csv` | the same per composition of mixed-task groups | profiles of the allocation; Section V-B | `06_fit_task_performance.py` |
| `table_fit_params.tex` | Table I | Table I | `06_fit_task_performance.py` |
| `model_check.csv`, `model_check_summary.csv` | predicted minus measured SNR threshold on the held-out half per setting and ρ, and the measured performance at the predicted threshold; Gompertz rows and logistic rows (comparison) | Fig. 5(c); Section V-B | Gompertz rows: `06_fit_task_performance.py`; logistic rows: comparison |
| `unequal_snr_check_test.csv`, `.json` | measured performance minus the fit at the smaller phase SNR | Section V-B (335 of 336 points) | `06_fit_task_performance.py` |
| `allocation/per_realization_<sweep>.csv.gz` | proposed system per channel realization (broadcast SNRs `snr_db_u<k>`, latency, adoption ratios, broadcast level, normalized channel uses, regime, T_LB, ε_PD, users at their largest admissible adoption ratio), latencies of the three baselines, and the reductions; sweeps `ptot` (P_tot = 10 to 40 dBm), `K` (2 to 8), `rho` (0.8 to 0.95), `retrieval` (fraction of retrieval users at K = 8) | Figs. 3, 6, 7, 8(a), (b); Table II | proposed columns: `07_allocate.py`; baseline latencies: comparison schemes |
| `allocation/summary_<sweep>.csv` | one row per setting: mean and median reductions, mean channel uses, mean adoption ratios, share rates, regime fractions | Figs. 6, 7, 8(a), (b); Table II; Sections V-C, V-D | `07_allocate.py` (baseline columns: comparison schemes) |
| `allocation/cdf_20dBm.csv` | empirical distribution of the reductions at 20 dBm | Fig. 6(b) | `07_allocate.py` |
| `allocation/example_K8.json` | allocation example, K = 8, 20 dBm | Fig. 8(c) | `07_allocate.py --example` |
| `algorithms.csv`, `algorithms_summary.csv` | 2,100 instances (K = 2 to 8, 15, 20, 25 dBm): latency, run time, and gap of Algorithm 1 and of the comparison methods, T_LB, ε_PD, reference | Fig. 9(a); Section V-E | Algorithm 1 columns: `08_algorithm_check.py`; other methods: comparison |
| `algorithms_platform.json` | CPU, software versions, and thread settings of the run-time measurement | Section V-A | `08_algorithm_check.py` |
| `closed_loop.csv` | 1,400 held-out operating points: allocation, phase SNRs, g_th, measured performance, margin | Fig. 9(b); Section V-E | `09_closed_loop.py` |
| `signaling/code_length.csv` | signaling code length N_c(δ0) in bits per request group | Table II (last two rows) | `10_signaling.py --code-length` |
| `signaling/summary_rc<R_c>.csv`, `per_realization_rc<R_c>.csv.gz` | proposed system re-optimized with ζ̃(δ0) for R_c = 4 and 6, reductions relative to the baselines with the same charge | Table II (last two rows) | proposed columns: `10_signaling.py --rc`; baseline latencies: comparison schemes |

Column `half` is `cal` (calibration half) or `test` (held-out half); `lm` is the CLIP model; `corr` is the correlation level of the request groups; `cu` and `*_cu*` are normalized channel uses L_tot/(KL); `proposed_regime` takes the values `bandwidth-limited`, `power-limited`, and `jointly limited` of Proposition 1; `proposed_eps_pd` is ε_PD = T_UB/T_LB − 1 of eq. (38), counted as zero below 1e-6.

## Names in the experiment code of the paper and in this release

| Experiment code of the paper | This release |
|---|---|
| partition `subset` | `CSS` |
| partition `mdma` | `All-user sharing` |
| partition comparison `CSS-norefine`, `Pairwise`, `All-user`, `Random` | `No refinement`, `Pair-wise sharing`, `All-user sharing`, `Random sharing` |
| scheme `Proposed`, `CSS-uniform`, `MDMA`, `Unicast` (column prefixes and `baseline` values) | `proposed`, `common_ratio`, `all_user`, `unicast` |
| `alluser`, `common` (signaling files) | `all_user`, `common_ratio` |
| case `A`, `B`, `C`; columns `case_*` | regime `bandwidth-limited`, `power-limited`, `jointly limited`; columns `regime_*` |
| `users_at_max_admissible_case_A/B/C` | `users_at_max_admissible_bandwidth_limited/power_limited/jointly_limited` |
| `beta`, `beta0`, `beta_test` | `zeta`, `zeta0`, `zeta_test` (broadcast ratio ζ) |
| `tau` | `tau0` (consensus tolerance τ0) |
| `thr` | `tau_k` (adoption tolerance τ_k) |
| `personal`, `uniform`, `delta_k_measured_personal`, `delta_k_measured_uniform` (adoption check) | `metric_at_level`, `metric_all_at_delta_k`, `delta_k_measured_at_level`, `delta_k_measured_all` |
| `Proposed_lower_bound`, `Proposed_gap_to_bound`, `gap_to_bound`, `gap_max` | `proposed_t_lb`, `proposed_eps_pd`, `eps_pd`, `eps_pd_max` |
| `lat_<scheme>` | `<scheme>_latency` |
| `share_rate` (signaling files) | `proposed_share_rate` |
| `rc`, `b_css` | `r_c`, `n_c` (N_c(δ0)) |
| algorithm columns `dual`, `bound`, `uniform`, `random` (and `t_*`, `*_gap`, `*_exact`, `*_ms`) | `algorithm1`, `t_lb`, `common_ratio`, `random_search` |
| `dual_gap_to_bound`, `cert_gap_max` | `algorithm1_eps_pd`, `algorithm1_eps_pd_max` |
