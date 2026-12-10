# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Prints every result number of the paper from the shipped results.

    python scripts/11_paper_numbers.py [--root DIR]
Reads paper_results/ (or DIR with the same layout) and prints the numbers of the abstract, the introduction, Sections
III-V, Tables I and II, and the conclusion, each with the file it comes from, followed by the simulation settings.
Latency reductions are means (or medians where stated) over all channel realizations of the per-realization
reduction 1 - T / T_b. The reductions relative to all-user sharing and Common ratio are reported separately and are
never added.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from musc.paths import PAPER_RESULTS  # noqa: E402
from musc.system import MixedProfileTable, adoption_ratio_grid, user_tasks  # noqa: E402
from musc.utils import configs  # noqa: E402

BASE = {"unicast": "unicast", "all_user": "all-user sharing", "common_ratio": "Common ratio"}
FIG3_ADOPTION_RATIOS = (0.7, 0.7, 0.5, 0.0)          # adoption ratios of the realization shown in Fig. 3
FIG3_REALIZATION = 83                                 # channel realization shown in Fig. 3 (default setting, 20 dBm)


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"


class Printer:
    @staticmethod
    def head(title):
        print(f"\n== {title} ==")

    @staticmethod
    def say(text, src):
        print(f"- {text}  [{src}]")


def read(root, name):
    p = root / name
    if p.suffix == ".json":
        return json.loads(p.read_text())
    if p.suffix == ".gz":
        with gzip.open(p, "rt") as f:
            return pd.read_csv(f, float_precision="round_trip")
    return pd.read_csv(p, float_precision="round_trip")


def interp_at(d, x, xcol="cu", ycol="metric"):
    d = d.sort_values(xcol)
    return float(np.interp(x, d[xcol], d[ycol]))


def at(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= np.isclose(df[k], v) if isinstance(v, float) else (df[k] == v).values
    out = df[m]
    assert len(out) == 1, (kw, len(out))
    return out.iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="results directory with the layout of paper_results/")
    args = ap.parse_args()
    root = Path(args.root) if args.root else PAPER_RESULTS
    cfg, css = configs()
    s = cfg["sim"]
    P = Printer()

    fits = pd.DataFrame(read(root, "fit_params.json"))
    mfits = pd.DataFrame(read(root, "fit_params_mixed.json"))
    ptot = read(root, "allocation/summary_ptot.csv")
    sK = read(root, "allocation/summary_K.csv")
    srho = read(root, "allocation/summary_rho.csv")
    sret = read(root, "allocation/summary_retrieval.csv")
    alg = read(root, "algorithms.csv")
    algs = read(root, "algorithms_summary.csv")
    cl = read(root, "closed_loop.csv")
    rc = {r: read(root, f"signaling/summary_rc{r}.csv") for r in (4, 6)}
    p20, p40 = at(ptot, p_tot_dbm=20.0), at(ptot, p_tot_dbm=40.0)
    k8 = at(sK, K=8)
    small = alg[alg.K <= css["algorithm_check"]["k_exhaustive"]]
    n_match = int((small.algorithm1_gap < 1e-9).sum())

    def reds(row):
        return ", ".join(f"{BASE[b]} {pct(row[f'red_vs_{b}_mean'])}" for b in BASE)

    # ---------------------------------------------------------------- abstract, contributions, conclusion
    P.head("Abstract, contributions, and conclusion")
    for name, row in (("K = 4", p20), ("K = 8", k8)):
        v = {b: row[f"red_vs_{b}_mean"] for b in BASE}
        P.say(f"20 dBm, {name}: mean latency reduction {reds(row)}; range {pct(min(v.values()))} to {pct(max(v.values()))}",
              "allocation/summary_ptot.csv" if name == "K = 4" else "allocation/summary_K.csv")
    P.say(f"Algorithm 1 matches exhaustive search in {n_match:,} of {len(small):,} instances with K <= "
          f"{css['algorithm_check']['k_exhaustive']}", "algorithms.csv")
    P.say(f"held-out operating points meeting the requirement: {int((cl.margin >= 0).sum()):,} of {len(cl):,}",
          "closed_loop.csv")

    # ---------------------------------------------------------------- introduction
    P.head("Introduction")
    a = read(root, "sweeps/sweep_cal_imagenet_css.csv")
    b = read(root, "sweeps/sweep_cal_coco_css.csv")
    ba = read(root, "sweeps/sweep_cal_imagenet_alluser.csv")
    bb = read(root, "sweeps/sweep_cal_coco_alluser.csv")
    hi = a[(a.K == 4) & (a["corr"] == "high") & np.isclose(a.snr_db, 10)].set_index("delta").metric_mean
    P.say(f"high correlation, K = 4, 10 dB, classification: CSS at delta = 0.6 {pct(hi.loc[0.6])}, without sharing "
          f"{pct(hi.loc[0.0])}", "sweeps/sweep_cal_imagenet_css.csv")
    med_r = b[(b.K == 4) & (b["corr"] == "medium") & np.isclose(b.snr_db, 10)].set_index("delta").metric_mean
    med_ra = bb[(bb.K == 4) & (bb["corr"] == "medium") & np.isclose(bb.snr_db, 10)].set_index("delta").metric_mean
    P.say(f"medium correlation, K = 4, 10 dB, retrieval Recall@1: without sharing {pct(med_r.loc[0.0])}, all-user "
          f"sharing of half of the positions {pct(med_ra.loc[0.5])}", "sweeps/sweep_cal_coco_{css,alluser}.csv")
    P.say(f"common adoption ratio (Common ratio), default setting, 20 dBm: no content shared in "
          f"{pct(1 - p20['common_ratio_share_rate'])} of the realizations", "allocation/summary_ptot.csv")
    z = fits[(fits.partition == "CSS") & (fits.task == "cls") & (fits.K == 4) & (fits["corr"] == "medium")]
    z = z.set_index("delta").zeta
    P.say(f"four classification users at delta = 0.5 (medium): broadcast stream covers {pct(z.loc[0.5])} of the positions",
          "fit_params.json")
    P.say(f"with four users at 20 dBm: {reds(p20)}; with eight users: {reds(k8)}",
          "allocation/summary_ptot.csv, allocation/summary_K.csv")

    # ---------------------------------------------------------------- Section III-A (calibration)
    P.head("Section III-A (calibration)")
    devs = []
    for ds in ("imagenet", "coco"):
        t = read(root, f"calib/tau0_{ds}.csv")
        t = t[t.delta > 0]
        devs.append((f"tau_0, {ds}", float((t.delta_measured - t.delta).abs().max()), len(t), f"calib/tau0_{ds}.csv"))
        t = read(root, f"calib/adoption_tolerance_{ds}.csv")
        devs.append((f"tau_k, {ds}", float((t.delta_measured - t.delta).abs().max()), len(t),
                     f"calib/adoption_tolerance_{ds}.csv"))
    t = read(root, "calib/adoption_tolerance_mixed_medium_c2r2.csv")
    devs.append(("tau_k, mixed-task (2, 2), medium", float((t.delta_measured - t.delta).abs().max()), len(t),
                 "calib/adoption_tolerance_mixed_medium_c2r2.csv"))
    mx = pd.concat([read(root, f"sweeps/mixed/{p.name}") for p in sorted((root / "sweeps" / "mixed").glob("*_css.csv"))])
    mx = mx[(mx.delta > 0) & np.isinf(mx.snr_db)]                  # one row per (composition, task, adoption ratio)
    devs.append(("tau_0 and tau_k, mixed-task sweeps (per task)", float((mx.delta_measured - mx.delta).abs().max()),
                 len(mx), "sweeps/mixed/*_css.csv"))
    for name, d, n, src in devs:
        P.say(f"{name}: max |matched fraction - target| = {d:.2e} over {n} settings", src)
    P.say(f"all calibration settings: matched fractions deviate from their targets by at most "
          f"{max(d for _, d, _, _ in devs):.2e}", "calib/, sweeps/mixed/")

    # ---------------------------------------------------------------- Section IV (Fig. 3)
    P.head("Section IV (Fig. 3: adoption ratio selection in one realization)")
    per = read(root, "allocation/per_realization_ptot.csv.gz")
    per = per[np.isclose(per.p_tot_dbm, s["p_tot_dbm"])].reset_index(drop=True)
    ft = MixedProfileTable(read(root, "fit_params.json"), read(root, "fit_params_mixed.json"))
    lm, K, corr = s["default_lm"], s["K"], s["default_corr"]
    tasks = user_tasks(K, s["retrieval_fraction"])
    phis = adoption_ratio_grid(ft, lm, K, corr, s)
    lev = np.arange(len(phis))
    TH = ft.table(lm, tasks, K, corr, s["rho"] * ft.g_ref(lm, tasks, K, corr) + s["fit_margin"], phis)   # (n, K) dB
    snr = per[[f"snr_db_u{k}" for k in range(K)]].values                                         # broadcast SNRs (dB)
    idx = np.abs(per[[f"proposed_delta_u{k}" for k in range(K)]].values[..., None] - phis).argmin(-1)
    target = np.array([int(np.argmin(np.abs(phis - x))) for x in FIG3_ADOPTION_RATIOS])
    j0 = target.max()

    def top_admissible(m):
        """Largest admissible adoption ratio index of every user at the broadcast level phis[j0] (constraint (24))."""
        adm = np.isfinite(TH) & ((phis[:, None] == 0) | (snr[m][None, :] >= TH)) & (lev[:, None] <= j0)
        return np.where(adm, lev[:, None], -1).max(0)

    # Fig. 3 shows one of the jointly limited realizations that select these adoption ratios with a user below its
    # largest admissible ratio
    match = np.flatnonzero((idx == target).all(1))
    cand = [x for x in match if per.proposed_regime[x] == "jointly limited" and (idx[x] < top_admissible(x)).any()]
    m = int(np.flatnonzero(per.n.values == FIG3_REALIZATION)[0])
    assert m in cand, "the realization of Fig. 3 must select FIG3_ADOPTION_RATIOS in the jointly limited regime"
    r, top = per.loc[m], top_admissible(m)
    P.say(f"realization {int(r.n)} at {s['p_tot_dbm']:g} dBm ({r.proposed_regime}; {len(cand)} of the {len(match)} "
          f"realizations that select {FIG3_ADOPTION_RATIOS} are jointly limited with a user below its largest "
          f"admissible ratio): retrieval user 3 selects {phis[idx[m, 2]]:g}, below its largest admissible adoption "
          f"ratio {phis[top[2]]:g}; user 4 has broadcast SNR {r.snr_db_u3:.1f} dB and adoption ratio {phis[idx[m, 3]]:g}",
          "allocation/per_realization_ptot.csv.gz, fit_params*.json")

    # ---------------------------------------------------------------- Section V-A
    P.head("Section V-A (settings that are results)")
    m22 = mfits[(mfits.partition == "CSS") & (mfits.n_cls == 2) & (mfits.n_ret == 2) & (mfits["corr"] == "medium")
                & (mfits.delta == 0)].set_index("task").noiseless
    P.say(f"g_ref of the default setting: classification {pct(m22.loc['cls'])}, retrieval {pct(m22.loc['ret'])}",
          "fit_params_mixed.json")
    plat = read(root, "algorithms_platform.json")
    P.say(f"run times measured on one thread of {plat['start']['cpu_model']}", "algorithms_platform.json")

    # ---------------------------------------------------------------- Section V-B
    P.head("Section V-B (symbol partition and task performance function)")
    pb = read(root, "sweeps/partition_cal.csv")
    d10 = pb[np.isclose(pb.snr_db, 10.0)]
    for t, g in d10.groupby("task"):
        vals = {part: interp_at(gp, 0.6) for part, gp in g.groupby("partition") if gp.cu.min() <= 0.6}
        P.say(f"{t}, 10 dB, 60% of the unicast channel uses: " + ", ".join(f"{k} {pct(v)}" for k, v in vals.items()),
              "sweeps/partition_cal.csv")
    for ds, t, x, y in (("imagenet", "cls", a, ba), ("coco", "ret", b, bb)):
        for corr in ("high", "medium"):
            c = x[(x.K == 4) & (x["corr"] == corr) & np.isclose(x.snr_db, 10)].set_index("delta").metric_mean
            u = y[(y.K == 4) & (y["corr"] == corr) & np.isclose(y.snr_db, 10)].set_index("delta").metric_mean
            P.say(f"{t}, {corr}, K = 4, 10 dB: CSS " + ", ".join(f"{d:g}: {pct(c.loc[d])}" for d in (0.0, 0.4, 0.5, 0.6, 0.7))
                  + "; all-user sharing " + ", ".join(f"{d:g}: {pct(u.loc[d])}" for d in (0.5, 0.7))
                  + f"; retained at delta = 0.7: CSS {pct(c.loc[0.7] / c.loc[0.0])}, all-user sharing "
                  f"{pct(u.loc[0.7] / u.loc[0.0])}", f"sweeps/sweep_cal_{ds}_{{css,alluser}}.csv")
    P.say(f"Gompertz fits: R^2 from {min(fits.r2.min(), mfits.r2.min()):.4f} to {max(fits.r2.max(), mfits.r2.max()):.4f} "
          f"across {len(fits)} single-task and {len(mfits)} mixed-task settings "
          f"(single-task {fits.r2.min():.4f}-{fits.r2.max():.4f}, mixed-task {mfits.r2.min():.4f}-{mfits.r2.max():.4f})",
          "fit_params.json, fit_params_mixed.json")
    ms = read(root, "model_check_summary.csv")
    g9 = ms[(ms.scope == "rho_0.9") & (ms.task == "both")].set_index("model")
    P.say(f"held-out settings at rho = 0.9: Gompertz thresholds {g9.loc['gompertz', 'err_mean_db']:.2f} dB above the "
          f"measured ones on average, requirement met in {pct(g9.loc['gompertz', 'pass_rate_at_pred'])}; logistic "
          f"{pct(g9.loc['logistic', 'pass_rate_at_pred'])}", "model_check_summary.csv")
    mc = read(root, "model_check.csv")
    mc = mc[np.isclose(mc.rho, s["rho"]) & (mc.K == s["K"]) & (mc["corr"] == s["default_corr"])]
    for task in ("cls", "ret"):
        e = {m: mc[(mc.task == task) & (mc.model == m)].set_index("delta").err_db for m in ("gompertz", "logistic")}
        lg, gz = e["logistic"].dropna(), e["gompertz"].dropna()
        both = lg.index.intersection(gz.index)
        P.say(f"Fig. 5(c), {task}: logistic threshold below the measured one at all {len(lg)} plotted adoption ratios: "
              f"{bool((lg < 0).all())}; Gompertz above logistic at all {len(both)} shared ones: "
              f"{bool((gz[both] > lg[both]).all())}", "model_check.csv")
    eff = read(root, "unequal_snr_check_test.json")
    P.say(f"unequal phase SNRs: within Delta g of the fit at the smaller phase SNR at {eff['n_within_fit_margin']} of "
          f"{eff['n_points']} points", "unequal_snr_check_test.json")
    chk = pd.concat([read(root, f"sweeps/adoption_check_test_{ds}.csv") for ds in ("imagenet", "coco")])
    P.say(f"adoption check: {len(chk)} evaluations (delta_max {chk.delta0.min():g} to {chk.delta0.max():g}), largest "
          f"|difference| {100 * chk['diff'].abs().max():.2f}%", "sweeps/adoption_check_test_*.csv")
    saving = {K: K * 0.5 - z_K for K, z_K in ((Kx, fits[(fits.partition == "CSS") & (fits.task == "cls")
                                                         & (fits.K == Kx) & (fits["corr"] == "medium")
                                                         & np.isclose(fits.delta, 0.5)].zeta.iloc[0]) for Kx in (2, 4, 8))}
    P.say("saving (K delta - zeta) L at delta = 0.5 (classification groups): "
          + ", ".join(f"K = {k}: {v:.2f}L" for k, v in saving.items()), "fit_params.json")
    tab = fits[(fits.partition == "CSS") & (fits.K == 4) & (fits["corr"] == "medium")]
    for task in ("cls", "ret"):
        rows = [tab[(tab.task == task) & np.isclose(tab.delta, d)].iloc[0] for d in (0.0, 0.4, 0.8)]
        P.say(f"Table I, {task}: " + "; ".join(f"delta = {d:.1f}: a = {r.a:.3f}, b = {r.b:.2f} dB, c = {r.c:.3f}"
                                               for d, r in zip((0.0, 0.4, 0.8), rows))
              + f"; c from {rows[0].c:.3f} to {rows[2].c:.3f}, b rises by {rows[2].b - rows[0].b:.1f} dB", "fit_params.json")

    # ---------------------------------------------------------------- Section V-C
    P.head("Section V-C (payload latency)")
    P.say(f"40 dBm: {reds(p40)}", "allocation/summary_ptot.csv")
    j = ptot.red_vs_common_ratio_mean.idxmax()
    P.say(f"reduction relative to Common ratio peaks at {pct(ptot.red_vs_common_ratio_mean[j])} at "
          f"{ptot.p_tot_dbm[j]:g} dBm", "allocation/summary_ptot.csv")
    P.say("20 dBm, median reduction: " + ", ".join(f"{BASE[b]} {pct(p20[f'red_vs_{b}_median'])}" for b in BASE),
          "allocation/summary_ptot.csv")
    P.say(f"40 dBm, mean normalized channel uses: proposed {p40.proposed_cu_mean:.3f}, all-user sharing "
          f"{p40.all_user_cu_mean:.3f}, Common ratio {p40.common_ratio_cu_mean:.3f}, unicast {p40.unicast_cu_mean:.3f}",
          "allocation/summary_ptot.csv")
    P.say(f"K = 8: {reds(k8)}", "allocation/summary_K.csv")
    up = srho[srho.rho <= 0.9 + 1e-9]
    P.say(f"rho <= 0.9: all-user sharing {pct(up.red_vs_all_user_mean.min())} to {pct(up.red_vs_all_user_mean.max())}, "
          f"Common ratio {pct(up.red_vs_common_ratio_mean.min())} to {pct(up.red_vs_common_ratio_mean.max())}",
          "allocation/summary_rho.csv")
    for rho in (0.8, 0.95):
        P.say(f"rho = {rho:g}: {reds(at(srho, rho=rho))}", "allocation/summary_rho.csv")
    for frac, name in ((0.0, "classification users only"), (0.125, "one retrieval user"), (1.0, "retrieval users only")):
        P.say(f"K = 8, {name}: Common ratio {pct(at(sret, retrieval_fraction=frac)['red_vs_common_ratio_mean'])}",
              "allocation/summary_retrieval.csv")
    j = sret.red_vs_common_ratio_mean.idxmax()
    P.say(f"peak relative to Common ratio at retrieval fraction {sret.retrieval_fraction[j]:g}", "allocation/summary_retrieval.csv")
    P.say(f"Table II, default (K = 4, 20 dBm, rho = 0.9): {reds(p20)}", "allocation/summary_ptot.csv")
    P.say(f"Table II, P_tot = 40 dBm: {reds(p40)}", "allocation/summary_ptot.csv")
    P.say(f"Table II, K = 8: {reds(k8)}", "allocation/summary_K.csv")
    for rho in (0.8, 0.95):
        P.say(f"Table II, rho = {rho:g}: {reds(at(srho, rho=rho))}", "allocation/summary_rho.csv")
    for r_c, t in rc.items():
        row = at(t, p_tot_dbm=20.0)
        P.say(f"Table II, R_c = {r_c} (signaling charged): unicast {pct(row.red_vs_unicast_mean)}, all-user sharing "
              f"{pct(row.red_vs_all_user_mean, 2)}, Common ratio {pct(row.red_vs_common_ratio_mean)}",
              f"signaling/summary_rc{r_c}.csv")

    # ---------------------------------------------------------------- Section V-D
    P.head("Section V-D (adoption ratios and resource regimes)")
    P.say(f"40 dBm, mean adoption ratio: proposed classification {p40.proposed_delta_cls_mean:.3f}, retrieval "
          f"{p40.proposed_delta_ret_mean:.3f}; all-user sharing classification {p40.all_user_delta_cls_mean:.3f}, retrieval "
          f"{p40.all_user_delta_ret_mean:.3f}", "allocation/summary_ptot.csv")
    P.say(f"20 dBm, some user adopts broadcast symbols: proposed {pct(p20.proposed_share_rate)}, Common ratio "
          f"{pct(p20.common_ratio_share_rate)}", "allocation/summary_ptot.csv")
    P.say(f"20 dBm, bandwidth-limited realizations: fraction of users at their largest admissible adoption ratio "
          f"{pct(p20.users_at_max_admissible_bandwidth_limited)}", "allocation/summary_ptot.csv")
    P.say(f"K = 8, classification adoption ratio of the proposed system versus the retrieval fraction: "
          + ", ".join(f"{f:g}: {v:.3f}" for f, v in zip(sret.retrieval_fraction, sret.proposed_delta_cls_mean)),
          "allocation/summary_retrieval.csv")
    ex = read(root, "allocation/example_K8.json")
    weak = int(np.argmin(ex["snr_bc_db"]))
    pw = np.asarray(ex["p_mw"]) / (10 ** (ex["p_tot_dbm"] / 10))
    others = [d for k, d in enumerate(ex["deltas"]) if k != weak]
    P.say(f"allocation example (K = {len(ex['deltas'])}, {ex['p_tot_dbm']:g} dBm, {ex['regime']}): weakest user adoption "
          f"ratio {ex['deltas'][weak]:g}, power share {pw[weak]:.3f}; other users {min(others):g} to {max(others):g}",
          "allocation/example_K8.json")
    P.say(f"20 dBm regimes: bandwidth-limited {pct(p20.regime_bandwidth_limited)}, power-limited "
          f"{pct(p20.regime_power_limited)}, jointly limited {pct(p20.regime_jointly_limited)}", "allocation/summary_ptot.csv")

    # ---------------------------------------------------------------- Section V-E
    P.head("Section V-E (optimality and held-out validation)")
    a8 = algs.set_index("K")
    P.say(f"instances per K: {sorted(set(a8.n.astype(int)))}", "algorithms_summary.csv")
    P.say(f"K = 8 mean optimality gap: Algorithm 1 {pct(a8.loc[8, 'algorithm1_gap_mean'], 4)}, GA "
          f"{pct(a8.loc[8, 'ga_gap_mean'], 3)}, random search {pct(a8.loc[8, 'random_search_gap_mean'], 2)}, greedy search "
          f"{pct(a8.loc[8, 'greedy_gap_mean'], 2)}, Common ratio {pct(a8.loc[8, 'common_ratio_gap_mean'], 2)}",
          "algorithms_summary.csv")
    P.say(f"Algorithm 1 matches exhaustive search in {n_match:,} of {len(small):,} realizations with K <= 6",
          "algorithms.csv")
    P.say(f"primal-dual gap zero (< 1e-6) in at least {pct(a8.algorithm1_certified.min())} of the realizations for each K; "
          f"largest gap {pct(a8.algorithm1_eps_pd_max.max(), 2)}", "algorithms_summary.csv")
    P.say(f"mean run time: Algorithm 1 at most {a8.t_algorithm1_ms.max():.1f} ms, GA up to {a8.t_ga_ms.max():,.0f} ms, "
          f"exhaustive search {a8.loc[6, 't_exhaustive_ms']:.1f} ms at K = 6", "algorithms_summary.csv")
    P.say(f"held-out closed loop: {len(cl):,} operating points ({cl.user.nunique()} users, {cl.n.nunique()} realizations, "
          f"{cl.p_tot_dbm.nunique()} powers), met {int((cl.margin >= 0).sum()):,}, minimum margin {pct(cl.margin.min(), 2)}",
          "closed_loop.csv")

    # ---------------------------------------------------------------- settings
    P.head("Settings (configs/default.yaml, configs/css.yaml)")
    print(f"- CLIP ViT-L/14, L = {cfg['jscc']['L']} symbols, JSCC hidden layers {cfg['jscc']['hidden']}, training SNR "
          f"{cfg['jscc']['snr_lo']:g} to {cfg['jscc']['snr_hi']:g} dB; measured SNR {cfg['eval']['snr_db']['start']} to "
          f"{cfg['eval']['snr_db']['stop']} dB; cluster sizes {css['groups']['cluster_size']}")
    print(f"- K = {s['K']}, B = {s['bandwidth_hz'] / 1e6:g} MHz, N0 = {s['n0_dbm_hz']:g} dBm/Hz, P_tot = {s['p_tot_dbm']:g} "
          f"dBm, distances {s['d_min_m']}-{s['d_max_m']} m, path loss {s['pathloss_db']['a']} + {s['pathloss_db']['b']} "
          f"log10(d), rho = {s['rho']}, Delta g = {s['fit_margin']}, {s['n_channel']:,} realizations, Phi up to "
          f"{s['adoption_ratio_max']}")


if __name__ == "__main__":
    main()
