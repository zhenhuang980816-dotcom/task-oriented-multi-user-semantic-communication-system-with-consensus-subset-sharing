# Task-Oriented Multi-User Semantic Communication System With Consensus Subset Sharing
# Author: Huang Zhen
# Last modified: 2026-12-10
"""Gompertz task performance functions of eq. (20) and their validation on the held-out half (Sections III-A, V-B).

    python scripts/06_fit_task_performance.py [--sweeps-from DIR] [--skip-check]
1) Fits on the calibration half: one Gompertz function per (partition, task, K, correlation, delta) of the single-task
   sweeps (324 settings) and per (partition, task, K, correlation, composition, delta) of the mixed-task sweeps
   (540 settings), by minimizing eq. (21) over the measured SNR interval. The point delta = 0 (no sharing) is the
   same scheme for both partitions, so its fit pools the runs of both. The partition CSS is measured by
   scripts/04_css_sweeps.py and scripts/05_mixed_task_sweeps.py; the sweeps of the all-user sharing baseline are read
   from paper_results/ (results only).
   -> fit_params.csv / .json, fit_params_mixed.csv / .json, table_fit_params.tex (Table I)
2) SNR threshold check on the held-out half (Fig. 5(c)): for every held-out setting and requirement ratio rho, the
   threshold of eq. (22) of the calibration fit (as stored in fit_params.csv) at the design target g~ = rho g_ref +
   Delta g is compared with the threshold read from the measured held-out curve (first crossing of g~, linear
   interpolation on the 1 dB grid), and the measured performance at the predicted threshold with g_th = rho g_ref.
   -> model_check.csv (one row per setting and rho), model_check_summary.csv
3) Unequal phase SNRs on the held-out half: measured performance versus the fit at the smaller phase SNR (eq. (19))
   -> unequal_snr_check_test.csv / .json
--sweeps-from DIR reads the CSS sweeps from DIR/sweeps (default: the results root; paper_results for a replay).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from musc.fit import fit_perf, perf, snr_threshold_db  # noqa: E402
from musc.paths import LM, PAPER_RESULTS, RESULTS_ROOT, out_dir  # noqa: E402
from musc.utils import configs, write_json  # noqa: E402

KEY = ["partition", "lm", "task", "K", "corr", "delta"]
MIXED_KEY = ["partition", "lm", "task", "K", "corr", "n_cls", "n_ret", "delta"]


# ------------------------------------------------------------------------------------------------------------
# fits on the calibration half
# ------------------------------------------------------------------------------------------------------------
def fit_single(df):
    """Fits of the single-task sweeps (rows of both partitions; delta = 0 pooled over the partitions)."""
    recs = []
    for key, d in df.groupby(KEY):
        if key[-1] == 0:                     # delta = 0 (no sharing) is the same scheme for every partition:
            s = dict(zip(KEY[1:-1], key[1:-1]))   # pool the runs so that all partitions share one fit
            d = df[(df["delta"] == 0) & np.logical_and.reduce([df[k] == v for k, v in s.items()])]
        clean = d[np.isinf(d["snr_db"])]
        d = d[np.isfinite(d["snr_db"])].sort_values("snr_db")
        p = fit_perf(d["snr_db"].values, d["metric_mean"].values)
        p.update(dict(zip(KEY, key)))
        p["noiseless"] = float(clean["metric_mean"].mean()) if len(clean) else float("nan")
        for col in ("zeta", "delta_measured"):                                       # sharing statistics
            p[col] = float(d[col].dropna().iloc[0]) if col in d and d[col].notna().any() else float(key[-1])
        p["snr_lo"], p["snr_hi"] = float(d["snr_db"].min()), float(d["snr_db"].max())
        recs.append(p)
    return pd.DataFrame(recs)


def fit_mixed(df):
    """Fits of the mixed-task sweeps (delta = 0 pooled over the partitions)."""
    recs = []
    for k, d in df.groupby(MIXED_KEY):
        if k[-1] == 0:                                     # delta = 0 is unicast for both partitions: pool
            s = dict(zip(MIXED_KEY[1:-1], k[1:-1]))
            d = df[(df.delta == 0) & np.logical_and.reduce([df[c] == v for c, v in s.items()])]
        clean = d[np.isinf(d.snr_db)]
        fin = d[np.isfinite(d.snr_db)].sort_values("snr_db")
        p = fit_perf(fin.snr_db.values, fin.metric_mean.values)
        p.update(dict(zip(MIXED_KEY, [x.item() if hasattr(x, "item") else x for x in k])))
        p["noiseless"] = float(clean.metric_mean.mean())
        p["zeta"] = float(d[d.partition == k[0]].zeta.iloc[0]) if k[-1] > 0 else 0.0
        p["delta_measured"] = float(d[d.partition == k[0]].delta_measured.iloc[0])
        p["snr_lo"], p["snr_hi"] = float(fin.snr_db.min()), float(fin.snr_db.max())
        recs.append(p)
    return pd.DataFrame(recs)


def write_table(fits, path, K=4, corr="medium", deltas=(0.0, 0.4, 0.8)):
    """Table I: Gompertz parameters of CSS at K = 4 and medium correlation."""
    sub = fits[(fits.partition == "CSS") & (fits.lm == LM) & (fits.K == K) & (fits["corr"] == corr)]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule", r"Task & $\delta$ & $a$ & $b$ (dB) & $c$ \\", r"\midrule"]
    for t, (task, name) in enumerate((("cls", "Classification"), ("ret", "Retrieval"))):
        for i, d in enumerate(deltas):
            r = sub[(sub.task == task) & np.isclose(sub.delta, d)].iloc[0]
            head = rf"\multirow{{{len(deltas)}}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(f"{head} & {d:.1f} & {r.a:.3f} & ${r.b:.2f}$ & {r.c:.3f} \\\\")
        if t == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def fit_all(sweeps_root):
    sweeps_root, base = Path(sweeps_root) / "sweeps", PAPER_RESULTS / "sweeps"
    files = [sweeps_root / f"sweep_cal_{ds}_css.csv" for ds in ("coco", "imagenet")] + \
        [base / f"sweep_cal_{ds}_alluser.csv" for ds in ("coco", "imagenet")]
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    fits = fit_single(df)
    fits.to_csv(RESULTS_ROOT / "fit_params.csv", index=False)
    write_json(fits.to_dict("records"), RESULTS_ROOT / "fit_params.json")
    print(f"[gompertz] {len(fits)} single-task fits: R2 min {fits.r2.min():.4f} median {fits.r2.median():.4f} "
          f"max {fits.r2.max():.4f}; RMSE max {fits.rmse.max():.4f}", flush=True)
    write_table(fits, RESULTS_ROOT / "table_fit_params.tex")

    files = sorted(list((sweeps_root / "mixed").glob("sweep_cal_mixed_*_css.csv")) +
                   list((base / "mixed").glob("sweep_cal_mixed_*_alluser.csv")), key=lambda p: p.name)
    mixed = fit_mixed(pd.concat([pd.read_csv(p) for p in files], ignore_index=True))
    mixed.to_csv(RESULTS_ROOT / "fit_params_mixed.csv", index=False)
    write_json(mixed.to_dict("records"), RESULTS_ROOT / "fit_params_mixed.json")
    print(f"[gompertz] {len(mixed)} mixed-task fits: R2 min {mixed.r2.min():.4f} median {mixed.r2.median():.4f}; "
          f"RMSE max {mixed.rmse.max():.4f}", flush=True)
    return fits


# ------------------------------------------------------------------------------------------------------------
# validation on the held-out half
# ------------------------------------------------------------------------------------------------------------
def first_crossing(x, y, target):
    """Smallest x where the piecewise-linear curve (x, y) reaches target; -inf if already at x[0], +inf if never."""
    idx = np.flatnonzero(y >= target)
    if len(idx) == 0:
        return np.inf
    i = idx[0]
    if i == 0:
        return -np.inf
    x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
    return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))


def model_check(fits, cfg, css, sweeps_root):
    dm = cfg["sim"].get("fit_margin", 0.0)
    test = pd.concat([pd.read_csv(Path(sweeps_root) / "sweeps" / f"sweep_test_{ds}_css.csv") for ds in ("coco", "imagenet")],
                     ignore_index=True)
    f = fits[fits.partition == "CSS"].set_index(["task", "K", "corr", "delta"])
    lo, hi = fits.snr_lo.min(), fits.snr_hi.max()
    rows = []
    for (task, K, corr, delta), d in test.groupby(["task", "K", "corr", "delta"]):
        key = (task, K, corr, round(delta, 3))
        if key not in f.index:
            continue
        p = f.loc[key]
        g_ref = float(f.loc[(task, K, corr, 0.0), "noiseless"])
        fin = d[np.isfinite(d.snr_db)].sort_values("snr_db")
        x, y = fin.snr_db.values, fin.metric_mean.values
        pred_curve = perf(x, p.a, p.b, p.c)
        rmse_test = float(np.sqrt(np.mean((y - pred_curve) ** 2)))
        for rho in css["model_check"]["rho"]:
            g_th = rho * g_ref
            g_t = g_th + dm
            th_pred = float(snr_threshold_db(p.a, p.b, p.c, g_t))
            th_emp = first_crossing(x, y, g_t)
            in_pred = bool(np.isfinite(th_pred) and lo <= th_pred <= hi)
            in_emp = bool(np.isfinite(th_emp) and lo <= th_emp <= hi)
            meas_at_pred = float(np.interp(th_pred, x, y)) if in_pred else np.nan
            rows.append({"model": "gompertz", "task": task, "K": K, "corr": corr, "delta": delta, "rho": rho,
                         "g_ref_cal": g_ref, "g_th": g_th, "g_target": g_t, "th_pred_db": th_pred,
                         "th_emp_db": th_emp, "pred_in_range": in_pred, "emp_in_range": in_emp,
                         "err_db": th_pred - th_emp if (in_pred and in_emp) else np.nan,
                         "measured_at_pred": meas_at_pred, "margin_at_pred": meas_at_pred - g_th,
                         "pass_at_pred": bool(meas_at_pred >= g_th) if in_pred else np.nan,
                         "rmse_cal": float(p.rmse), "rmse_test": rmse_test,
                         "delta_measured_test": float(d.delta_measured.iloc[0]), "zeta_test": float(d.zeta.iloc[0])})
    mc = pd.DataFrame(rows)
    mc.to_csv(RESULTS_ROOT / "model_check.csv", index=False)

    def summ(g):
        both = g[g.pred_in_range & g.emp_in_range]
        pr = g[g.pred_in_range]
        return pd.Series({
            "n_settings": len(g), "n_both_in_range": len(both),
            "n_pred_only": int((g.pred_in_range & ~g.emp_in_range).sum()),
            "n_emp_only": int((~g.pred_in_range & g.emp_in_range).sum()),
            "err_mean_db": both.err_db.mean(), "abs_err_mean_db": both.err_db.abs().mean(),
            "abs_err_median_db": both.err_db.abs().median(), "abs_err_max_db": both.err_db.abs().max(),
            "optimistic_frac": (both.err_db < 0).mean(), "optimistic_worst_db": both.err_db.min(),
            "pass_rate_at_pred": pr.pass_at_pred.astype(float).mean(),
            "margin_min_at_pred_pp": 100 * pr.margin_at_pred.min(), "margin_mean_at_pred_pp": 100 * pr.margin_at_pred.mean(),
            "rmse_test_median": g.drop_duplicates(["K", "corr", "delta"]).rmse_test.median(),
            "rmse_cal_median": g.drop_duplicates(["K", "corr", "delta"]).rmse_cal.median()})

    parts = []
    for scope, sub in (("all_rho", mc), ("rho_0.9", mc[np.isclose(mc.rho, 0.9)])):
        for keys, g in sub.groupby(["model", "task"]):
            parts.append(pd.Series({"scope": scope, "model": keys[0], "task": keys[1], **summ(g).to_dict()}))
        for model, g in sub.groupby("model"):
            parts.append(pd.Series({"scope": scope, "model": model, "task": "both", **summ(g).to_dict()}))
    sm = pd.DataFrame(parts)
    sm.to_csv(RESULTS_ROOT / "model_check_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(sm.round(4).to_string(index=False))


def unequal_snr_check(fits, cfg, sweeps_root):
    files = [Path(sweeps_root) / "sweeps" / f"unequal_snr_test_{ds}.csv" for ds in ("coco", "imagenet")]
    eff = pd.concat([pd.read_csv(p) for p in files if p.exists()], ignore_index=True)
    f = fits.set_index(KEY)
    rows = []
    for _, r in eff.iterrows():
        key = tuple(r[k] for k in KEY)
        p = f.loc[key]
        m = min(r.snr_sh_db, r.snr_pr_db)
        pred = float(perf(m, p.a, p.b, p.c))
        rows.append({**{k: r[k] for k in KEY}, "snr_sh_db": r.snr_sh_db, "snr_pr_db": r.snr_pr_db,
                     "measured": r.metric_mean, "g_at_min": pred, "margin": r.metric_mean - pred})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_ROOT / "unequal_snr_check_test.csv", index=False)
    un = out[out.snr_sh_db != out.snr_pr_db]
    dm = cfg["sim"].get("fit_margin", 0.0)                 # Delta g
    res = {"n_points": int(len(un)), "deltas": sorted(un.delta.unique().tolist()),
           "n_measured_ge_g_min": int((un.margin >= 0).sum()),
           "frac_measured_ge_g_min": float((un.margin >= 0).mean()),
           "n_within_fit_margin": int((un.margin >= -dm).sum()), "min_margin": float(un.margin.min()),
           "mean_margin": float(un.margin.mean()),
           "by_task": {t: {"n": int(len(g)), "n_ge": int((g.margin >= 0).sum()), "min_margin": float(g.margin.min())}
                       for t, g in un.groupby("task")},
           "worst": un.nsmallest(5, "margin").to_dict("records")}
    write_json(res, RESULTS_ROOT / "unequal_snr_check_test.json")
    print("unequal phase SNRs (held-out half):", {k: v for k, v in res.items() if k != "worst"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps-from", default=None, help="directory holding sweeps/ (default: the results root)")
    ap.add_argument("--skip-check", action="store_true", help="fits only (no held-out validation)")
    args = ap.parse_args()
    cfg, css = configs()
    out_dir()
    root = Path(args.sweeps_from) if args.sweeps_from else RESULTS_ROOT
    fit_all(root)
    if not args.skip_check:
        fits = pd.read_csv(RESULTS_ROOT / "fit_params.csv")        # the checks use the stored fit parameters
        model_check(fits, cfg, css, root)
        unequal_snr_check(fits, cfg, root)


if __name__ == "__main__":
    main()
