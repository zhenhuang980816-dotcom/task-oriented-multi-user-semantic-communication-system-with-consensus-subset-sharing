# Multi-User Semantic Communication Based on Large Models
# Author: Huang Zhen
# Last modified: 2026-10-04
"""Fit the Gompertz model of the task performance versus the SNR for every (partition, model, task, K, correlation,
SOR).

    python scripts/04_fit.py                                             # results/sweep_*.csv -> results/
    python scripts/04_fit.py --sweeps paper_results --out results/replay # the measurements of the paper
Writes fit_params.csv and fit_params.json with the columns
    a, b, c, r2, rmse, partition, lm, task, K, corr, delta, noiseless (measured performance without channel noise),
    zeta (broadcast ratio), delta_measured, snr_lo, snr_hi

Partitions: `css` (or `subset`, its name in the measurement files of the paper) and `unicast`, the SOR-0 reference
without any broadcast (scripts/03_css_sweep.py); the measurement files of the paper also hold all-user sharing
(`partition` empty, read as `mdma`). The SOR 0 is the same scheme for every partition, so its runs are pooled and
all partitions share one fit at the SOR 0, as in the paper.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from musc.fit import fit_gompertz  # noqa: E402
from musc.paths import results_dir  # noqa: E402
from musc.utils import save_json  # noqa: E402

KEY = ["partition", "lm", "task", "K", "corr", "delta"]


def load_sweeps(directory):
    """All sweep_*.csv of a directory (in file-name order) with the column names of this repository."""
    files = sorted(Path(directory).glob("sweep_*.csv"))
    if not files:
        raise FileNotFoundError(f"no sweep_*.csv in {directory}")
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    if "zeta" not in df:
        df = df.rename(columns={"beta": "zeta"})          # the measurement files of the paper call it beta
    if "partition" not in df:
        df["partition"] = "css"
    df["partition"] = df["partition"].fillna("mdma")
    return df, files


def first_value(d, col, default):
    """First recorded value of a column of the runs of a setting (the sharing statistics are constant per setting)."""
    if col in d and d[col].notna().any():
        return float(d[col].dropna().iloc[0])
    return float(default)


def fit_all(df):
    recs = []
    for key, d in df.groupby(KEY):
        if key[-1] == 0:                           # SOR 0: the same scheme for every partition, pool its runs
            same = dict(zip(KEY[1:-1], key[1:-1]))
            d = df[(df["delta"] == 0) & np.logical_and.reduce([df[k] == v for k, v in same.items()])]
        clean = d[np.isinf(d["snr_db"])]
        d = d[np.isfinite(d["snr_db"])].sort_values("snr_db")
        p = fit_gompertz(d["snr_db"].values, d["metric_mean"].values)
        p.update(dict(zip(KEY, key)))
        p["noiseless"] = float(clean["metric_mean"].mean()) if len(clean) else float("nan")
        p["zeta"] = first_value(d, "zeta", key[-1])
        p["delta_measured"] = first_value(d, "delta_measured", key[-1])
        p["snr_lo"], p["snr_hi"] = float(d["snr_db"].min()), float(d["snr_db"].max())
        recs.append(p)
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", help="directory of the sweep_*.csv files (default: results/)")
    ap.add_argument("--out", help="output directory (default: results/)")
    args = ap.parse_args()
    df, files = load_sweeps(args.sweeps or results_dir())
    out = Path(args.out) if args.out else results_dir()
    out.mkdir(parents=True, exist_ok=True)
    fits = fit_all(df)
    fits.to_csv(out / "fit_params.csv", index=False)
    save_json(fits.to_dict("records"), out / "fit_params.json")
    print(f"fitted {len(fits)} settings from {[p.name for p in files]}: "
          f"R^2 from {fits['r2'].min():.4f} to {fits['r2'].max():.4f} (median {fits['r2'].median():.4f})")
    poor = fits[(fits["r2"] < 0.98) | (fits["b"] < fits["snr_lo"]) | (fits["b"] > fits["snr_hi"])]
    if len(poor):
        print("settings with R^2 < 0.98 or the location b outside the SNR range:")
        print(poor[KEY + ["a", "b", "c", "r2"]].to_string(index=False))
    print(f"saved {out / 'fit_params.json'}")


if __name__ == "__main__":
    main()
