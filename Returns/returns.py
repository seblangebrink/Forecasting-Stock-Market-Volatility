#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
returns_diagnostics.py
Normality & stationarity diagnostics for a returns series.

Default input: ./SPX_log_returns.csv with column 'SPX_log_return'
Outputs:
  - diagnostics_returns.json
  - diagnostics_returns.txt
  - diagnostics_moments.csv  (one-row summary; optional)
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import jarque_bera, skew, kurtosis
from statsmodels.tsa.stattools import adfuller
from arch.unitroot import PhillipsPerron


# -----------------------
# I/O helpers
# -----------------------
def load_returns(path: Path, col: str = "SPX_log_return") -> pd.Series:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name=0)
    else:
        raise ValueError("Unsupported file type. Use CSV or XLSX.")
    if col not in df.columns:
        raise KeyError(
            f"Column '{col}' not found in {path.name}. "
            "If you passed Data.xlsx, first create a returns file with that column."
        )
    s = pd.to_numeric(df[col], errors="coerce").dropna().astype(float)
    if len(s) < 10:
        raise ValueError(f"Too few observations after cleaning: {len(s)}")
    return s


# -----------------------
# Moments & tests
# -----------------------
def sample_moments(x: pd.Series) -> dict:
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "skew": float(skew(x, bias=False)),
        "excess_kurtosis": float(kurtosis(x, fisher=True, bias=False)),
    }

def run_jb(x: pd.Series) -> dict:
    stat, p = jarque_bera(x)
    return {
        "test": "Jarque-Bera",
        "statistic": float(stat),
        "pvalue": float(p),
        "H0": "Data are normally distributed (skew=0, excess kurtosis=0).",
    }

def run_adf(x: pd.Series, trend: str = "c", maxlag: int | None = None, autolag: str = "AIC") -> dict:
    stat, pvalue, usedlag, nobs, crit, icbest = adfuller(x.values, maxlag=maxlag, regression=trend, autolag=autolag)
    return {
        "test": "ADF",
        "statistic": float(stat),
        "pvalue": float(pvalue),
        "used_lag": int(usedlag),
        "nobs": int(nobs),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "regression": trend,
        "autolag": autolag,
        "H0": "Series has a unit root (non-stationary).",
    }

def run_pp(x: pd.Series, trend: str = "c", test_type: str = "tau") -> dict:
    pp = PhillipsPerron(x.values, trend=trend, test_type=test_type)
    return {
        "test": "Phillips-Perron",
        "statistic": float(pp.stat),
        "pvalue": float(pp.pvalue),
        "lags/bw": int(pp.lags),
        "trend": trend,
        "test_type": test_type,
        "H0": "Series has a unit root (non-stationary).",
    }


# -----------------------
# Formatting
# -----------------------
def verdict(p, alpha, h0):  # short verdict line
    return ("Reject H0" if p < alpha else "Fail to reject H0") + f" @ α={alpha}  →  {h0}"

def to_text(report: dict) -> str:
    a = report["alpha"]
    m = report["moments"]
    jb = report["jarque_bera"]
    adf = report["adf"]
    pp = report["pp"]

    lines = []
    lines.append("=== RETURNS DIAGNOSTICS ===")
    lines.append(f"Observations: {report['n']}")
    lines.append("")
    lines.append("— Sample moments")
    lines.append(f"  mean = {m['mean']:.6g},  std = {m['std']:.6g}")
    lines.append(f"  min  = {m['min']:.6g},  max = {m['max']:.6g}")
    lines.append(f"  skew = {m['skew']:.6g},  excess kurtosis = {m['excess_kurtosis']:.6g}")
    lines.append("")
    lines.append("— Jarque–Bera normality")
    lines.append(f"  stat = {jb['statistic']:.4f},  p = {jb['pvalue']:.4g}")
    lines.append("  ⇒ " + ("Reject normality" if jb["pvalue"] < a else "Cannot reject normality"))
    lines.append("")
    lines.append("— Augmented Dickey–Fuller (ADF)")
    lines.append(f"  stat = {adf['statistic']:.4f},  p = {adf['pvalue']:.4g},  used_lag = {adf['used_lag']}")
    cv = ", ".join([f"{k}:{v:.3f}" for k, v in adf["critical_values"].items()])
    lines.append(f"  critical values = {cv}  | regression = '{adf['regression']}', autolag = {adf['autolag']}")
    lines.append("  ⇒ " + verdict(adf["pvalue"], a, adf["H0"]))
    lines.append("")
    lines.append("— Phillips–Perron (PP)")
    lines.append(f"  stat = {pp['statistic']:.4f},  p = {pp['pvalue']:.4g},  lags/bw = {pp['lags/bw']}")
    lines.append(f"  trend = '{pp['trend']}', type = {pp['test_type']}")
    lines.append("  ⇒ " + verdict(pp["pvalue"], a, pp["H0"]))
    lines.append("")
    return "\n".join(lines)


# -----------------------
# Main
# -----------------------
def main():
    ap = argparse.ArgumentParser(description="Normality & stationarity tests for returns.")
    ap.add_argument("--infile", type=Path, default=Path("SPX_log_returns.csv"))
    ap.add_argument("--col",    type=str,  default="SPX_log_return")
    ap.add_argument("--alpha",  type=float, default=0.05)
    ap.add_argument("--adf-trend", type=str, default="c", choices=["n", "c", "ct", "ctt"])
    ap.add_argument("--pp-trend",  type=str, default="c", choices=["n", "c", "ct"])
    ap.add_argument("--pp-type",   type=str, default="tau", choices=["tau", "rho"])
    ap.add_argument("--out-json",  type=Path, default=Path("diagnostics_returns.json"))
    ap.add_argument("--out-txt",   type=Path, default=Path("diagnostics_returns.txt"))
    ap.add_argument("--out-moments-csv", type=Path, default=Path("diagnostics_moments.csv"),
                    help="One-row CSV of moments (mean, std, min, max, skew, excess_kurtosis).")
    args = ap.parse_args()

    r = load_returns(args.infile, args.col)
    r = pd.Series(np.asarray(r, dtype=float)).replace([np.inf, -np.inf], np.nan).dropna()

    moments = sample_moments(r)
    jb = run_jb(r)
    adf_res = run_adf(r, trend=args.adf_trend)
    pp_res  = run_pp(r, trend=args.pp_trend, test_type=args.pp_type)

    report = {
        "alpha": args.alpha,
        "n": int(r.shape[0]),
        "moments": moments,                 # <- includes skew & excess kurtosis
        "jarque_bera": jb,
        "adf": adf_res,
        "pp": pp_res,
        "input": str(args.infile),
        "column": args.col,
    }

    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    txt = to_text(report)
    with open(args.out_txt, "w") as f:
        f.write(txt + "\n")

    # Optional one-row CSV of moments
    pd.DataFrame([moments]).to_csv(args.out_moments_csv, index=False)

    print(txt)
    print(f"\nSaved JSON → {args.out_json}")
    print(f"Saved TXT  → {args.out_txt}")
    print(f"Saved CSV  → {args.out_moments_csv}")


if __name__ == "__main__":
    main()
