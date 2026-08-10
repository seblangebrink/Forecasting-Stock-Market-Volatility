#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
returns_diagnostics.py
Normality, stationarity, and conditional-heteroskedasticity diagnostics for return series.

Default input: ./SPX_log_returns.csv with column 'SPX_log_return'
Outputs:
  - diagnostics_returns.json
  - diagnostics_returns.txt

New in this version:
  - Engle ARCH–LM test (H0: no ARCH up to q lags)
  - Ljung–Box on squared returns (McLeod–Li style)
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Iterable, List, Union

import numpy as np
import pandas as pd
from scipy.stats import jarque_bera, skew, kurtosis
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from arch.unitroot import PhillipsPerron


# -----------------------
# I/O helpers
# -----------------------
def load_returns(path: Path, col: str = "SPX_log_return") -> pd.Series:
    """Load returns column from CSV/XLSX, drop NaNs, return as pd.Series."""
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
            f"If you passed Data.xlsx, please run your returns extraction first "
            f"to create a file with a '{col}' column (e.g., SPX_log_returns.csv)."
        )

    s = pd.to_numeric(df[col], errors="coerce")
    s = s.dropna().astype(float)
    if len(s) < 10:
        raise ValueError(f"Too few observations after cleaning: {len(s)}")
    return s


# -----------------------
# Tests (normality & stationarity)
# -----------------------
def run_jb(x: pd.Series):
    """Jarque–Bera normality test."""
    stat, p = jarque_bera(x)
    # Report conventional sample skew & (excess) kurtosis as context
    sk = float(skew(x, bias=False))
    kt = float(kurtosis(x, fisher=True, bias=False))  # excess kurtosis
    return {
        "test": "Jarque-Bera",
        "statistic": float(stat),
        "pvalue": float(p),
        "sample_skew": sk,
        "excess_kurtosis": kt,
        "H0": "The data are normally distributed (skew=0, excess kurtosis=0).",
    }


def run_adf(x: pd.Series, trend: str = "c", maxlag: int | None = None, autolag: str = "AIC"):
    """
    Augmented Dickey–Fuller unit-root test.
      trend: 'n' (no constant), 'c' (constant), 'ct' (constant+trend), 'ctt' (constant+trend+quad)
    """
    res = adfuller(x.values, maxlag=maxlag, regression=trend, autolag=autolag)
    stat, pvalue, usedlag, nobs, crit, icbest = res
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


def run_pp(x: pd.Series, trend: str = "c", test_type: str = "tau"):
    """
    Phillips–Perron unit-root test (from arch.unitroot).
      trend: 'n' (none), 'c' (constant), 'ct' (constant+trend)
      test_type: 'tau' (t-type) or 'rho' (normalized bias)
    """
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
# Tests (conditional heteroskedasticity)
# -----------------------
def parse_lags(arg: Union[str, int]) -> List[int]:
    """
    Parse lags input: accepts "10" or "5,10,20" or int 10.
    Returns sorted unique positive ints.
    """
    if isinstance(arg, int):
        return [int(arg)]
    s = str(arg).strip()
    if s == "":
        return [10]
    if "," in s:
        vals = [int(x.strip()) for x in s.split(",") if x.strip() != ""]
    else:
        vals = [int(s)]
    vals = sorted(set([v for v in vals if v > 0]))
    if not vals:
        raise ValueError("No valid lags provided.")
    return vals


def run_arch_lm(x: pd.Series, lags: int = 10):
    """
    Engle's ARCH–LM test on the series (treated as zero-mean residuals).
    H0: no ARCH effects up to 'lags'.
    Returns both LM and F statistics with p-values.
    """
    lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(x.values, maxlag=lags)
    return {
        "test": "ARCH-LM",
        "lags": int(lags),
        "lm_stat": float(lm_stat),
        "lm_pvalue": float(lm_pvalue),
        "f_stat": float(f_stat),
        "f_pvalue": float(f_pvalue),
        "H0": f"No ARCH effects up to lag {lags}.",
    }


def run_lb_squared(x: pd.Series, lags: Iterable[int]):
    """
    Ljung–Box test on squared returns (McLeod–Li style).
    H0 at each lag q: no autocorrelation in x^2 up to q.
    """
    lags = list(lags)
    df = acorr_ljungbox(np.square(x.values), lags=lags, return_df=True)
    rows = []
    for lag, (_, row) in zip(lags, df.iterrows()):
        rows.append(
            {
                "lag": int(lag),
                "lb_stat": float(row["lb_stat"]),
                "pvalue": float(row["lb_pvalue"]),
                "H0": f"No serial correlation in squared returns up to lag {lag}.",
            }
        )
    return {
        "test": "Ljung-Box (squared returns)",
        "results": rows,
        "note": "This is equivalent to the McLeod–Li test for ARCH effects.",
    }


# -----------------------
# Pretty printing
# -----------------------
def verdict(pvalue: float, alpha: float, h0: str) -> str:
    return ("Reject H0" if pvalue < alpha else "Fail to reject H0") + f" @ α={alpha}  →  {h0}"

def to_text(report: dict, alpha: float) -> str:
    lines = []
    lines.append("=== RETURNS DIAGNOSTICS ===")
    lines.append(f"Observations: {report['n']}")
    lines.append("")

    jb = report["jarque_bera"]
    lines.append("— Jarque–Bera normality")
    lines.append(f"  stat = {jb['statistic']:.4f},  p = {jb['pvalue']:.4g}")
    lines.append(f"  skew = {jb['sample_skew']:.4f},  excess kurtosis = {jb['excess_kurtosis']:.4f}")
    lines.append("  H0: " + jb["H0"])
    lines.append("  ⇒ " + ("Reject normality" if jb["pvalue"] < alpha else "Cannot reject normality"))
    lines.append("")

    adf = report["adf"]
    lines.append("— Augmented Dickey–Fuller (ADF)")
    lines.append(f"  stat = {adf['statistic']:.4f},  p = {adf['pvalue']:.4g},  used_lag = {adf['used_lag']}")
    cv = ", ".join([f"{k}:{v:.3f}" for k, v in adf["critical_values"].items()])
    lines.append(f"  critical values = {cv}  | regression = '{adf['regression']}', autolag = {adf['autolag']}")
    lines.append("  H0: " + adf["H0"])
    lines.append("  ⇒ " + verdict(adf["pvalue"], report["alpha"], adf["H0"]))
    lines.append("")

    pp = report["pp"]
    lines.append("— Phillips–Perron (PP)")
    lines.append(f"  stat = {pp['statistic']:.4f},  p = {pp['pvalue']:.4g},  lags/bw = {pp['lags/bw']}")
    lines.append(f"  trend = '{pp['trend']}', type = {pp['test_type']}")
    lines.append("  H0: " + pp["H0"])
    lines.append("  ⇒ " + verdict(pp["pvalue"], report["alpha"], pp["H0"]))
    lines.append("")

    # Conditional heteroskedasticity block
    arch = report["arch_lm"]
    lines.append("— Conditional heteroskedasticity")
    lines.append(f"  * ARCH–LM (q={arch['lags']}):")
    lines.append(f"    LM stat = {arch['lm_stat']:.4f},  p = {arch['lm_pvalue']:.4g}")
    lines.append(f"    F  stat = {arch['f_stat']:.4f},   p = {arch['f_pvalue']:.4g}")
    lines.append("    H0: " + arch["H0"])
    # Use lm_pvalue for the primary verdict
    lines.append("    ⇒ " + verdict(arch["lm_pvalue"], report["alpha"], arch["H0"]))
    lines.append("")

    lbsq = report["lb_squared"]["results"]
    lines.append("  * Ljung–Box on squared returns (McLeod–Li):")
    for row in lbsq:
        lines.append(f"    lag {row['lag']:>2}:  LB = {row['lb_stat']:.4f},  p = {row['pvalue']:.4g}  →  "
                     + ("Reject H0" if row["pvalue"] < report["alpha"] else "Fail to reject H0"))
    lines.append("    H0 at lag q: no serial correlation in squared returns up to q.")
    lines.append("")
    return "\n".join(lines)


# -----------------------
# Main
# -----------------------
def main():
    ap = argparse.ArgumentParser(description="Normality, stationarity & ARCH diagnostics for returns.")
    ap.add_argument("--infile", type=Path, default=Path("SPX_log_returns.csv"),
                    help="CSV/XLSX file containing a returns column (default: SPX_log_returns.csv)")
    ap.add_argument("--col", type=str, default="SPX_log_return",
                    help="Name of the returns column (default: SPX_log_return)")
    ap.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05)")
    ap.add_argument("--adf-trend", type=str, default="c", choices=["n", "c", "ct", "ctt"],
                    help="ADF trend spec (n, c, ct, ctt). Default 'c' (constant).")
    ap.add_argument("--pp-trend", type=str, default="c", choices=["n", "c", "ct"],
                    help="PP trend spec (n, c, ct). Default 'c' (constant).")
    ap.add_argument("--pp-type", type=str, default="tau", choices=["tau", "rho"],
                    help="PP test type: tau (t-type) or rho (normalized bias). Default 'tau'.")
    ap.add_argument("--arch-lags", type=int, default=10,
                    help="ARCH–LM lag order q (default: 10).")
    ap.add_argument("--lb-lags", type=str, default="5,10,20",
                    help="Comma-separated Ljung–Box lags for squared returns (default: '5,10,20').")
    ap.add_argument("--out-json", type=Path, default=Path("diagnostics_returns.json"))
    ap.add_argument("--out-txt",  type=Path, default=Path("diagnostics_returns.txt"))
    args = ap.parse_args()

    r = load_returns(args.infile, args.col)
    # Ensure finite numeric
    r = pd.Series(np.asarray(r, dtype=float))
    r = r.replace([np.inf, -np.inf], np.nan).dropna()

    jb = run_jb(r)
    adf_res = run_adf(r, trend=args.adf_trend)
    pp_res  = run_pp(r, trend=args.pp_trend, test_type=args.pp_type)

    arch_res = run_arch_lm(r, lags=int(args.arch_lags))
    lb_lags = parse_lags(args.lb_lags)
    lb_sq_res = run_lb_squared(r, lb_lags)

    report = {
        "alpha": args.alpha,
        "n": int(r.shape[0]),
        "jarque_bera": jb,
        "adf": adf_res,
        "pp": pp_res,
        "arch_lm": arch_res,
        "lb_squared": lb_sq_res,
        "input": str(args.infile),
        "column": args.col,
    }

    # Write outputs
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    txt = to_text(report, args.alpha)
    with open(args.out_txt, "w") as f:
        f.write(txt + "\n")

    print(txt)
    print(f"\nSaved JSON → {args.out_json}\nSaved TXT   → {args.out_txt}")


if __name__ == "__main__":
    main()
