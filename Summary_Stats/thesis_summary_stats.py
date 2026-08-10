``#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
thesis_summary_stats.py (v1.1 — single merged panel, summary stats + correlation)
=================================================================================

Input:
    • Single Excel file with columns:
      Date, SPX_log_return, alpha1, beta1, omega,
      CO1 Comdty, XAU Curncy, USYC3M10 Index, PCUSEQTR,
      VIX Index, FEARS, AWB_THEME_0..6

Constructs:
    • RV5: 5-day forward realised variance over scaled log-returns:
        Ret_t = 100 * SPX_log_return_t
        RV5_t = sum_{i=0}^{4} Ret_{t+i}^2
    • RV5_lag1: one-period lag of RV5:
        RV5_lag1_t = RV5_{t-1}

Notes:
    • AWB_THEME_* columns are dropped (not used as explanatory variables).
    • Date filter is applied after RV5 construction:
        start = 2010-01-01
        end   = 2019-12-31

Outputs (single Excel file):
    • SummaryStats   (summary statistics for all kept variables; index = pretty names)
    • Correlation    (correlation matrix for the same variables; index/cols = pretty names)
"""

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

# Jarque–Bera for normality in summary stats
try:
    from statsmodels.stats.stattools import jarque_bera
except Exception:  # fallback if import path differs
    from statsmodels.stats.stattools import jarque_bera as _jb

    def jarque_bera(x):
        return _jb(x)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def comma_decimal_to_float(val):
    """
    Convert values with comma decimal separators and '#NAME?' etc to float.
    Works safely if the input is already a proper float.
    """
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)

    s = str(val).strip()
    if s == "" or s.lower() in {"#name?", "nan", "none"}:
        return np.nan

    s = s.replace(" ", "")
    # Handle European-style "1.234,56"
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", ".")

    try:
        return float(s)
    except Exception:
        return np.nan


def add_forward_rv(
    df: pd.DataFrame,
    logret_col: str = "SPX_log_return",
    h: int = 5,
    scale: float = 100.0,
    out_col: str = "RV5",
) -> pd.DataFrame:
    """
    Construct h-day forward realised variance from log returns:

        Ret_t = scale * SPX_log_return_t
        RV_h_fwd_t = sum_{i=0}^{h-1} Ret_{t+i}^2

    Implemented as:
        df[out_col] = (scale * df[logret_col])**2
                        .rolling(h).sum()
                        .shift(-(h-1))

    This aligns the h-day realised variance with the start date t.
    """
    if logret_col not in df.columns:
        raise KeyError(f"Column '{logret_col}' not found in DataFrame.")

    ret = scale * pd.to_numeric(df[logret_col], errors="coerce")
    rv = ret.pow(2).rolling(window=h, min_periods=h).sum().shift(-(h - 1))
    df[out_col] = rv
    return df


def summary_stats(series: pd.Series) -> Dict[str, float]:
    """
    Compute standard summary statistics for a numeric series:
    count, mean, std, min, quartiles, max, skew, kurtosis, JB stat/p-value.
    """
    x = series.replace([np.inf, -np.inf], np.nan).dropna()

    out = {
        "count": float(x.shape[0]),
        "mean": float(x.mean()) if not x.empty else np.nan,
        "std": float(x.std(ddof=1)) if x.shape[0] > 1 else np.nan,
        "min": float(x.min()) if not x.empty else np.nan,
        "25%": float(x.quantile(0.25)) if not x.empty else np.nan,
        "50%": float(x.quantile(0.50)) if not x.empty else np.nan,
        "75%": float(x.quantile(0.75)) if not x.empty else np.nan,
        "max": float(x.max()) if not x.empty else np.nan,
        "skew": float(skew(x)) if x.shape[0] > 2 else np.nan,
        "kurtosis_fisher": float(kurtosis(x, fisher=True)) if x.shape[0] > 3 else np.nan,
    }

    try:
        jb_stat, jb_pvalue, _, _ = jarque_bera(x)
    except Exception:
        jb_stat, jb_pvalue = np.nan, np.nan

    out["JB_stat"] = float(jb_stat) if jb_stat is not None else np.nan
    out["JB_pvalue"] = float(jb_pvalue) if jb_pvalue is not None else np.nan

    return out


def pretty_name(name: str) -> str:
    """
    Map raw column names to pretty labels for tables/figures.
    Includes both the summary-stats variables and your SHAP naming scheme.
    """

    # Market & macro variables
    if name == "VIX Index":
        return "VIX"
    if name == "CO1 Comdty":
        return "Brent crude oil price"
    if name == "XAU Curncy":
        return "Gold price"
    if name == "USYC3M10 Index":
        return "US term spread (10y–3m)"
    if name == "PCUSEQTR":
        return "Put-Call Ratio"

    # GARCH parameters
    if name == "alpha1":
        return "α₁"
    if name == "beta1":
        return "β₁"
    if name == "omega":
        return "ω"

    # Returns / targets
    if name == "SPX_log_return":
        return "S&P 500 log return"
    if name == "RV5":
        return "5-day realised variance"
    # Accept both your old SHAP name and the actual column name used here
    if name in {"rv_h_lag1", "RV5_lag1"}:
        return "Lagged RV5"

    # FEARS index
    if name == "FEARS":
        return "FEARS index"

    # Fallback: return the raw name
    return name


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--panel",
        type=str,
        default="thesis_merged_panel_2010_2019_normal_awbtheme.xlsx",
        help="Path to merged panel Excel file.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="thesis_summary_stats_output.xlsx",
        help="Output Excel filename.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2010-01-01",
        help="Start date (YYYY-MM-DD). Default: 2010-01-01",
    )
    parser.add_argument(
        "--end",
        type=str,
        default="2019-12-31",
        help="End date (YYYY-MM-DD). Default: 2019-12-31",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    panel_path = Path(args.panel)
    out_path = Path(args.out)

    # 1) Load panel
    if not panel_path.exists():
        raise FileNotFoundError(f"Panel file not found: {panel_path}")

    # Read as strings first so we can normalise decimal separators safely
    df = pd.read_excel(panel_path, dtype=str)

    # 2) Parse Date and coerce numerics
    if "Date" not in df.columns:
        raise KeyError("Expected a 'Date' column in the input file.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df[~df["Date"].isna()]

    for col in df.columns:
        if col == "Date":
            continue
        df[col] = df[col].map(comma_decimal_to_float)

    df = df.set_index("Date").sort_index()

    # 3) Add RV5 and RV5_lag1
    df = add_forward_rv(
        df,
        logret_col="SPX_log_return",
        h=5,
        scale=100.0,
        out_col="RV5",
    )
    df["RV5_lag1"] = df["RV5"].shift(1)

    # 4) Apply date filter
    start_dt = pd.to_datetime(args.start, errors="coerce")
    end_dt = pd.to_datetime(args.end, errors="coerce")

    if start_dt is not None and not pd.isna(start_dt):
        df = df[df.index >= start_dt]
    if end_dt is not None and not pd.isna(end_dt):
        df = df[df.index <= end_dt]

    # 5) Drop AWB variables (not used as explanatory variables)
    awb_cols = [c for c in df.columns if c.startswith("AWB_")]
    df_main = df.drop(columns=awb_cols, errors="ignore")

    # Optional: enforce a sensible column order if all are present
    preferred_order = [
        "SPX_log_return",
        "RV5",
        "RV5_lag1",
        "alpha1",
        "beta1",
        "omega",
        "CO1 Comdty",
        "XAU Curncy",
        "USYC3M10 Index",
        "PCUSEQTR",
        "VIX Index",
        "FEARS",
    ]
    existing = [c for c in preferred_order if c in df_main.columns]
    remaining = [c for c in df_main.columns if c not in existing]
    df_main = df_main[existing + remaining]

    if args.verbose:
        print("Columns used in summary stats and correlation:")
        for c in df_main.columns:
            print("  -", c)

    # Keep only numeric columns for stats/corr
    numeric_cols = df_main.select_dtypes(include=[np.number]).columns
    df_num = df_main[numeric_cols]

    # 6) Summary stats
    summary_rows = []
    for col in df_num.columns:
        stats = summary_stats(df_num[col])
        stats["raw_name"] = col
        stats["pretty_name"] = pretty_name(col)
        summary_rows.append(stats)

    summary_df = pd.DataFrame(summary_rows)
    # Set pretty name as index, keep raw_name as a column
    summary_df = summary_df.set_index("pretty_name")

    # 7) Correlation matrix (numeric columns only)
    corr_df = df_num.corr()
    # Apply pretty names to index/columns for readability
    pretty_idx = [pretty_name(c) for c in corr_df.index]
    pretty_cols = [pretty_name(c) for c in corr_df.columns]
    corr_df.index = pretty_idx
    corr_df.columns = pretty_cols

    # 8) Write outputs
    with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
        summary_df.to_excel(xw, sheet_name="SummaryStats")
        corr_df.to_excel(xw, sheet_name="Correlation")

    # 9) Console summary
    print("\n=== Files written ===")
    print(f"Summary stats & correlation Excel: {out_path.resolve()}")

    print("\n=== Date range & rows (post-filter) ===")
    print(f"start: {df_main.index.min().date() if not df_main.empty else 'NA'}")
    print(f"end  : {df_main.index.max().date() if not df_main.empty else 'NA'}")
    print(f"rows : {len(df_main)}")

    print("\nDone.")


if __name__ == "__main__":
    main()
