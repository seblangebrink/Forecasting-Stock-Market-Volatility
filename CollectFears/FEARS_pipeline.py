#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FEARS_pipeline.py
-----------------
One-file pipeline to construct the FEARS index using your *previous backward rolling regression* method.

What it does (mirrors your earlier multi-script flow):
1) Load Google Trends combined file (Excel; first column = dates, remaining columns = terms).
2) (Optional) Replace zeros with ones (to avoid log issues), then backfill remaining NaNs.
3) Log-transform with log1p and take first differences (Δ log SVI).
4) (Optional) Winsorize & de-seasonalize (weekday & month dummies) [off by default to match your earlier method].
5) Scale per your previous approach (MinMaxScaler by default; can choose z-score).
6) (Optional) Align to S&P500 trading days using a provided S&P500 file (keeps rows on those dates).
7) Rolling SIX-MONTH window regressions of Y (S&P500 'Log Returns') on each term separately; store t-stats per half-year window.
8) Build daily FEARS: for each day, pick the latest window’s t-stats available up to that day, select the 30 most negative terms, and average their Δ log SVI (scaled).
   NOTE: Robust to fewer than 30 available terms—divides by the actual count.

Outputs:
- rolling_regression_t_statistics.xlsx
- FEARS_index_daily.xlsx

CLI examples
------------
# Basic (no alignment to SPX, MinMax scaling, keep default options)
python FEARS_pipeline.py --input combined_file_copy.xlsx

# Align to S&P 500 dates (expects a 'Log Returns' column) and produce FEARS
python FEARS_pipeline.py --input combined_file_copy.xlsx --spx "S&P500 Data.xlsx"

# Use z-score scaling instead of MinMax
python FEARS_pipeline.py --input combined_file_copy.xlsx --scaling zscore

# Enable winsorization & deseasonalization (closer to Da-Engelberg-Gao)
python FEARS_pipeline.py --input combined_file_copy.xlsx --winsorize --deseasonalize

Dependencies: pandas, numpy, statsmodels, scikit-learn, openpyxl
"""
from __future__ import annotations

import argparse
import sys
import re
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
import statsmodels.api as sm


# -----------------------------
# Helpers
# -----------------------------

def infer_date_column(df: pd.DataFrame) -> str:
    """Return the most likely date column name (first column)."""
    return df.columns[0]


def coerce_datetime(series: pd.Series) -> pd.Series:
    s = pd.to_datetime(series, errors="coerce")
    if s.isna().all():
        raise ValueError("Date column could not be parsed to datetime.")
    return s


def winsorize_df(df: pd.DataFrame, lower=0.025, upper=0.975) -> pd.DataFrame:
    """Clip each column to [q_low, q_high]."""
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if np.issubdtype(s.dtype, np.number):
            ql, qh = s.quantile([lower, upper]).values
            out[c] = s.clip(lower=ql, upper=qh)
    return out


def deseasonalize_df(df: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Remove weekday and month effects via OLS per series: y ~ const + weekday_dummies + month_dummies.
    Returns residuals.
    """
    # Build design matrix once
    X = pd.DataFrame({
        "const": 1.0,
        "dow_1": (dates.dayofweek == 1).astype(int),
        "dow_2": (dates.dayofweek == 2).astype(int),
        "dow_3": (dates.dayofweek == 3).astype(int),
        "dow_4": (dates.dayofweek == 4).astype(int),
        "dow_5": (dates.dayofweek == 5).astype(int),
        "dow_6": (dates.dayofweek == 6).astype(int),
        # dayofweek == 0 (Monday) omitted as base
        "m_2": (dates.month == 2).astype(int),
        "m_3": (dates.month == 3).astype(int),
        "m_4": (dates.month == 4).astype(int),
        "m_5": (dates.month == 5).astype(int),
        "m_6": (dates.month == 6).astype(int),
        "m_7": (dates.month == 7).astype(int),
        "m_8": (dates.month == 8).astype(int),
        "m_9": (dates.month == 9).astype(int),
        "m_10": (dates.month == 10).astype(int),
        "m_11": (dates.month == 11).astype(int),
        "m_12": (dates.month == 12).astype(int),
        # month == 1 (Jan) omitted as base
    }, index=dates)
    resid = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    for c in df.columns:
        y = df[c].astype(float)
        # Drop rows where y is NaN to keep OLS stable
        mask = ~y.isna()
        if mask.sum() < 5:
            resid[c] = y  # not enough data; no adjustment
            continue
        model = sm.OLS(y[mask], X[mask]).fit()
        # Residuals where mask True; NaN remains elsewhere
        r = pd.Series(np.nan, index=df.index, dtype=float)
        r.loc[mask] = model.resid
        resid[c] = r
    return resid


def scale_df(df: pd.DataFrame, method: str = "minmax") -> pd.DataFrame:
    if method.lower() == "minmax":
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(df.values)
        return pd.DataFrame(scaled, index=df.index, columns=df.columns)
    elif method.lower() == "zscore":
        # Column-wise z-score
        out = (df - df.mean()) / df.std(ddof=0)
        return out
    else:
        raise ValueError("Unknown scaling method. Use 'minmax' or 'zscore'.")


def compute_log_diff(df: pd.DataFrame) -> pd.DataFrame:
    """log1p then first difference across rows (clip tiny negatives for safety)."""
    safe = df.copy().astype(float)
    safe[safe < -0.999999] = -0.999999  # guard against accidental <= -1 values
    logv = np.log1p(safe)
    return logv.diff()



def align_to_spx_dates(x_df: pd.DataFrame, spx_path: str,
                       spx_date_col: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Load S&P 500 file and align X & Y by inner join on dates.
    Priority for Y (log returns):
      1) Column explicitly named 'Log Returns'
      2) A known log-return alias (e.g., 'ret_log', 'log_return', ...)
      3) A known simple-return alias (e.g., 'ret_simple', 'return', ...), converted via log1p
      4) Compute from a recognized price column (e.g., 'Adj Close', 'Close', 'Price', ...)
      5) Fallback to computing from the last numeric column (assumed price)

    Returns (X_aligned, Y_aligned, 'Log Returns').
    """
    spx = pd.read_excel(spx_path)

    # Date column inference
    if spx_date_col is None or spx_date_col not in spx.columns:
        spx_date_col = spx.columns[0]
    spx[spx_date_col] = coerce_datetime(spx[spx_date_col])
    spx = spx.set_index(spx_date_col).sort_index()

    # If explicit 'Log Returns' exists, use it directly
    if "Log Returns" in spx.columns:
        y = spx["Log Returns"].astype(float)
        spx["Log Returns"] = y
    else:
        cols = {c.lower(): c for c in spx.columns}
        # Known aliases
        log_ret_aliases = ["ret_log", "log_return", "logret", "log_returns", "ln_return", "ln_ret"]
        simple_ret_aliases = ["ret_simple", "simple_return", "return", "returns", "ret", "pct_return"]

        found = None
        for a in log_ret_aliases:
            if a in cols:
                found = cols[a]
                y = spx[found].astype(float)
                spx["Log Returns"] = y
                break
        if found is None:
            for a in simple_ret_aliases:
                if a in cols:
                    found = cols[a]
                    y = np.log1p(spx[found].astype(float))
                    spx["Log Returns"] = y
                    break

        if found is None:
            # Try price columns
            price_aliases_order = ["adj close", "adjclose", "adjusted close",
                                   "close", "close price", "price", "px_last"]
            price_col = None
            for a in price_aliases_order:
                if a in cols:
                    price_col = cols[a]
                    break

            if price_col is None:
                # Fallback: last numeric column
                numeric_cols = [c for c in spx.columns if np.issubdtype(spx[c].dtype, np.number)]
                if not numeric_cols:
                    raise ValueError("Could not infer a numeric price or return column in the SPX file.")
                price_col = numeric_cols[-1]

            pr = spx[price_col].astype(float)
            spx["Log Returns"] = np.log(pr / pr.shift(1))

    # Build aligned frames
    y_col = "Log Returns"
    aligned = x_df.join(spx[[y_col]], how="inner")
    X_aligned = aligned.drop(columns=[y_col])
    Y_aligned = aligned[[y_col]]
    return X_aligned, Y_aligned, y_col


def regress_tstat(x: pd.Series, y: pd.Series) -> float:
    """
    Simple OLS y ~ const + x; return t-stat for x.
    """
    # Drop NA pairs
    df = pd.concat([x, y], axis=1).dropna()
    if df.shape[0] < 10:
        return np.nan
    X = sm.add_constant(df.iloc[:, 0].astype(float))
    model = sm.OLS(df.iloc[:, 1].astype(float), X).fit()
    # tvalue for 'x' (second param)
    if len(model.tvalues) >= 2:
        return float(model.tvalues[1])
    return np.nan


def rolling_six_month_tstats(X: pd.DataFrame, Y: pd.Series) -> pd.DataFrame:
    """
    Group by calendar month and compute rolling six-month windows.
    Return DataFrame of t-stats with columns labeled 'T-statistics (YYYY-MM to YYYY-MM)'.
    """
    df = X.copy()
    df["__Month__"] = df.index.to_period("M")
    months = pd.PeriodIndex(df["__Month__"].unique()).sort_values()
    results = pd.DataFrame(index=X.columns)

    for i in range(len(months) - 6 + 1):
        window_months = months[i:i+6]
        mask = df["__Month__"].isin(window_months)
        x_win = X.loc[mask]
        y_win = Y.loc[mask]
        col_name = f"T-statistics ({str(window_months[0])} to {str(window_months[-1])})"
        tstats = {}
        for c in X.columns:
            tstats[c] = regress_tstat(x_win[c], y_win)
        results[col_name] = pd.Series(tstats, index=X.columns)

    return results


def build_fears(delta_scaled: pd.DataFrame, tstats_df: pd.DataFrame,
                top_k: int = 30) -> pd.DataFrame:
    """
    For each day, find the most recent t-stat window available up to that day,
    pick top_k most negative terms, and average their Δ log SVI (scaled).
    Robust to fewer-than-top_k available terms on any given day.
    """
    # Parse column names to find end-month dates
    mapping = []
    for col in tstats_df.columns:
        m = re.search(r"\((\d{4}-\d{2}) to (\d{4}-\d{2})\)", col, re.IGNORECASE)
        if not m:
            raise ValueError(f"Cannot parse window from '{col}'. Expected '(YYYY-MM to YYYY-MM)'.")
        end_month = pd.Period(m.group(2), freq="M").to_timestamp("M")
        mapping.append((col, end_month))
    map_df = pd.DataFrame(mapping, columns=["Column", "End_Date"]).sort_values("End_Date")

    fears = pd.Series(index=delta_scaled.index, dtype=float)

    for dt in delta_scaled.index:
        avail = map_df[map_df["End_Date"] <= dt]
        if avail.empty:
            continue
        latest_col = avail.iloc[-1]["Column"]
        ts = tstats_df[latest_col].dropna()
        if ts.empty:
            continue
        # Select most negative t-stats
        selected_terms = ts.nsmallest(min(top_k, len(ts))).index.tolist()
        # Values for those terms on the date
        vals = delta_scaled.loc[dt, selected_terms].dropna()
        if vals.empty:
            continue
        fears.loc[dt] = vals.mean()  # divide by actual count, not hard-coded 30
    return fears.to_frame(name="FEARS")


# -----------------------------
# Main pipeline
# -----------------------------

def main():
    p = argparse.ArgumentParser(description="Build FEARS index (backward rolling regression method) in one script.")
    p.add_argument("--input", required=True, help="Path to combined Google Trends Excel (first col = dates, other cols = terms).")
    p.add_argument("--sheet", default=None, help="Sheet name (default: first sheet).")
    p.add_argument("--date-col", default=None, help="Date column name (default: first column).")
    p.add_argument("--replace-zero-with-one", action="store_true", help="Replace zeros with ones before log (replicates your earlier step).")
    p.add_argument("--fill", default="bfill", choices=["bfill", "ffill", "none"], help="How to fill missing values before log1p.")
    p.add_argument("--winsorize", action="store_true", help="Winsorize each series at 2.5%/97.5% before scaling (OFF by default).")
    p.add_argument("--deseasonalize", action="store_true", help="Remove weekday/month seasonality via OLS residuals (OFF by default).")
    p.add_argument("--scaling", default="minmax", choices=["minmax", "zscore"], help="Scaling method (default: minmax).")
    p.add_argument("--spx", default=None, help="Optional path to S&P500 Excel for alignment and regressions ('Log Returns' should exist, else computed from 'Close').")
    p.add_argument("--spx-date-col", default=None, help="Optional S&P500 date column name (default: first column).")
    p.add_argument("--top-k", type=int, default=30, help="Number of top-most-negative terms to average (default: 30).")
    p.add_argument("--out-fears", default="FEARS_index_daily.xlsx", help="Output Excel for FEARS series.")
    p.add_argument("--out-tstats", default="rolling_regression_t_statistics.xlsx", help="Output Excel for rolling t-stats.")
    args = p.parse_args()

    # 1) Load Trends
    xl = pd.ExcelFile(args.input)
    sheet_name = args.sheet if args.sheet in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(args.input, sheet_name=sheet_name)

    date_col = args.date_col or infer_date_column(df)
    dates = coerce_datetime(df[date_col])
    Xraw = df.drop(columns=[date_col])
    Xraw.index = dates
    Xraw = Xraw.sort_index()

    # 2) Optional zero->one
    if args.replace_zero_with_one:
        Xraw = Xraw.replace(0, 1)

    # 3) Fill missing pre-log
    if args.fill == "bfill":
        Xfilled = Xraw.bfill()
    elif args.fill == "ffill":
        Xfilled = Xraw.ffill()
    else:
        Xfilled = Xraw.copy()

    # 4) Δ log SVI (log1p then diff)
    dlog = compute_log_diff(Xfilled)

    # 5) Optional winsorize & deseasonalize
    work = dlog.copy()
    if args.winsorize:
        work = winsorize_df(work, 0.025, 0.975)
    if args.deseasonalize:
        work = deseasonalize_df(work, work.index)

    # 6) Scale
    # Drop all-null columns first
    work = work.dropna(axis=1, how="all")
    # Fill a small number of residual NaNs by forward fill to enable scaling; final FEARS calc will still drop NaNs day-by-day
    work_ffill = work.ffill()
    Xscaled = scale_df(work_ffill, method=args.scaling)

    # 7) Align to SPX and regress
    if args.spx:
        X_for_reg, Y_for_reg, y_col = align_to_spx_dates(Xscaled, args.spx, args.spx_date_col)
    else:
        # If no SPX provided, we can't run regressions; in that case, stop.
        print("No --spx file provided; need S&P500 file with 'Log Returns' (or price) to compute t-stats.")
        print("Provide --spx to run regressions and build FEARS. Exiting.")
        sys.exit(0)

    # Ensure sorted by date
    X_for_reg = X_for_reg.sort_index()
    Y_for_reg = Y_for_reg.sort_index()
    # Remove duplicated dates if any
    X_for_reg = X_for_reg[~X_for_reg.index.duplicated(keep="first")]
    Y_for_reg = Y_for_reg[~Y_for_reg.index.duplicated(keep="first")]

    # 8) Rolling six-month t-stats
    tstats = rolling_six_month_tstats(X_for_reg, Y_for_reg[y_col])
    tstats.to_excel(args.out_tstats, index=True)
    print(f"[OK] Saved rolling t-stats -> {args.out_tstats} (shape {tstats.shape})")

    # 9) FEARS construction using latest available window per day
    fears = build_fears(Xscaled, tstats, top_k=args.top_k)
    fears.to_excel(args.out_fears, index=True)
    print(f"[OK] Saved FEARS series -> {args.out_fears} (rows {len(fears)})")


if __name__ == "__main__":
    main()
