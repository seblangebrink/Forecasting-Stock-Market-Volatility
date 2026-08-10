#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FEARS_pipeline_replicate_deg2015.py
-----------------------------------
Replicates the FEARS index construction in Da–Engelberg–Gao (RFS, 2015) with an
expanding semiannual selection procedure and no-lookahead standardization.

Also supports a **full-sample top-K selection** mode to report the top K terms
over the entire sample and (optionally) build a FEARS series from that fixed set.

Dependencies: pandas, numpy, statsmodels, openpyxl
"""
from __future__ import annotations

import argparse
import sys
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import statsmodels.api as sm


# -----------------------------
# Helpers
# -----------------------------

def infer_date_column(df: pd.DataFrame) -> str:
    return df.columns[0]


def coerce_datetime(series: pd.Series) -> pd.Series:
    s = pd.to_datetime(series, errors="coerce")
    if s.isna().all():
        raise ValueError("Date column could not be parsed to datetime.")
    return s


def fill_zeros_with_eps(df: pd.DataFrame, frac: float = 0.5, floor: float = 1e-6) -> pd.DataFrame:
    """Replace exact zeros in each column with ε = max(floor, frac * min_positive).
    If a column has no positive values, use floor.
    """
    out = df.copy().astype(float)
    for c in out.columns:
        col = out[c]
        pos = col[col > 0]
        if len(pos) > 0:
            min_pos = float(pos.min())
            eps = max(floor, frac * min_pos)
        else:
            eps = floor
        out.loc[col == 0, c] = eps
    return out


def winsorize_df(df: pd.DataFrame, lower=0.025, upper=0.975) -> pd.DataFrame:
    ql = df.quantile(lower, interpolation="nearest")
    qh = df.quantile(upper, interpolation="nearest")
    return df.clip(lower=ql, upper=qh, axis=1)


def deseasonalize_df(df: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Remove weekday and month effects via OLS per series: y ~ const + weekday + month dummies.
    Base: Monday and January. Returns residuals.
    """
    X = pd.DataFrame(index=dates)
    X["const"] = 1.0
    for d in range(1, 7):  # Tue..Sun; Mon base
        X[f"dow_{d}"] = (dates.dayofweek == d).astype(int)
    for m in range(2, 13):  # Feb..Dec; Jan base
        X[f"m_{m}"] = (dates.month == m).astype(int)

    resid = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    for c in df.columns:
        y = df[c].astype(float)
        mask = y.notna()
        if mask.sum() < 10:
            resid[c] = y
            continue
        try:
            model = sm.OLS(y[mask], X.loc[mask]).fit()
            r = pd.Series(np.nan, index=df.index, dtype=float)
            r.loc[mask] = model.resid
        except Exception:
            r = y
        resid[c] = r
    return resid


def compute_log_diff(df: pd.DataFrame, mode: str = "strict", k: float = 1.0) -> pd.DataFrame:
    """Return Δ log SVI by row.
    - strict:   set S<=0 to NaN; use diff(log(S))
    - plus:     use diff(log(S + k)) with k>0 (default k=1.0)
    - eps:      add tiny ε_i per series and compute diff(log(S+ε_i))
    """
    S = df.astype(float).copy()
    if mode == "strict":
        S[S <= 0] = np.nan
        logv = np.log(S)
    elif mode == "plus":
        if k <= 0:
            raise ValueError("--log-add k must be > 0 for mode 'plus'.")
        logv = np.log(S + k)
    elif mode == "eps":
        for c in S.columns:
            col = S[c]
            med_pos = col[col > 0].median()
            eps = max(1e-8, 1e-6 * (med_pos if pd.notna(med_pos) else 1.0))
            S[c] = col + eps
        logv = np.log(S)
    else:
        raise ValueError("Unknown log mode: choose strict|plus|eps")
    return logv.diff()


def align_to_spx_dates(x_df: pd.DataFrame, spx_path: str, spx_date_col: Optional[str] = None) -> Tuple[pd.DataFrame, pd.Series, str]:
    spx = pd.read_excel(spx_path)
    if spx_date_col is None or spx_date_col not in spx.columns:
        spx_date_col = spx.columns[0]
    spx[spx_date_col] = coerce_datetime(spx[spx_date_col])
    spx = spx.set_index(spx_date_col).sort_index()

    y_col = "Log Returns"
    if y_col in spx.columns:
        y = spx[y_col].astype(float)
    else:
        cols = {c.lower(): c for c in spx.columns}
        log_alias = ["ret_log", "log_return", "logret", "log_returns", "ln_return", "ln_ret"]
        simple_alias = ["ret_simple", "simple_return", "return", "returns", "ret", "pct_return"]
        found = None
        for a in log_alias:
            if a in cols:
                found = cols[a]
                y = spx[found].astype(float)
                break
        if found is None:
            for a in simple_alias:
                if a in cols:
                    found = cols[a]
                    y = np.log1p(spx[found].astype(float))
                    break
        if found is None:
            price_alias = ["adj close", "adjclose", "adjusted close", "close", "close price", "price", "px_last"]
            pcol = None
            for a in price_alias:
                if a in cols:
                    pcol = cols[a]
                    break
            if pcol is None:
                numeric_cols = [c for c in spx.columns if np.issubdtype(spx[c].dtype, np.number)]
                if not numeric_cols:
                    raise ValueError("SPX file lacks returns or price columns.")
                pcol = numeric_cols[-1]
            pr = spx[pcol].astype(float)
            y = np.log(pr / pr.shift(1))
    y.name = y_col

    aligned = x_df.join(y, how="inner")
    X_aligned = aligned.drop(columns=[y_col])
    Y_aligned = aligned[y_col]
    return X_aligned, Y_aligned, y_col


def regress_tstat(x: pd.Series, y: pd.Series) -> float:
    df = pd.concat([x, y], axis=1).dropna()
    if df.shape[0] < 10:
        return np.nan
    X = sm.add_constant(df.iloc[:, 0].astype(float))
    model = sm.OLS(df.iloc[:, 1].astype(float), X).fit()
    if len(model.tvalues) >= 2:
        return float(model.tvalues[1])
    return np.nan


def semiannual_boundaries(index: pd.DatetimeIndex, min_months: int = 6) -> List[pd.Timestamp]:
    """Return boundary dates (last day of Jun/Dec present in index) starting after min_months of data."""
    idx = pd.DatetimeIndex(sorted(set(index)))
    start = idx.min()
    first_ok = (start + pd.DateOffset(months=min_months)).normalize()
    end = idx.max()
    boundaries = []
    years = range(start.year, end.year + 1)
    for y in years:
        for m, d in [(6, 30), (12, 31)]:
            b = pd.Timestamp(y, m, d)
            if b < first_ok or b > end:
                continue
            le = idx[idx <= b]
            if len(le) == 0:
                continue
            boundaries.append(le.max())
    return sorted(set(boundaries))


def tstats_and_fears_windowed(adjusted_raw: pd.DataFrame, y: pd.Series, top_k: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Compute expanding-window **window-standardized** t-stats at each semiannual boundary,
    and FEARS for the following window using the same window σ.

    adjusted_raw: Δlog(SVI) after winsorize/deseasonalize (no standardization yet)
    y: market log returns (aligned index)
    top_k: number of most-negative terms to select

    Returns: (tstats_df, selections_wide_df, fears_series)
    """
    common_idx = adjusted_raw.index.intersection(y.index)
    adjusted_raw = adjusted_raw.loc[common_idx]
    y = y.loc[common_idx]

    bounds = semiannual_boundaries(common_idx)
    cols = adjusted_raw.columns
    tstats_df = pd.DataFrame(index=cols)
    fears = pd.Series(index=common_idx, dtype=float)
    selections_cols = []

    for i, b in enumerate(bounds):
        hist_mask = (common_idx <= b)
        next_end = common_idx.max() if i == len(bounds) - 1 else bounds[i + 1]
        next_mask = (common_idx > b) & (common_idx <= next_end)

        # σ estimated *only* on history up to boundary
        sigma_b = adjusted_raw.loc[hist_mask].std(ddof=0)
        sigma_b.replace(0.0, np.nan, inplace=True)

        X_hist_std = adjusted_raw.loc[hist_mask].div(sigma_b, axis=1)
        colname = f"t_up_to_{b.date()}"
        tvals = {c: regress_tstat(X_hist_std[c], y.loc[hist_mask]) for c in cols}
        tseries = pd.Series(tvals, index=cols)
        tstats_df[colname] = tseries

        # Select K most negative
        selected = tseries.sort_values().head(min(top_k, tseries.notna().sum()))
        selections_cols.append(selected.rename(colname))

        # FEARS for following window using the SAME sigma_b
        if next_mask.any() and len(selected) > 0:
            X_next_std = adjusted_raw.loc[next_mask].div(sigma_b, axis=1)
            fears.loc[next_mask] = X_next_std[selected.index].mean(axis=1, skipna=True)

    selections_wide = pd.concat(selections_cols, axis=1) if selections_cols else pd.DataFrame()
    return tstats_df, selections_wide, fears


# -------- Full-sample selection helpers --------

def fullsample_tstats(adjusted_raw: pd.DataFrame, y: pd.Series) -> pd.Series:
    """
    Compute per-term t-stats **over the full aligned sample**.
    We standardize by full-sample σ to place regressors on comparable scales.
    """
    X = adjusted_raw.copy()
    sigma_full = X.std(ddof=0)
    sigma_full.replace(0.0, np.nan, inplace=True)
    X_std = X.div(sigma_full, axis=1)

    tvals = {c: regress_tstat(X_std[c], y) for c in X_std.columns}
    return pd.Series(tvals, index=X_std.columns, name="t_fullsample")


def fears_from_fixed_terms_windowed(adjusted_raw: pd.DataFrame, fixed_terms: List[str]) -> pd.Series:
    """
    Build FEARS using a **fixed set of terms** across the entire sample,
    with **window σ** (no-leak): within each Jun/Dec window, divide by σ
    estimated up to the boundary and average across fixed_terms.
    """
    idx = adjusted_raw.index
    bounds = semiannual_boundaries(idx)
    fears = pd.Series(index=idx, dtype=float)

    for i, b in enumerate(bounds):
        hist_mask = (idx <= b)
        next_end = idx.max() if i == len(bounds) - 1 else bounds[i + 1]
        next_mask = (idx > b) & (idx <= next_end)

        sigma_b = adjusted_raw.loc[hist_mask].std(ddof=0)
        sigma_b.replace(0.0, np.nan, inplace=True)
        if next_mask.any():
            X_next_std = adjusted_raw.loc[next_mask].div(sigma_b, axis=1)
            cols = [c for c in fixed_terms if c in X_next_std.columns]
            if cols:
                fears.loc[next_mask] = X_next_std[cols].mean(axis=1, skipna=True)

    return fears.rename("FEARS_fullsample_fixed")


# -----------------------------
# Main
# -----------------------------

def main():
    p = argparse.ArgumentParser(description="Replicate FEARS (Da–Engelberg–Gao, 2015) with no-leak standardization")
    p.add_argument("--input", required=True, help="Google Trends Excel (first col = dates; others = terms)")
    p.add_argument("--sheet", default=None)
    p.add_argument("--date-col", default=None)
    p.add_argument("--spx", required=True, help="S&P 500 Excel with 'Log Returns' or price column")
    p.add_argument("--spx-date-col", default=None)

    # Zero handling & log transform
    p.add_argument("--zero-fill", action="store_true", help="Replace exact zeros with small ε per series before log")
    p.add_argument("--zero-fill-frac", type=float, default=0.5, help="ε = max(floor, frac*min_positive) (default 0.5)")
    p.add_argument("--zero-fill-floor", type=float, default=1e-6, help="Lower bound for ε (default 1e-6)")
    p.add_argument("--log-mode", default="strict", choices=["strict", "plus", "eps"], help="Δlog mode: strict|plus|eps")
    p.add_argument("--log-add", type=float, default=1.0, help="k in log(S+k) for --log-mode plus")

    # Paper adjustments
    p.add_argument("--winsorize", action="store_true", help="Winsorize 2.5%/97.5% per series")
    p.add_argument("--deseasonalize", action="store_true", help="Weekday + month residualization")

    # Standardization control
    p.add_argument("--std-by-window", action="store_true", help="Use window-standardization (no look-ahead)")

    # Selection
    p.add_argument("--top-k", type=int, default=30)

    # Full-sample selection switch & outputs
    p.add_argument("--fullsample-topk", action="store_true",
                   help="Also compute full-sample t-stats and top-K list; optionally emit fixed-terms FEARS.")
    p.add_argument("--out-tstats-full", default="tstats_fullsample.xlsx")
    p.add_argument("--out-selections-full", default="selections_fullsample.xlsx")
    p.add_argument("--out-fears-full", default="fears_fullsample.xlsx")

    # Preset
    p.add_argument("--preset", default=None, choices=["deg2015", None],
                   help="Apply paper-like defaults with no-leak std & zero-fill")

    # Outputs (original)
    p.add_argument("--out-fears", default="fears_daily.xlsx")
    p.add_argument("--out-tstats", default="tstats_semiannual.xlsx")
    p.add_argument("--out-selections", default="selections_semiannual.xlsx")

    args = p.parse_args()

    if args.preset == "deg2015":
        if not args.winsorize:
            args.winsorize = True
        if not args.deseasonalize:
            args.deseasonalize = True
        if not args.std_by_window:
            args.std_by_window = True
        if not args.zero_fill:
            args.zero_fill = True
        # log-mode strict unless user overrides

    # 1) Load Trends
    xl = pd.ExcelFile(args.input)
    sheet_name = args.sheet if (args.sheet and args.sheet in xl.sheet_names) else xl.sheet_names[0]
    df = pd.read_excel(args.input, sheet_name=sheet_name)

    date_col = args.date_col or infer_date_column(df)
    dates = coerce_datetime(df[date_col])
    Xraw = df.drop(columns=[date_col])
    Xraw.index = dates
    Xraw = Xraw.sort_index()

    # 2) Zero-fill (optional) BEFORE log to avoid -inf in strict mode
    if args.zero_fill:
        Xraw = fill_zeros_with_eps(Xraw, frac=args.zero_fill_frac, floor=args.zero_fill_floor)

    # 3) Δ log (various modes)
    dlog = compute_log_diff(Xraw, mode=args.log_mode, k=args.log_add)

    # 4) Winsorize & deseasonalize
    work = dlog.copy()
    if args.winsorize:
        work = winsorize_df(work, 0.025, 0.975)
    if args.deseasonalize:
        work = deseasonalize_df(work, work.index)

    # 5) Drop all-null columns
    work = work.dropna(axis=1, how="all")

    # 6) Align to SPX (for regressions)
    X_for_reg, Y_for_reg, ycol = align_to_spx_dates(work, args.spx, args.spx_date_col)
    X_for_reg = X_for_reg[~X_for_reg.index.duplicated(keep="first")].sort_index()
    Y_for_reg = Y_for_reg[~Y_for_reg.index.duplicated(keep="first")].sort_index()

    # 7) Original: semiannual expanding-window t-stats + FEARS (no leak if chosen)
    if args.std_by_window:
        tstats, selections_wide, fears = tstats_and_fears_windowed(X_for_reg, Y_for_reg, args.top_k)
    else:
        # Legacy: full-sample σ standardization then semiannual selection
        sigma_full = X_for_reg.std(ddof=0)
        sigma_full.replace(0.0, np.nan, inplace=True)
        X_std_full = X_for_reg.div(sigma_full, axis=1)

        def expanding_tstats_full(Xs: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
            bounds = semiannual_boundaries(Xs.index)
            results = pd.DataFrame(index=Xs.columns)
            for b in bounds:
                mask = (Xs.index <= b)
                colname = f"t_up_to_{b.date()}"
                tvals = {c: regress_tstat(Xs.loc[mask, c], y.loc[mask]) for c in Xs.columns}
                results[colname] = pd.Series(tvals)
            return results

        tstats = expanding_tstats_full(X_std_full, Y_for_reg)
        selections_cols = []
        fears = pd.Series(index=X_std_full.index, dtype=float)
        bounds = semiannual_boundaries(X_std_full.index)
        for i, b in enumerate(bounds):
            next_end = X_std_full.index.max() if i == len(bounds) - 1 else bounds[i + 1]
            tcol = f"t_up_to_{b.date()}"
            s = tstats[tcol].dropna().sort_values().head(args.top_k)
            selections_cols.append(s.rename(tcol))
            mask_next = (X_std_full.index > b) & (X_std_full.index <= next_end)
            fears.loc[mask_next] = X_std_full.loc[mask_next, s.index].mean(axis=1, skipna=True)
        selections_wide = pd.concat(selections_cols, axis=1) if selections_cols else pd.DataFrame()

    # 8) Save original outputs
    tstats.to_excel(args.out_tstats, index=True)
    selections_wide.to_excel(args.out_selections, index=True)
    fears.name = "FEARS"
    fears.to_excel(args.out_fears)

    print(f"[OK] t-stats -> {args.out_tstats} (shape {tstats.shape})")
    print(f"[OK] selections -> {args.out_selections} (shape {selections_wide.shape})")
    print(f"[OK] FEARS -> {args.out_fears} (rows {fears.notna().sum()})")

    # 9) Full-sample top-K selection (and optional FEARS from fixed terms)
    if args.fullsample_topk:
        # full-sample t-stats (standardize by full-sample σ for comparability)
        t_full = fullsample_tstats(X_for_reg, Y_for_reg).to_frame()
        t_full.to_excel(args.out_tstats_full, index=True)

        # select K most negative
        topk_series = t_full["t_fullsample"].sort_values().head(min(args.top_k, t_full.shape[0]))
        sel_df = pd.DataFrame({"term": topk_series.index, "t_fullsample": topk_series.values})
        sel_df.to_excel(args.out_selections_full, index=False)

        # FEARS from fixed terms
        fixed_terms = list(topk_series.index)
        if args.std_by_window:
            fears_full = fears_from_fixed_terms_windowed(X_for_reg, fixed_terms)
        else:
            sigma_full = X_for_reg.std(ddof=0)
            sigma_full.replace(0.0, np.nan, inplace=True)
            X_std = X_for_reg.div(sigma_full, axis=1)
            cols = [c for c in fixed_terms if c in X_std.columns]
            fears_full = X_std[cols].mean(axis=1, skipna=True).rename("FEARS_fullsample_fixed")

        fears_full.to_excel(args.out_fears_full)
        print(f"[OK] full-sample t-stats -> {args.out_tstats_full} (rows {t_full.shape[0]})")
        print(f"[OK] full-sample selections -> {args.out_selections_full} (K={len(fixed_terms)})")
        print(f"[OK] FEARS (fixed terms) -> {args.out_fears_full} (rows {fears_full.notna().sum()})")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
