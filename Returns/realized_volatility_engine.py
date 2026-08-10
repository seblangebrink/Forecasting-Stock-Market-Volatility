"""
realized_volatility_engine.py
--------------------------------
Compute rolling window *historical* volatility and forward-looking *realized* (co)volatility/variance
from an Excel of daily returns (or prices, with optional conversion).

Key outputs (each per window w in WINDOWS):
  Vol_{w}d_raw / Vol_{w}d_ann       -> rolling std over the last w observations (backward-looking)
  AggVol_{w}d_raw / AggVol_{w}d_ann -> sqrt(sum_{j=1..w} r_{t+j}^2) (forward-looking realized volatility)
  AggVar_{w}d_raw / AggVar_{w}d_ann -> sum_{j=1..w} r_{t+j}^2     (forward-looking realized variance)

Alignment:
  We align realized measures to the forecast origin by shifting **-w** rows so that
  the value on row t corresponds to the future block (t+1 ... t+w).

Annualization:
  Vol_*_ann     = Vol_*_raw     * sqrt(TRADING_DAYS)
  AggVol_*_ann  = AggVol_*_raw  * sqrt(TRADING_DAYS / w)
  AggVar_*_ann  = AggVar_*_raw  * (TRADING_DAYS / w)

Usage (CLI-style):
  python realized_volatility_engine.py --input Data.xlsx --windows 1 5 10 15 --sheet 0 --out out.xlsx

Dependencies:
  pip install pandas numpy openpyxl
"""

import argparse
import re
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# -------------------------------
# I/O & header handling utilities
# -------------------------------
def read_raw_no_header(path: str, sheet_name=0) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name, header=None)


def detect_header_row(df_raw: pd.DataFrame, max_scan_rows: int = 10) -> int:
    best_row, best_score = 0, -1e9
    for r in range(min(max_scan_rows, len(df_raw))):
        row = df_raw.iloc[r]
        str_mask = row.apply(lambda x: isinstance(x, str))
        num_strings = str_mask.sum()
        total = row.shape[0]
        contains_date_word = any(isinstance(x, str) and x.strip().lower() in
                                 ["date", "day", "time", "timestamp"] for x in row)
        contains_index_suffix = any(isinstance(x, str) and
                                    bool(re.search(r"\bindex\b$", str(x).strip(), flags=re.I)) for x in row)
        contains_many_strings = num_strings / max(total, 1) >= 0.5
        num_nans = row.isna().sum()

        score = 0
        score += 3 if contains_date_word else 0
        score += 2 if contains_index_suffix else 0
        score += 1 if contains_many_strings else 0
        score += -0.1 * num_nans
        idx_like = sum(1 for x in row if isinstance(x, str) and
                       (str(x).strip().endswith("Index") or re.match(r"^[A-Z]{2,5}(\s|$)", str(x).strip())))
        score += 0.2 * idx_like

        if score > best_score:
            best_score, best_row = score, r
    return best_row


def rebuild_from_header(df_raw: pd.DataFrame, header_row: int) -> pd.DataFrame:
    headers = df_raw.iloc[header_row].tolist()
    df = df_raw.iloc[header_row + 1:].copy()
    df.columns = [("Unnamed_" + str(i)) if pd.isna(h) else str(h).strip() for i, h in enumerate(headers)]
    df = df.dropna(how="all")

    # Ensure Date is first column
    date_like_cols = [c for c in df.columns if str(c).strip().lower() in ["date", "day", "time", "timestamp"]]
    date_col = date_like_cols[0] if date_like_cols else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[~df[date_col].isna()].sort_values(date_col)

    cols = [date_col] + [c for c in df.columns if c != date_col]
    df = df[cols]
    if date_col != "Date":
        df = df.rename(columns={date_col: "Date"})
    return df


def coerce_returns_frame(df: pd.DataFrame, min_numeric_ratio: float = 0.5) -> pd.DataFrame:
    """Keep Date + columns that are mostly numeric after cleaning '1,234.5' / '0.5%' strings."""
    out = pd.DataFrame({"Date": df["Date"]})
    for c in df.columns:
        if c == "Date":
            continue
        s = df[c].astype(str).str.replace(r"[,\s%]", "", regex=True).replace({"": np.nan})
        vals = pd.to_numeric(s, errors="coerce")
        if vals.notna().mean() >= min_numeric_ratio:
            out[c] = vals
    return out


def prices_to_returns(df_prices: pd.DataFrame, log: bool = False) -> pd.DataFrame:
    """
    Convert price columns to returns. If log=True, use log returns; else simple returns.
    """
    out = pd.DataFrame({"Date": df_prices["Date"]})
    for c in df_prices.columns:
        if c == "Date":
            continue
        p = pd.to_numeric(df_prices[c], errors="coerce")
        out[c] = np.log(p).diff() if log else p.pct_change()
    return out.dropna(subset=[c for c in out.columns if c != "Date"], how="all")


# -------------------------------
# Core computations
# -------------------------------
def compute_rolling_std_vol(returns_df: pd.DataFrame, windows: List[int],
                            trading_days: int = 252, annualize: bool = True,
                            set_std1d_nan: bool = True) -> Dict[int, pd.DataFrame]:
    """
    Backward-looking window standard deviation (historical volatility estimate).
    Not a forward-looking realized target.
    """
    out = {}
    work = returns_df.copy().sort_values("Date").set_index("Date")
    for w in windows:
        vol = pd.DataFrame(index=work.index)
        for col in work.columns:
            series = pd.to_numeric(work[col], errors="coerce").astype(float)
            if set_std1d_nan and w == 1:
                rv = pd.Series(index=series.index, dtype=float) * np.nan
            else:
                rv = series.rolling(window=w, min_periods=w).std(ddof=0)  # population std
            vol[col] = rv * np.sqrt(trading_days) if annualize else rv
        out[w] = vol.reset_index()
    return out


def compute_aggregated_realized_vol(returns_df: pd.DataFrame, windows: List[int],
                                    trading_days: int = 252, annualize: bool = True) -> Dict[int, pd.DataFrame]:
    """
    Aggregated realized volatility over w days: sqrt( sum_{j=1..w} r_{t+j}^2 ).
    Implemented via rolling sqrt-sum-squares on history; alignment handled separately.
    Annualization: multiply by sqrt(trading_days / w).
    """
    out = {}
    work = returns_df.copy().sort_values("Date").set_index("Date")
    for w in windows:
        vol = pd.DataFrame(index=work.index)
        for col in work.columns:
            series = pd.to_numeric(work[col], errors="coerce").astype(float)
            sumsq = (series ** 2).rolling(window=w, min_periods=w).sum()
            rv = np.sqrt(sumsq)
            vol[col] = rv * np.sqrt(trading_days / w) if annualize else rv
        out[w] = vol.reset_index()
    return out


def compute_aggregated_realized_variance(returns_df: pd.DataFrame, windows: List[int],
                                         trading_days: int = 252, annualize: bool = True) -> Dict[int, pd.DataFrame]:
    """
    Aggregated realized variance over w days: sum_{j=1..w} r_{t+j}^2
    Annualization: multiply by (trading_days / w).
    """
    out = {}
    work = returns_df.copy().sort_values("Date").set_index("Date")
    for w in windows:
        var_df = pd.DataFrame(index=work.index)
        for col in work.columns:
            series = pd.to_numeric(work[col], errors="coerce").astype(float)
            sumsq = (series ** 2).rolling(window=w, min_periods=w).sum()
            var_df[col] = sumsq * (trading_days / w) if annualize else sumsq
        out[w] = var_df.reset_index()
    return out


def align_to_origin_w(df: pd.DataFrame, w: int) -> pd.DataFrame:
    """
    Shift columns up by w rows so the value at t corresponds to realized (t+1...t+w).
    """
    out = df.copy()
    for c in out.columns:
        if c != "Date":
            out[c] = out[c].shift(-w)
    return out


# -------------------------------
# Pipeline
# -------------------------------
def run_pipeline(input_path: str,
                 sheet_name=0,
                 windows: Optional[List[int]] = None,
                 trading_days: int = 252,
                 annualize: bool = True,
                 set_std1d_nan: bool = True,
                 align_realized: bool = True,
                 export_variance: bool = True,
                 assume_input_is_returns: bool = True,
                 convert_prices_to_returns: bool = False,
                 use_log_returns: bool = False,
                 output_path: Optional[str] = None) -> str:
    windows = windows or [1, 5, 10, 15]

    # 1) Read & clean
    df_raw = read_raw_no_header(input_path, sheet_name=sheet_name)
    hdr = detect_header_row(df_raw, max_scan_rows=10)
    df_clean = rebuild_from_header(df_raw, hdr)

    # 2) Returns-like coercion OR price->return conversion
    if assume_input_is_returns and not convert_prices_to_returns:
        data = coerce_returns_frame(df_clean, min_numeric_ratio=0.5)
    else:
        # Treat all non-date columns as prices, convert to returns
        data = prices_to_returns(df_clean, log=use_log_returns)

    # Heuristic warning if some columns look like prices (median abs value > 1)
    price_like_cols = []
    for c in data.columns:
        if c == "Date":
            continue
        s = data[c].dropna()
        if not s.empty and s.abs().median() > 1.0:
            price_like_cols.append(c)
    if price_like_cols:
        print("WARNING: These columns look price-like (median |value| > 1). Convert to returns if needed:", price_like_cols)

    # 3) Compute metrics
    std_raw = compute_rolling_std_vol(data, windows, trading_days, annualize=False, set_std1d_nan=set_std1d_nan)
    std_ann = compute_rolling_std_vol(data, windows, trading_days, annualize=True, set_std1d_nan=set_std1d_nan)

    agg_vol_raw = compute_aggregated_realized_vol(data, windows, trading_days, annualize=False)
    agg_vol_ann = compute_aggregated_realized_vol(data, windows, trading_days, annualize=True)

    agg_var_raw = compute_aggregated_realized_variance(data, windows, trading_days, annualize=False) if export_variance else {}
    agg_var_ann = compute_aggregated_realized_variance(data, windows, trading_days, annualize=True)  if export_variance else {}

    # 4) Align realized targets to forecast origin (shift by -w)
    if align_realized:
        for w in windows:
            agg_vol_raw[w] = align_to_origin_w(agg_vol_raw[w], w)
            agg_vol_ann[w] = align_to_origin_w(agg_vol_ann[w], w)
            if export_variance:
                agg_var_raw[w] = align_to_origin_w(agg_var_raw[w], w)
                agg_var_ann[w] = align_to_origin_w(agg_var_ann[w], w)

    # 5) Save
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_path or f"hist_vol_with_agg_{ts}.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for w, dfw in std_raw.items():
            dfw.to_excel(writer, sheet_name=f"Vol_{w}d_raw", index=False)
        for w, dfw in std_ann.items():
            dfw.to_excel(writer, sheet_name=f"Vol_{w}d_ann", index=False)
        for w, dfw in agg_vol_raw.items():
            dfw.to_excel(writer, sheet_name=f"AggVol_{w}d_raw", index=False)
        for w, dfw in agg_vol_ann.items():
            dfw.to_excel(writer, sheet_name=f"AggVol_{w}d_ann", index=False)
        if export_variance:
            for w, dfw in agg_var_raw.items():
                dfw.to_excel(writer, sheet_name=f"AggVar_{w}d_raw", index=False)
            for w, dfw in agg_var_ann.items():
                dfw.to_excel(writer, sheet_name=f"AggVar_{w}d_ann", index=False)

    print("Saved:", out_path)
    return out_path


def _build_arg_parser():
    p = argparse.ArgumentParser(description="Compute historical & realized vol/var from returns (or prices).")
    p.add_argument("--input", required=True, help="Path to Excel file")
    p.add_argument("--sheet", default=0, help="Sheet index or name (default: 0)")
    p.add_argument("--windows", nargs="+", type=int, default=[1,5,10,15], help="Window sizes (default: 1 5 10 15)")
    p.add_argument("--trading-days", type=int, default=252, help="Annualization trading days (default: 252)")
    p.add_argument("--no-annualize", action="store_true", help="Disable annualization (not typical)")
    p.add_argument("--std1d-nan", action="store_true", help="Set Vol_1d_* to NaN (recommended)")
    p.add_argument("--no-align", action="store_true", help="Do not shift realized measures by -w")
    p.add_argument("--no-variance", action="store_true", help="Do not export AggVar_* sheets")
    p.add_argument("--assume-returns", action="store_true", help="Assume the input contains returns (default)")
    p.add_argument("--convert-prices", action="store_true", help="Convert price columns to returns first")
    p.add_argument("--log-returns", action="store_true", help="If converting prices, use log returns")
    p.add_argument("--output", default=None, help="Optional output path (.xlsx)")
    return p


if __name__ == "__main__":
    parser = _build_arg_parser()
    args = parser.parse_args()

    out = run_pipeline(
        input_path=args.input,
        sheet_name=args.sheet,
        windows=args.windows,
        trading_days=args.trading_days,
        annualize=not args.no_annualize,
        set_std1d_nan=args.std1d_nan,
        align_realized=not args.no_align,
        export_variance=not args.no_variance,
        assume_input_is_returns=True if args.assume_returns and not args.convert_prices else False,
        convert_prices_to_returns=True if args.convert_prices else False,
        use_log_returns=True if args.log_returns else False,
        output_path=args.output,
    )
    print(out)
