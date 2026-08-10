#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Merge SPX log returns, rolling GARCH params, macro factors, FEARS, and AWB factors
on a common Date index, restricted to the SPX sample between start/end dates.

Inputs (all .xlsx in the working directory, unless you give full paths):
  - SPX_log_returns.xlsx
        (Date, SPX_Price, SPX_log_return)
  - Rolling_GARCH_normal_const_SPX.xlsx
        (date, alpha1, beta1, omega, ...)
  - thesis data.xlsx
        (Start Date, CO1 Comdty, XAU Curncy, USYC3M10 Index, PCUSEQTR, VIX Index, ...)
  - fears_daily.xlsx
        (date column + FEARS)
  - awb_theme_factors_pca1.xlsx
        (Day, AWB_THEME_0, ..., AWB_THEME_6)

Output:
  - A single Excel file with columns:
      Date, SPX_log_return,
      alpha1, beta1, omega,
      CO1 Comdty, XAU Curncy, USYC3M10 Index, PCUSEQTR, VIX Index,
      FEARS,
      AWB_THEME_0 .. AWB_THEME_6

Usage example
-------------
python3.11 build_thesis_with_spx.py \
  --spx "SPX_log_returns.xlsx" \
  --garch "Rolling_GARCH_normal_const_SPX.xlsx" \
  --thesis "thesis data.xlsx" \
  --fears "fears_daily.xlsx" \
  --awb "awb_theme_factors_pca1.xlsx" \
  --out "thesis_merged_panel_2010_2019_normal_awbtheme.xlsx" \
  --start 2010-01-01 --end 2019-12-31
"""

import argparse
from pathlib import Path

import pandas as pd


# ---------------------------
# Argument parsing
# ---------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Merge SPX, GARCH, macro, FEARS, and AWB factors "
                    "on the SPX trading-day calendar."
    )
    p.add_argument("--spx", required=True,
                   help="Path to SPX_log_returns.xlsx")
    p.add_argument("--garch", required=True,
                   help="Path to Rolling_GARCH_*_const_SPX.xlsx")
    p.add_argument("--thesis", required=True,
                   help='Path to \"thesis data.xlsx\"')
    p.add_argument("--fears", required=True,
                   help="Path to fears_daily.xlsx")
    p.add_argument("--awb", required=True,
                   help="Path to awb_theme_factors_pca1.xlsx")
    p.add_argument("--out", required=True,
                   help="Output Excel file path")
    p.add_argument("--start", default="2010-01-01",
                   help="Start date (inclusive), default 2010-01-01")
    p.add_argument("--end", default="2019-12-31",
                   help="End date (inclusive), default 2019-12-31")
    return p.parse_args()


# ---------------------------
# Loader helpers
# ---------------------------

def load_spx(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    print(f"[INFO] Reading SPX data from: {path}")
    df = pd.read_excel(path, parse_dates=["Date"])

    for col in ["Date", "SPX_log_return"]:
        if col not in df.columns:
            raise ValueError(
                f"[SPX] Column '{col}' not found. "
                f"Available: {list(df.columns)}"
            )

    df["Date"] = pd.to_datetime(df["Date"])
    mask = (df["Date"] >= start) & (df["Date"] <= end)
    out = df.loc[mask, ["Date", "SPX_log_return"]].copy()

    print(f"[INFO] SPX rows in [{start.date()} .. {end.date()}]: {len(out)}")
    return out


def load_garch(path: Path) -> pd.DataFrame:
    """
    Load rolling GARCH parameters.

    Expected columns in the Excel file:
      - 'date'
      - 'alpha1'
      - 'beta1'
      - 'omega'

    Any additional columns (AIC, BIC, etc.) are ignored here.
    """
    print(f"[INFO] Reading GARCH data from: {path}")
    df = pd.read_excel(path, parse_dates=["date"])

    needed = ["date", "alpha1", "beta1", "omega"]
    for col in needed:
        if col not in df.columns:
            raise ValueError(
                f"[GARCH] Column '{col}' not found. "
                f"Available: {list(df.columns)}"
            )

    df = df.rename(columns={"date": "Date"})
    df["Date"] = pd.to_datetime(df["Date"])
    out = df[["Date", "alpha1", "beta1", "omega"]].copy()

    print(
        f"[INFO] GARCH rows: {len(out)} "
        f"(range {out['Date'].min().date()} .. {out['Date'].max().date()})"
    )
    return out


def load_thesis(path: Path) -> pd.DataFrame:
    print(f"[INFO] Reading thesis data from: {path}")
    df = pd.read_excel(path, parse_dates=["Start Date"])

    needed = [
        "Start Date",
        "CO1 Comdty",
        "XAU Curncy",
        "USYC3M10 Index",
        "PCUSEQTR",
        "VIX Index",
    ]
    for col in needed:
        if col not in df.columns:
            raise ValueError(
                f"[THESIS] Column '{col}' not found. "
                f"Available: {list(df.columns)}"
            )

    df = df.rename(columns={"Start Date": "Date"})
    df["Date"] = pd.to_datetime(df["Date"])
    out = df[
        ["Date", "CO1 Comdty", "XAU Curncy",
         "USYC3M10 Index", "PCUSEQTR", "VIX Index"]
    ].copy()

    print(
        f"[INFO] Thesis rows: {len(out)} "
        f"(range {out['Date'].min().date()} .. {out['Date'].max().date()})"
    )
    return out


def load_fears(path: Path) -> pd.DataFrame:
    print(f"[INFO] Reading FEARS data from: {path}")
    df = pd.read_excel(path)

    if "FEARS" not in df.columns:
        raise ValueError(
            f"[FEARS] Column 'FEARS' not found. "
            f"Available: {list(df.columns)}"
        )

    # Try to find a date column
    date_col = None
    for cand in ["Date", "Day", "Start Date", "Unnamed: 0"]:
        if cand in df.columns:
            date_col = cand
            break
    if date_col is None:
        # Fallback: assume first column holds dates
        date_col = df.columns[0]

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.rename(columns={date_col: "Date"})
    out = df[["Date", "FEARS"]].copy()

    print(
        f"[INFO] FEARS rows: {len(out)} "
        f"(range {out['Date'].min().date()} .. {out['Date'].max().date()})"
    )
    return out


def load_awb(path: Path) -> pd.DataFrame:
    """
    Load AWB theme factors.

    Expected structure:
      - 'Day' column with dates
      - Columns such as 'AWB_THEME_0', 'AWB_THEME_1', ..., 'AWB_THEME_6'
    """
    print(f"[INFO] Reading AWB factors from: {path}")
    df = pd.read_excel(path, parse_dates=["Day"])

    if "Day" not in df.columns:
        raise ValueError(
            f"[AWB] Column 'Day' not found. Available: {list(df.columns)}"
        )

    # Pick up all AWB theme columns (e.g. AWB_THEME_0..6)
    awb_cols = [c for c in df.columns if c.startswith("AWB")]
    if not awb_cols:
        raise ValueError(
            "[AWB] No columns starting with 'AWB' found. "
            f"Available: {list(df.columns)}"
        )

    df = df.rename(columns={"Day": "Date"})
    df["Date"] = pd.to_datetime(df["Date"])
    out = df[["Date"] + awb_cols].copy()

    print(
        f"[INFO] AWB rows: {len(out)} "
        f"(range {out['Date'].min().date()} .. {out['Date'].max().date()})"
    )
    print(f"[INFO] AWB columns included: {awb_cols}")
    return out


# ---------------------------
# Main
# ---------------------------

def main():
    args = parse_args()

    spx_path = Path(args.spx)
    garch_path = Path(args.garch)
    thesis_path = Path(args.thesis)
    fears_path = Path(args.fears)
    awb_path = Path(args.awb)
    out_path = Path(args.out)

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    # Load all components
    spx = load_spx(spx_path, start, end)
    garch = load_garch(garch_path)
    thesis = load_thesis(thesis_path)
    fears = load_fears(fears_path)
    awb = load_awb(awb_path)

    # Merge everything on the SPX trading-day calendar
    merged = spx.merge(garch, on="Date", how="left")
    merged = merged.merge(thesis, on="Date", how="left")
    merged = merged.merge(fears, on="Date", how="left")
    merged = merged.merge(awb, on="Date", how="left")

    merged = merged.sort_values("Date").reset_index(drop=True)

    print(f"[INFO] Final merged shape: {merged.shape}")
    print("[INFO] Head of merged data:")
    print(merged.head())

    # Write to Excel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_excel(out_path, index=False)
    print(f"[OK] Written merged panel to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
