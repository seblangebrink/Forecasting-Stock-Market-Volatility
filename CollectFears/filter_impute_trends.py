#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
filter_impute_trends.py

Starting from a *wide* combined Google Trends file (like combined_file_copy.xlsx),
this script:

1. Computes, for each keyword column, the proportion of NaNs (prop_nan).
2. Keeps only columns with prop_nan <= THRESHOLD (default 0.30).
3. For each kept keyword series:
   - Treats **leading** NaNs (before the first non-missing observation) as true zeros.
   - Linearly interpolates **internal** gaps (NaNs between two non-missing points).
   - Leaves **trailing** NaNs (after the last non-missing observation) as NaN.
4. Writes:
   - A cleaned wide file with only kept keywords and imputed values.
   - CSVs listing **included** and **dropped** keywords with their NaN stats.

Usage examples:
  python3 filter_impute_trends.py --file combined_file_copy.xlsx
  python3 filter_impute_trends.py --file combined_from_trends.xlsx --threshold 0.30
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, List

import pandas as pd


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Filter keywords by NaN proportion and impute missing values."
    )
    parser.add_argument(
        "--file", required=True,
        help="Input wide Excel file (e.g., combined_file_copy.xlsx)"
    )
    parser.add_argument(
        "--sheet", default=None,
        help="Sheet index (int) or name (str). Default: first sheet"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.30,
        help="Maximum prop_nan to keep a keyword (default: 0.30)"
    )
    parser.add_argument(
        "--date-col", default="date",
        help="Date column name (default: 'date')"
    )
    parser.add_argument(
        "--output", default="combined_cleaned_prop_le_30.xlsx",
        help="Cleaned Excel output file"
    )
    parser.add_argument(
        "--csv", default=None,
        help="Optional cleaned CSV output"
    )
    parser.add_argument(
        "--included", default="included_keywords_prop_le_30.csv",
        help="CSV of included keywords"
    )
    parser.add_argument(
        "--dropped", default="dropped_keywords_prop_gt_30.csv",
        help="CSV of dropped keywords"
    )
    args = parser.parse_args(argv)

    # --- Load input file ---
    fpath = Path(args.file).expanduser().resolve()
    if not fpath.exists():
        print(f"[ERROR] File not found: {fpath}")
        return 2

    # parse sheet
    sheet = None
    if args.sheet is not None:
        try:
            sheet = int(args.sheet)
        except ValueError:
            sheet = args.sheet

    df = pd.read_excel(fpath, sheet_name=sheet)

    # --- Identify date column ---
    date_col = None
    for c in df.columns:
        cc = str(c).strip().lower()
        if cc == args.date_col.strip().lower() or cc in {"date", "datetime"}:
            date_col = c
            break
    if date_col is None:
        # fallback: assume first column is date
        date_col = df.columns[0]

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()

    # --- Compute NaN stats per column ---
    stats = []
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        n_rows = len(s)
        n_nan = int(s.isna().sum())
        prop_nan = float(n_nan / n_rows) if n_rows > 0 else 0.0
        stats.append({
            "keyword": col,
            "n_rows": n_rows,
            "n_nan": n_nan,
            "prop_nan": prop_nan
        })
    stats_df = pd.DataFrame(stats)

    # Split included vs dropped at threshold
    inc_df = stats_df[stats_df["prop_nan"] <= args.threshold].copy().reset_index(drop=True)
    drop_df = stats_df[stats_df["prop_nan"] > args.threshold].copy().reset_index(drop=True)

    included_keywords = inc_df["keyword"].tolist()
    print(f"Threshold: {args.threshold:.2f}")
    print(f"Included keywords: {len(included_keywords)}")
    print(f"Dropped keywords: {len(drop_df)}")

    # --- Impute series for included keywords only ---
    cleaned = df.copy()

    for col in included_keywords:
        s = pd.to_numeric(cleaned[col], errors="coerce")

        # If the entire series is NaN, leave it (but in practice this won't pass the threshold)
        if s.notna().sum() == 0:
            cleaned[col] = s
            continue

        # 1) Treat leading NaNs (before first non-NaN) as zeros
        first_valid = s.first_valid_index()
        if first_valid is not None:
            leading_mask = (s.index < first_valid) & s.isna()
            s.loc[leading_mask] = 0.0

        # 2) Linearly interpolate internal gaps
        # This fills NaNs between two observed points; trailing NaNs remain NaN
        s = s.interpolate(method="linear")

        cleaned[col] = s

    # Keep only included keywords
    cleaned = cleaned[included_keywords].copy()

    # --- Write cleaned outputs ---
    cleaned_out = cleaned.reset_index()
    # ensure first column is called 'date'
    if cleaned_out.columns[0].lower() not in {"date", "datetime"}:
        cleaned_out.rename(columns={cleaned_out.columns[0]: "date"}, inplace=True)

    out_xlsx = Path(args.output).expanduser().resolve()
    cleaned_out.to_excel(out_xlsx, index=False)
    print(f"Wrote cleaned Excel (kept {len(included_keywords)} keywords): {out_xlsx}")

    if args.csv:
        out_csv = Path(args.csv).expanduser().resolve()
        cleaned_out.to_csv(out_csv, index=False)
        print(f"Wrote cleaned CSV: {out_csv}")

    # --- Write lists of included / dropped terms ---
    inc_path = Path(args.included).expanduser().resolve()
    drop_path = Path(args.dropped).expanduser().resolve()
    inc_df.to_csv(inc_path, index=False)
    drop_df.to_csv(drop_path, index=False)
    print(f"Wrote included keywords CSV: {inc_path}")
    print(f"Wrote dropped keywords CSV: {drop_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
