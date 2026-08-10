#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nan_proportion_oxylabs.py

Scan a directory of .xlsx files (e.g., "Trends_Oxylabs") and compute, for each file,
the proportion of NaNs under the "interest" column. Outputs a CSV summary and prints
a console report. Also reports a weighted overall NaN proportion across all rows/files.

Usage examples:
  python nan_proportion_oxylabs.py --dir Trends_Oxylabs
  python nan_proportion_oxylabs.py --dir Trends_Oxylabs --pattern "*.xlsx" --recursive
  python nan_proportion_oxylabs.py --dir Trends_Oxylabs --sheet 0 --output summary.csv

Notes:
- Case-insensitive match for the "interest" column.
- Coerces non-numeric values to NaN before computing proportions.
- Safely handles files without an "interest" column and logs an error.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, List, Dict, Any

import pandas as pd


@dataclass
class FileResult:
    file: str
    sheet: str
    n_rows: int
    n_nonnull: int
    n_nan: int
    prop_nan: float
    keyword_sample: Optional[str] = None
    error: Optional[str] = None


def find_interest_column(columns: List[str]) -> Optional[str]:
    """
    Return the exact column name from `columns` that matches 'interest' case-insensitively,
    stripping whitespace and BOMs.
    """
    for c in columns:
        c_clean = c.strip().lower().lstrip("\ufeff")
        if c_clean == "interest":
            return c
    return None


def safe_to_numeric(series: pd.Series) -> pd.Series:
    """
    Convert a series to numeric, coercing errors to NaN. Works if the column already
    contains numeric or string representations of numbers.
    """
    try:
        return pd.to_numeric(series, errors="coerce")
    except Exception:
        # As a fallback, try replacing commas and spaces
        return pd.to_numeric(series.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def process_file(path: Path, sheet: Optional[str | int]) -> FileResult:
    try:
        # Read the sheet. If sheet is None, pandas reads the first sheet by default.
        df = pd.read_excel(path, sheet_name=sheet)
        # If multiple sheets were returned (dict), pick the first unless user specified a name
        if isinstance(df, dict):
            if sheet is None:
                first_key = list(df.keys())[0]
                df = df[first_key]
                sheet_name_used = str(first_key)
            else:
                # If user passed a name/index that resulted in dict, just pick the first
                # (this is a rare edge, but we guard anyway)
                first_key = list(df.keys())[0]
                df = df[first_key]
                sheet_name_used = str(first_key)
        else:
            # Try to infer a sheet name for logging
            sheet_name_used = str(sheet) if sheet is not None else "(first)"

        # Identify the "interest" column name
        interest_col = find_interest_column([str(c) for c in df.columns])
        if interest_col is None:
            return FileResult(
                file=str(path.name),
                sheet=sheet_name_used,
                n_rows=len(df),
                n_nonnull=0,
                n_nan=len(df),
                prop_nan=1.0 if len(df) > 0 else 0.0,
                keyword_sample=str(df.get("keyword", pd.Series(dtype=str)).dropna().astype(str).head(1).tolist()[0]) if "keyword" in df.columns and not df["keyword"].dropna().empty else None,
                error='Missing "interest" column',
            )

        # Coerce to numeric and compute NaNs
        s = safe_to_numeric(df[interest_col])
        n_rows = len(s)
        n_nonnull = int(s.notna().sum())
        n_nan = int(s.isna().sum())
        prop_nan = float(n_nan / n_rows) if n_rows > 0 else 0.0

        # Grab a sample keyword for context (optional)
        keyword_sample = None
        if "keyword" in df.columns:
            kw_series = df["keyword"].dropna().astype(str)
            if not kw_series.empty:
                keyword_sample = kw_series.iloc[0][:120]  # cap length

        return FileResult(
            file=str(path.name),
            sheet=sheet_name_used,
            n_rows=n_rows,
            n_nonnull=n_nonnull,
            n_nan=n_nan,
            prop_nan=prop_nan,
            keyword_sample=keyword_sample,
            error=None,
        )

    except Exception as e:
        return FileResult(
            file=str(path.name),
            sheet=str(sheet) if sheet is not None else "(first)",
            n_rows=0,
            n_nonnull=0,
            n_nan=0,
            prop_nan=0.0,
            keyword_sample=None,
            error=f"{type(e).__name__}: {e}",
        )


def gather_files(directory: Path, pattern: str, recursive: bool) -> List[Path]:
    if recursive:
        return sorted(directory.rglob(pattern))
    return sorted(directory.glob(pattern))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compute NaN proportions in 'interest' column for XLSX files.")
    parser.add_argument("--dir", required=True, help="Directory containing .xlsx files (e.g., Trends_Oxylabs).")
    parser.add_argument("--pattern", default="*.xlsx", help="Glob pattern for files (default: *.xlsx).")
    parser.add_argument("--recursive", action="store_true", help="Recurse into subdirectories.")
    parser.add_argument("--sheet", default=None,
                        help="Sheet name or index to read (default: first sheet). Use integer for index, string for name.")
    parser.add_argument("--output", default="nan_proportion_summary.csv", help="CSV file to write results.")
    args = parser.parse_args(argv)

    directory = Path(args.dir).expanduser().resolve()
    if not directory.exists() or not directory.is_dir():
        print(f"[ERROR] Directory not found or not a directory: {directory}", file=sys.stderr)
        return 2

    # Parse sheet parameter (int or str or None)
    sheet_param: Optional[str | int]
    if args.sheet is None:
        sheet_param = None
    else:
        try:
            sheet_param = int(args.sheet)
        except ValueError:
            sheet_param = args.sheet  # treat as string sheet name

    files = gather_files(directory, args.pattern, args.recursive)
    if not files:
        print(f"[WARN] No files matched pattern '{args.pattern}' in {directory}", file=sys.stderr)

    results: List[FileResult] = []
    for p in files:
        if p.is_file() and p.suffix.lower() in (".xlsx",):
            res = process_file(p, sheet=sheet_param)
            results.append(res)

    # Assemble DataFrame
    rows: List[Dict[str, Any]] = [asdict(r) for r in results]
    df = pd.DataFrame(rows,
                      columns=["file", "sheet", "n_rows", "n_nonnull", "n_nan", "prop_nan", "keyword_sample", "error"])

    # Compute weighted overall proportion
    total_rows = int(df["n_rows"].sum()) if not df.empty else 0
    total_nan = int(df["n_nan"].sum()) if not df.empty else 0
    overall_prop = (total_nan / total_rows) if total_rows > 0 else 0.0

    # Print console report
    print("\nPer-file NaN proportions in 'interest':")
    if df.empty:
        print("  (no results)")
    else:
        for _, r in df.iterrows():
            fname = r["file"]
            prop = r["prop_nan"]
            nan_ct = r["n_nan"]
            n_rows = r["n_rows"]
            err = r["error"]
            if pd.isna(prop):
                prop_str = "n/a"
            else:
                prop_str = f"{prop:.4f} ({nan_ct}/{n_rows})"
            if pd.isna(err) or err is None or err == "":
                print(f"  - {fname}: {prop_str}")
            else:
                print(f"  - {fname}: {prop_str}  [ERROR: {err}]")

    print("\nWeighted overall NaN proportion across all rows/files: "
          f"{overall_prop:.4f} ({total_nan}/{total_rows})")

    # Write CSV
    out_path = Path(args.output).expanduser().resolve()
    df.to_csv(out_path, index=False)
    print(f"\nWrote summary to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
