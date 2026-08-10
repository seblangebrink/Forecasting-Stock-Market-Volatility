#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nan_counts_by_column.py

Report NaN counts and proportions per column for an Excel (.xlsx) file.
Writes a CSV summary by default and (optionally) a plain-text report via --report.

Usage examples:
  python nan_counts_by_column.py --file combined_file_copy.xlsx
  python nan_counts_by_column.py --file combined_file_copy.xlsx --sheet 0 --output nan_counts.csv
  python nan_counts_by_column.py --file combined_file_copy.xlsx --sheet "Sheet1" --sort prop_nan --report nan_counts.txt
  python nan_counts_by_column.py --file combined_file_copy.xlsx --no-csv --report nan_counts.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, List

import pandas as pd


def load_sheet(path: Path, sheet: Optional[str|int]) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    if isinstance(df, dict):
        first_key = list(df.keys())[0]
        return df[first_key]
    return df


def build_report_text(filename: str, n_rows: int, sort_key: str, out_df: pd.DataFrame) -> str:
    lines = []
    lines.append(f"File: {filename}")
    lines.append(f"Rows: {n_rows}")
    lines.append(f"Sorted by: {sort_key}")
    lines.append("")
    lines.append("NaN counts by column:")
    for _, r in out_df.iterrows():
        lines.append(f"  - {r['column']}: {int(r['n_nan'])} NaNs "
                     f"({r['prop_nan']:.4f} of {int(r['n_rows'])} rows)")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="NaN counts by column for an Excel file")
    parser.add_argument("--file", required=True, help="Path to .xlsx file")
    parser.add_argument("--sheet", default=None, help="Sheet index (int) or name (str)")
    parser.add_argument("--output", default="nan_counts_by_column.csv", help="CSV output path")
    parser.add_argument("--sort", choices=["n_nan", "prop_nan", "column"], default="n_nan", help="Sort key")
    parser.add_argument("--report", default=None, help="Optional path to write a plain-text report (e.g., report.txt)")
    parser.add_argument("--no-csv", action="store_true", help="Do not write the CSV summary")
    args = parser.parse_args(argv)

    fpath = Path(args.file).expanduser().resolve()
    if not fpath.exists():
        print(f"[ERROR] File not found: {fpath}")
        return 2

    sheet = None
    if args.sheet is not None:
        try:
            sheet = int(args.sheet)
        except ValueError:
            sheet = args.sheet

    df = load_sheet(fpath, sheet)
    n_rows = len(df)
    n_nan = df.isna().sum()
    n_nonnull = df.notna().sum()
    prop_nan = (n_nan / n_rows).fillna(0.0) if n_rows > 0 else (n_nan * 0.0)

    out = (pd.DataFrame({
        "column": df.columns,
        "n_rows": n_rows,
        "n_nan": n_nan.values,
        "n_nonnull": n_nonnull.values,
        "prop_nan": prop_nan.values,
    }).sort_values(args.sort, ascending=False, kind="mergesort").reset_index(drop=True))

    # Build and print console report
    report_text = build_report_text(fpath.name, n_rows, args.sort, out)
    print(report_text, end="")

    # Optionally write TXT report
    if args.report:
        rpt_path = Path(args.report).expanduser().resolve()
        rpt_path.write_text(report_text, encoding="utf-8")
        print(f"Wrote TXT report: {rpt_path}")

    # Optionally write CSV
    if not args.no_csv:
        out_path = Path(args.output).expanduser().resolve()
        out.to_csv(out_path, index=False)
        print(f"Wrote CSV: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
