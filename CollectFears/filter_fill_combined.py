#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
filter_fill_combined.py

Read a wide "combined" Excel (e.g., from aggregate_trends_oxylabs.py), compute per-column
NaN proportions, drop columns based on a threshold, then fill remaining NaNs with 0.
Writes a cleaned Excel/CSV and a keep/drop summary.

Default behavior:
- Keep columns with prop_nan ≤ threshold (drop columns with prop_nan > threshold).
- Protect the first column if it looks like 'date' (never dropped).
- Fill remaining NaNs with 0 (all non-date columns).

You can flip the behavior to "drop columns with prop_nan ≤ threshold" using --drop-le.

Usage:
  python3 filter_fill_combined.py --input combined_from_trends.xlsx --threshold 0.30 \
      --out-xlsx combined_filtered.xlsx --summary keep_drop_summary.csv

  # Drop columns with prop_nan ≤ threshold instead
  python3 filter_fill_combined.py --input combined_from_trends.xlsx --threshold 0.30 --drop-le

  # Also write CSV and a TXT report
  python3 filter_fill_combined.py --input combined_from_trends.xlsx --out-csv combined_filtered.csv \
      --report combined_filter_report.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, List, Tuple

import pandas as pd


def guess_date_col(df: pd.DataFrame) -> str:
    # Prefer a column named 'date' (case-insensitive), else take the first column
    for c in df.columns:
        if str(c).strip().lower().lstrip("\ufeff") in {"date", "datetime"}:
            return c
    return df.columns[0]


def build_report_text(threshold: float, drop_le: bool, date_col: str,
                      kept: list[str], dropped: list[str],
                      prop_series: pd.Series) -> str:
    lines = []
    logic = ("DROP if prop_nan ≤ {t:.2f}" if drop_le else "DROP if prop_nan > {t:.2f}").format(t=threshold)
    lines.append(f"Filter rule: {logic}")
    lines.append(f"Date column protected: {date_col}")
    lines.append("")
    lines.append(f"Kept columns ({len(kept)}):")
    for k in kept:
        if k == date_col: 
            continue
        lines.append(f"  - {k}: prop_nan={prop_series.get(k, float('nan')):.4f}")
    lines.append("")
    lines.append(f"Dropped columns ({len(dropped)}):")
    for d in dropped:
        lines.append(f"  - {d}: prop_nan={prop_series.get(d, float('nan')):.4f}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Filter columns by NaN proportion and fill remaining NaNs with 0.")
    p.add_argument("--input", required=True, help="Path to the wide combined Excel file (.xlsx)")
    p.add_argument("--threshold", type=float, default=0.30, help="NaN proportion threshold (default 0.30)")
    p.add_argument("--drop-le", action="store_true",
                   help="If set, DROP columns with prop_nan ≤ threshold (default is to drop > threshold)")
    p.add_argument("--out-xlsx", default="combined_filtered.xlsx", help="Output Excel file path")
    p.add_argument("--out-csv", default=None, help="Optional output CSV file path")
    p.add_argument("--summary", default="keep_drop_summary.csv", help="CSV summary of keep/drop decisions")
    p.add_argument("--report", default=None, help="Optional TXT report path")
    args = p.parse_args(argv)

    in_path = Path(args.input).expanduser().resolve()
    if not in_path.exists():
        print(f"[ERROR] File not found: {in_path}")
        return 2

    # Load
    df = pd.read_excel(in_path)
    date_col = guess_date_col(df)

    # Compute prop_nan for non-date columns
    non_date_cols = [c for c in df.columns if c != date_col]
    prop_nan = df[non_date_cols].isna().mean()

    # Decide keep/drop
    if args.drop_le:
        # DROP columns with prop_nan ≤ threshold, keep the rest
        to_drop = [c for c in non_date_cols if prop_nan.get(c, 0.0) <= args.threshold]
        to_keep = [c for c in df.columns if c not in to_drop]
    else:
        # DROP columns with prop_nan > threshold (keep ≤ threshold)
        to_drop = [c for c in non_date_cols if prop_nan.get(c, 0.0) > args.threshold]
        to_keep = [date_col] + [c for c in non_date_cols if c not in to_drop]

    # Apply keep/drop (always keep date_col)
    kept_cols = [date_col] + [c for c in to_keep if c != date_col]
    kept_cols = list(dict.fromkeys(kept_cols))  # de-dup preserve order
    dropped_cols = [c for c in df.columns if c not in kept_cols]

    df2 = df[kept_cols].copy()

    # Fill remaining NaNs with 0 in non-date columns
    for c in df2.columns:
        if c == date_col:
            continue
        df2[c] = df2[c].fillna(0)

    # Write outputs
    out_xlsx = Path(args.out_xlsx).expanduser().resolve()
    df2.to_excel(out_xlsx, index=False)
    print(f"Wrote cleaned Excel: {out_xlsx}")

    if args.out_csv:
        out_csv = Path(args.out_csv).expanduser().resolve()
        df2.to_csv(out_csv, index=False)
        print(f"Wrote cleaned CSV: {out_csv}")

    # Summary CSV
    import math
    rows = []
    for c in df.columns:
        if c == date_col:
            continue
        rows.append({
            "column": c,
            "prop_nan": float(prop_nan.get(c, math.nan)),
            "action": "kept" if c in kept_cols else "dropped",
        })
    summary_df = pd.DataFrame(rows).sort_values(["action","prop_nan","column"]).reset_index(drop=True)
    summary_out = Path(args.summary).expanduser().resolve()
    summary_df.to_csv(summary_out, index=False)
    print(f"Wrote summary CSV: {summary_out}")

    # Optional TXT report
    if args.report:
        rpt_path = Path(args.report).expanduser().resolve()
        txt = build_report_text(args.threshold, args.drop_le, date_col,
                                kept_cols, dropped_cols, prop_nan)
        rpt_path.write_text(txt, encoding="utf-8")
        print(f"Wrote TXT report: {rpt_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
