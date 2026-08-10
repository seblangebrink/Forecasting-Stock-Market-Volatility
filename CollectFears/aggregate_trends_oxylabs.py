#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aggregate_trends_oxylabs.py

Aggregate a directory of per-keyword Excel files (each with columns like
['date','interest','keyword']) into a single wide table: one row per date and one column per keyword,
values = interest.

Defaults:
- --dir    Trends_Oxylabs
- --sheet  interest_over_time
- --output combined_file_copy.xlsx
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, List
import sys
import pandas as pd


def find_col(df: pd.DataFrame, name: str) -> Optional[str]:
    tgt = name.strip().lower()
    for c in df.columns:
        cc = str(c).strip().lower().lstrip("\ufeff")
        if cc == tgt:
            return c
    return None


def read_keyword_series(path: Path,
                        sheet: Optional[str | int],
                        date_col_hint: str,
                        interest_col_hint: str,
                        keyword_col_hint: str,
                        dupe_agg: str = "mean"):
    """
    Read one per-keyword Excel and return:
      - kw: keyword name (column name in wide table)
      - s:  pd.Series indexed by date with interest values
    """
    try:
        df = pd.read_excel(path, sheet_name=sheet)
    except Exception as e:
        return None, None, f"ReadError: {type(e).__name__}: {e}"

    # If multiple sheets returned (sheet_name=None case), take the first.
    if isinstance(df, dict):
        first_key = list(df.keys())[0]
        df = df[first_key]

    date_col     = find_col(df, date_col_hint)     or find_col(df, "date")
    interest_col = find_col(df, interest_col_hint) or find_col(df, "interest")
    keyword_col  = find_col(df, keyword_col_hint)  or find_col(df, "keyword")

    if date_col is None or interest_col is None:
        return None, None, "Missing required columns ('date' and/or 'interest')"

    # Keyword: prefer column if present, otherwise filename stem
    if keyword_col is not None and df[keyword_col].notna().any():
        kw = str(df[keyword_col].dropna().astype(str).iloc[0]).strip()
    else:
        kw = path.stem.strip()

    dates = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    vals  = pd.to_numeric(df[interest_col], errors="coerce")

    tmp = pd.DataFrame({"date": dates, "interest": vals}).dropna(subset=["date"])

    # Aggregate duplicate dates within file
    if dupe_agg == "mean":
        tmp = tmp.groupby("date", as_index=True)["interest"].mean()
    elif dupe_agg == "first":
        tmp = tmp.groupby("date", as_index=True)["interest"].first()
    elif dupe_agg == "last":
        tmp = tmp.groupby("date", as_index=True)["interest"].last()
    else:
        return None, None, f"Invalid dupe_agg: {dupe_agg}"

    s = tmp.sort_index()
    s.name = kw
    return kw, s, None


def load_like_reference(path: Path):
    """
    Optional: load a reference combined file (e.g. an older combined_file_copy.xlsx)
    so we can align dates / columns. Not required for your new workflow, but kept
    for flexibility.
    """
    try:
        ref = pd.read_excel(path)
    except Exception:
        return None, None

    date_col = None
    for c in ref.columns:
        cc = str(c).strip().lower().lstrip("\ufeff")
        if cc in {"day", "date", "datetime"}:
            date_col = c
            break
    if date_col is None:
        date_col = ref.columns[0]

    ref[date_col] = pd.to_datetime(ref[date_col], errors="coerce").dt.normalize()
    ref = (
        ref.dropna(subset=[date_col])
           .drop_duplicates(subset=[date_col])
           .set_index(date_col)
           .sort_index()
    )
    ref_cols = pd.Index([c for c in ref.columns])
    return ref.index, ref_cols


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Aggregate per-keyword Trends_Oxylabs XLSX files into a wide combined table.\n"
            "Default directory: Trends_Oxylabs/"
        )
    )
    p.add_argument(
        "--dir",
        default="Trends_Oxylabs",
        help="Directory containing per-keyword .xlsx files (default: Trends_Oxylabs)",
    )
    p.add_argument("--pattern", default="*.xlsx", help="Glob pattern (default: *.xlsx)")
    p.add_argument("--recursive", action="store_true", help="Recurse into subfolders")
    p.add_argument(
        "--sheet",
        default="interest_over_time",
        help="Sheet index (int) or name (str). Default: 'interest_over_time'",
    )
    p.add_argument(
        "--date-col",
        default="date",
        help="Date column name hint in per-keyword files (default: 'date')",
    )
    p.add_argument(
        "--interest-col",
        default="interest",
        help="Interest column name hint (default: 'interest')",
    )
    p.add_argument(
        "--keyword-col",
        default="keyword",
        help="Keyword column name hint (default: 'keyword')",
    )
    p.add_argument(
        "--dupe-agg",
        choices=["mean", "first", "last"],
        default="mean",
        help="Aggregate duplicate dates within a file",
    )
    p.add_argument(
        "--output",
        default="combined_file_copy.xlsx",
        help="Excel output path (default: combined_file_copy.xlsx)",
    )
    p.add_argument(
        "--csv",
        default=None,
        help="Optional CSV output path (if not provided, only XLSX is written)",
    )
    p.add_argument(
        "--like",
        default=None,
        help="Path to a reference combined file to align columns/dates (optional)",
    )
    p.add_argument(
        "--align",
        choices=["none", "dates", "columns", "both"],
        default="none",
        help="If --like is given, choose how to align: dates, columns, both, or none",
    )
    p.add_argument(
        "--summary",
        default="combined_from_trends_summary.csv",
        help="Write a small NaN summary CSV (default: combined_from_trends_summary.csv)",
    )
    args = p.parse_args(argv)

    root = Path(args.dir).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        print(f"[ERROR] Directory not found: {root}", file=sys.stderr)
        return 2

    # Parse sheet argument (can be int or str)
    sheet = None
    if args.sheet is not None:
        try:
            sheet = int(args.sheet)
        except ValueError:
            sheet = args.sheet

    files = sorted(
        root.rglob(args.pattern) if args.recursive else root.glob(args.pattern)
    )
    files = [f for f in files if f.is_file() and f.suffix.lower() == ".xlsx"]
    if not files:
        print(f"[WARN] No .xlsx files found under: {root}", file=sys.stderr)

    wide = None
    errors = []

    for idx, f in enumerate(files, start=1):
        kw, s, err = read_keyword_series(
            f,
            sheet=sheet,
            date_col_hint=args.date_col,
            interest_col_hint=args.interest_col,
            keyword_col_hint=args.keyword_col,
            dupe_agg=args.dupe_agg,
        )
        if err is not None or s is None or kw is None:
            errors.append((f.name, err or "UnknownError"))
            continue

        if wide is None:
            wide = s.to_frame()
        else:
            wide = wide.join(s, how="outer")

        if idx % 50 == 0:
            print(f"...processed {idx} files", file=sys.stderr)

    if wide is None:
        print("[ERROR] No valid series loaded; aborting.", file=sys.stderr)
        return 3

    # Optional alignment to an existing combined file
    if args.like is not None and args.align != "none":
        ref_path = Path(args.like).expanduser().resolve()
        ref_dates, ref_cols = load_like_reference(ref_path)

        if args.align in {"dates", "both"} and ref_dates is not None:
            wide = wide.reindex(ref_dates)

        if args.align in {"columns", "both"} and ref_cols is not None:
            cols_in_ref = [c for c in ref_cols if c in wide.columns]
            extras = sorted([c for c in wide.columns if c not in ref_cols])
            wide = wide.reindex(columns=cols_in_ref + extras)

    wide = wide.sort_index()

    # Write Excel: index → column named 'Day' (to match your combined_file_copy.xlsx)
    out_xlsx = Path(args.output).expanduser().resolve()
    wide_out = wide.reset_index()
    if wide_out.columns[0] != "Day":
        wide_out.rename(columns={wide_out.columns[0]: "Day"}, inplace=True)

    try:
        wide_out.to_excel(out_xlsx, index=False)
        print(f"Wrote combined Excel: {out_xlsx}")
    except Exception as e:
        print(f"[ERROR] Failed writing Excel: {e}", file=sys.stderr)

    # Optional CSV
    if args.csv:
        out_csv = Path(args.csv).expanduser().resolve()
        try:
            wide_out.to_csv(out_csv, index=False)
            print(f"Wrote combined CSV: {out_csv}")
        except Exception as e:
            print(f"[ERROR] Failed writing CSV: {e}", file=sys.stderr)

    # NaN summary per keyword
    try:
        nn = wide.copy()
        prop_nan = nn.isna().mean(axis=0).rename("prop_nan")
        n_rows = pd.Series({c: nn.shape[0] for c in nn.columns}, name="n_rows")
        n_nan = (prop_nan * n_rows).round().astype(int).rename("n_nan")
        summary = pd.concat([n_rows, n_nan, prop_nan], axis=1)
        summary.index.name = "keyword"
        summary_out = Path(args.summary).expanduser().resolve()
        summary.reset_index().to_csv(summary_out, index=False)
        print(f"Wrote NaN summary: {summary_out}")
    except Exception as e:
        print(f"[WARN] Failed writing summary: {e}", file=sys.stderr)

    if errors:
        print("\nFiles with issues:", file=sys.stderr)
        for fname, msg in errors:
            print(f"  - {fname}: {msg}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
