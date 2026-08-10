#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prep_svi_0p8.py

- Input:  combined_file_copy.xlsx  (columns: Day, 1-Day Expected Shortfall, SVI terms)
- Window: 2014-01-01 to 2023-06-01 (inclusive)
- Step 1: Compute non-missing coverage per term in the window.
          Keep terms with prop_non_na >= 0.8, drop the rest.
- Step 2: For KEPT terms ONLY, handle missing values as:
          * Leading NaNs (before first observed value): set to 0
          * Trailing NaNs (after last observed value): set to 0
          * Internal NaNs: linear interpolation
- Step 3: Write:
          * svi_coverage_report_0p8.xlsx  (full appendix-ready coverage table)
          * svi_terms_kept_0p8.txt        (one term per line)
          * svi_terms_dropped_0p8.txt     (one term per line)
          * combined_filtered.xlsx
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

# ========= CONFIG =========
INPUT_FILE = "combined_file_copy.xlsx"
START_DATE = "2010-01-01"
END_DATE   = "2019-12-31"   # stop here due to large missing chunk afterwards
THRESHOLD  = 0.80

COVERAGE_REPORT_FILE = "svi_coverage_report_0p8.xlsx"
TERMS_KEPT_FILE      = "svi_terms_kept_0p8.txt"
TERMS_DROPPED_FILE   = "svi_terms_dropped_0p8.txt"
OUTPUT_DATA_FILE     = "combined_filtered.xlsx"
# ==========================


def fill_svi_series(s: pd.Series) -> pd.Series:
    """
    Apply your missing-data rule to a single SVI series:
    - Leading NaNs -> 0
    - Trailing NaNs -> 0
    - Internal NaNs -> linear interpolation
    """
    s = s.copy()
    if s.notna().sum() == 0:
        # All missing: nothing to interpolate; leave as is
        return s

    idx = s.index
    first_valid = s.first_valid_index()
    last_valid = s.last_valid_index()

    first_pos = idx.get_loc(first_valid)
    last_pos = idx.get_loc(last_valid)

    # 1) Leading NaNs (before first_valid) -> 0
    if first_pos > 0:
        leading_idx = idx[:first_pos]
        s.loc[leading_idx] = s.loc[leading_idx].fillna(0)

    # 2) Trailing NaNs (after last_valid) -> 0
    if last_pos < len(idx) - 1:
        trailing_idx = idx[last_pos + 1:]
        s.loc[trailing_idx] = s.loc[trailing_idx].fillna(0)

    # 3) Internal NaNs -> linear interpolation between first_valid and last_valid
    inside_idx = idx[first_pos:last_pos + 1]
    s.loc[inside_idx] = s.loc[inside_idx].interpolate(
        method="linear",
        limit_direction="both"
    )

    # Safety net: if anything is still NaN, set to 0
    s = s.fillna(0)

    return s


def main() -> None:
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # ---- Load and restrict window ----
    df = pd.read_excel(input_path)
    if "Day" not in df.columns:
        raise KeyError("Expected a 'Day' column in the input file.")

    df["Day"] = pd.to_datetime(df["Day"])
    mask = (df["Day"] >= START_DATE) & (df["Day"] <= END_DATE)
    df_win = df.loc[mask].copy()

    base_cols = ["Day", "1-Day Expected Shortfall"]
    for col in base_cols:
        if col not in df_win.columns:
            raise KeyError(f"Expected column '{col}' in the input file.")

    svi_cols = [c for c in df_win.columns if c not in base_cols]
    n_days = df_win.shape[0]

    # ---- Coverage calculation ----
    non_na_counts = df_win[svi_cols].notna().sum(axis=0)
    prop_non_na = non_na_counts / float(n_days)

    coverage = (
        pd.DataFrame({
            "term": svi_cols,
            "n_total_days_window": n_days,
            "n_non_na": non_na_counts,
            "prop_non_na": prop_non_na,
        })
        .assign(keep_0p8=lambda d: d["prop_non_na"] >= THRESHOLD)
        .sort_values("term")
    )

    # Write full coverage report for appendix
    coverage.to_excel(COVERAGE_REPORT_FILE, index=False)

    # Lists of kept vs dropped terms
    keep_terms = coverage.loc[coverage["keep_0p8"], "term"].tolist()
    drop_terms = coverage.loc[~coverage["keep_0p8"], "term"].tolist()

    Path(TERMS_KEPT_FILE).write_text("\n".join(keep_terms), encoding="utf-8")
    Path(TERMS_DROPPED_FILE).write_text("\n".join(drop_terms), encoding="utf-8")

    print(f"Window: {START_DATE} to {END_DATE} (n_days = {n_days})")
    print(f"Threshold: {THRESHOLD:.2f}")
    print(f"Terms kept:   {len(keep_terms)}")
    print(f"Terms dropped:{len(drop_terms)}")
    print(f"Coverage report: {COVERAGE_REPORT_FILE}")
    print(f"Kept terms list: {TERMS_KEPT_FILE}")
    print(f"Dropped terms list: {TERMS_DROPPED_FILE}")

    # ---- Build filtered, imputed dataset ----
    out = df_win[base_cols].copy()
    out = out.join(df_win[keep_terms])

    # Apply missing-data rule per SVI term
    for col in keep_terms:
        out[col] = fill_svi_series(out[col])

    out.to_excel(OUTPUT_DATA_FILE, index=False)
    print(f"Filtered + imputed data written to: {OUTPUT_DATA_FILE}")


if __name__ == "__main__":
    main()
