#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Split combined Oxylabs Trends file into per-term Excel files.

- Input:  combined_file_copy.xlsx (wide format: 'Day' + one column per term)
- Output: Trends_Oxylabs/<term>.xlsx for each term column
         Sheet name: 'interest_over_time'
         Columns: date, interest, keyword
"""

import os
import re
import pandas as pd

# ========= USER CONFIG =========
COMBINED_FILE = "combined_file_copy.xlsx"
OUTPUT_DIR    = "Trends_Oxylabs"
DATE_COL      = "Day"     # date column name in the combined file
SHEET_NAME    = "interest_over_time"
# ===============================


def safe_filename(name: str, maxlen: int = 120) -> str:
    """Sanitize term to be a safe filename, similar to the Oxylabs script."""
    name = name.strip()
    name = re.sub(r"[\\/:*?\"<>|]", "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    return (name[:maxlen]).rstrip(" .")


def main():
    assert os.path.exists(COMBINED_FILE), f"Combined file not found: {COMBINED_FILE}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading combined file: {COMBINED_FILE}")
    df = pd.read_excel(COMBINED_FILE, sheet_name=0)

    assert DATE_COL in df.columns, f"Date column '{DATE_COL}' not found in file."

    # Normalise date column
    date_series = pd.to_datetime(df[DATE_COL], errors="coerce")
    if date_series.isna().all():
        raise ValueError(f"Could not parse any dates from column '{DATE_COL}'")
    df[DATE_COL] = date_series.dt.date

    term_columns = [c for c in df.columns if c != DATE_COL]
    print(f"Found {len(term_columns)} term columns.")

    for term in term_columns:
        series = df[term]

        # Skip terms that are completely empty
        if series.notna().sum() == 0:
            print(f"[{term}] All NaN; skipping.")
            continue

        out_df = pd.DataFrame({
            "date": df[DATE_COL],
            "interest": series.astype(float),
            "keyword": term
        })

        # Optionally drop rows where interest is NaN
        out_df = out_df.dropna(subset=["interest"])

        if out_df.empty:
            print(f"[{term}] No non-NaN observations; skipping.")
            continue

        fname = f"{safe_filename(term)}.xlsx"
        out_path = os.path.join(OUTPUT_DIR, fname)

        with pd.ExcelWriter(out_path, engine="openpyxl") as xl:
            out_df.to_excel(xl, sheet_name=SHEET_NAME, index=False)

        print(f"[{term}] → {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
