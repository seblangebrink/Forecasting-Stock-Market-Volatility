#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-
"""
build_multi_horizon_table.py
============================

Builds Table 10 / Table 11 style multi-horizon loss tables for MLP and
XGBoost, and saves them to an Excel workbook.

Layout per sheet (MLP / XGB)
----------------------------
Rows:    Blocks B0–B3
Columns: Horizon 5  (QLIKE, MSE),
         Horizon 10 (QLIKE, MSE),
         Horizon 15 (QLIKE, MSE),
         Horizon 20 (QLIKE, MSE)

For each (Horizon, Loss) column, the block with the *lowest* loss is
formatted in bold.

Assumptions
-----------
Working directory:
    .../Coding/Models/Multiple_Horizon_Table/

Input directories (defaults):
    ../MLP/Output/MLP_forecasts
    ../Xgboost/Output/XGB_forecasts

Expected summary files:
    MLP:
        h=5  : summary_Bk_mlp.csv
        h>5  : summary_Bk_h{h}_mlp.csv
    XGBoost:
        h=5  : summary_Bk_xgb.csv
        h>5  : summary_Bk_h{h}_xgb.csv

Each summary file must contain at least:
    algo, block, horizon, MSE, and either QLIKE_var or QLIKE.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Dict

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def build_summary_path(algo: str, base_dir: Path, block: str, horizon: int) -> Path:
    """
    Construct the expected summary CSV path for a given algorithm, block, and horizon.
    """
    h = int(horizon)
    algo_lower = algo.lower()

    if algo_lower in {"xgboost", "xgb"}:
        if h == 5:
            name = f"summary_{block}_xgb.csv"
        else:
            name = f"summary_{block}_h{h}_xgb.csv"
    elif algo_lower == "mlp":
        if h == 5:
            name = f"summary_{block}_mlp.csv"
        else:
            name = f"summary_{block}_h{h}_mlp.csv"
    else:
        raise ValueError(f"Unknown algo '{algo}'. Expected 'XGBoost' or 'MLP'.")

    return base_dir / name


def collect_summaries(
    xgb_dir: Path,
    mlp_dir: Path,
    blocks: List[str],
    horizons: List[int],
    strict: bool = False,
) -> pd.DataFrame:
    """
    Read all summary_*.csv files for XGB + MLP into a single long DataFrame.
    """
    records = []

    for algo, base in [("XGBoost", xgb_dir), ("MLP", mlp_dir)]:
        for blk in blocks:
            for h in horizons:
                path = build_summary_path(algo, base, blk, h)
                if not path.exists():
                    msg = f"[WARNING] Missing summary file for {algo} {blk} h={h}: {path}"
                    if strict:
                        raise FileNotFoundError(msg)
                    else:
                        print(msg)
                        continue

                df = pd.read_csv(path)
                if df.empty:
                    print(f"[WARNING] Empty summary file: {path}")
                    continue

                row = df.iloc[0].copy()
                row["algo"] = algo
                row["block"] = blk
                row["horizon"] = int(h)
                records.append(row)

    if not records:
        raise RuntimeError("No summary records collected. Check directories / file names.")

    out = pd.DataFrame(records)
    return out


def detect_qlike_column(df_all: pd.DataFrame) -> str:
    """
    Determine which column name to use for QLIKE (QLIKE_var vs QLIKE).
    """
    if "QLIKE_var" in df_all.columns:
        return "QLIKE_var"
    if "QLIKE" in df_all.columns:
        return "QLIKE"
    raise KeyError("Neither 'QLIKE_var' nor 'QLIKE' found in summary DataFrame.")


def make_family_block_panel_wide(
    df_all: pd.DataFrame,
    family: str,
    blocks: List[str],
    horizons: List[int],
    metric_map: Dict[str, str],
) -> pd.DataFrame:
    """
    Build a wide table for a single model family (MLP or XGBoost):

        index  = blocks B0–B3
        columns (MultiIndex) =
            (Horizon 5, QLIKE), (Horizon 5, MSE),
            (Horizon 10, QLIKE), (Horizon 10, MSE), ...

    Rows are blocks and columns are horizon × loss pairs.

    Values are exported as TEXT, so Excel cannot change '.' into ','.
    QLIKE entries with very large magnitude are shown in scientific
    notation with three decimals; everything else is shown with
    fixed-point three decimals.
    """
    fam_df = df_all[df_all["algo"] == family].copy()
    blocks = list(blocks)
    horizons_sorted = sorted(set(horizons))

    # MultiIndex columns: (Horizon 5, QLIKE), (Horizon 5, MSE), ...
    tuples = []
    for h in horizons_sorted:
        for alias in metric_map.keys():  # e.g. "QLIKE", "MSE"
            tuples.append((f"Horizon {h}", alias))

    cols = pd.MultiIndex.from_tuples(tuples, names=["Horizon", "Loss"])

    panel = pd.DataFrame(index=blocks, columns=cols, dtype=float)

    for blk in blocks:
        for h in horizons_sorted:
            for alias, col_name in metric_map.items():
                mask = (fam_df["block"] == blk) & (fam_df["horizon"] == h)
                vals = fam_df.loc[mask, col_name]
                val = vals.iloc[0] if not vals.empty else pd.NA
                panel.loc[blk, (f"Horizon {h}", alias)] = val

    # No visible header names
    panel.index.name = None
    panel.columns.names = ["", ""]

    # ----- NEW: format as text (3 decimals), with sci-notation for big QLIKE -----
    formatted = panel.copy().astype(object)

    # threshold above which QLIKE is considered "huge"
    HUGE_THRESHOLD = 1e4

    for (h_label, loss_label) in formatted.columns:
        col = formatted[(h_label, loss_label)]

        def _fmt(x, loss=loss_label):
            if pd.isna(x):
                return ""
            try:
                v = float(x)
            except Exception:
                return ""

            if loss == "QLIKE" and abs(v) >= HUGE_THRESHOLD:
                # scientific notation, three decimals in mantissa
                return f"{v:.3e}"
            else:
                # standard fixed-point with three decimals
                return f"{v:.3f}"

        formatted[(h_label, loss_label)] = col.map(_fmt)

    return formatted



def bold_column_minima(excel_path: Path, sheet_name: str) -> None:
    """
    In the given sheet, for each column (QLIKE/MSE for each horizon),
    bold the cell(s) with the smallest value across blocks.

    Works even though the cells are TEXT, because we parse them with float().
    """
    wb = load_workbook(excel_path)
    ws = wb[sheet_name]

    # Find first data row: first row where column 1 is not None/empty
    data_start = None
    for r in range(1, ws.max_row + 1):
        v = ws.cell(row=r, column=1).value
        if v not in (None, ""):
            data_start = r
            break
    if data_start is None:
        raise RuntimeError(f"No data rows found in sheet '{sheet_name}'.")

    # For each data column (B..end), bold the minimum value
    for col in range(2, ws.max_column + 1):
        values = []
        for r in range(data_start, ws.max_row + 1):
            cell = ws.cell(row=r, column=col)
            v = cell.value
            try:
                v_float = float(v)
            except (TypeError, ValueError):
                continue

            values.append((r, v_float))

        if not values:
            continue

        min_val = min(v for _, v in values)
        tol = 1e-12

        for r, v in values:
            if abs(v - min_val) <= tol:
                cell = ws.cell(row=r, column=col)
                cell.font = Font(
                    name=cell.font.name,
                    size=cell.font.size,
                    bold=True,
                    italic=cell.font.italic,
                    vertAlign=cell.font.vertAlign,
                    underline=cell.font.underline,
                    strike=cell.font.strike,
                    color=cell.font.color,
                )

    wb.save(excel_path)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build multi-horizon loss tables for MLP and XGB models."
    )

    parser.add_argument(
        "--xgb-dir",
        type=str,
        default="../Xgboost/Output/XGB_forecasts",
        help="Directory containing XGBoost summary_*.csv files "
        "(default: ../Xgboost/Output/XGB_forecasts)",
    )
    parser.add_argument(
        "--mlp-dir",
        type=str,
        default="../MLP/Output/MLP_forecasts",
        help="Directory containing MLP summary_*.csv files "
        "(default: ../MLP/Output/MLP_forecasts)",
    )
    parser.add_argument(
        "--blocks",
        nargs="+",
        default=["B0", "B1", "B2", "B3"],
        help="Blocks to include (default: B0 B1 B2 B3)",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[5, 10, 15, 20],
        help="Forecast horizons to include (default: 5 10 15 20)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=".",
        help="Output directory for the combined tables (default: current dir)",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="multi_horizon_losses",
        help="Prefix for debug CSV file names (default: multi_horizon_losses)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="If set, missing summary files will raise an error instead of a warning.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    xgb_dir = Path(args.xgb_dir)
    mlp_dir = Path(args.mlp_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Collecting summary metrics ...")
    df_all = collect_summaries(
        xgb_dir=xgb_dir,
        mlp_dir=mlp_dir,
        blocks=args.blocks,
        horizons=sorted(set(args.horizons)),
        strict=args.strict,
    )

    # Decide which column to use for QLIKE
    qlike_col = detect_qlike_column(df_all)
    if "MSE" not in df_all.columns:
        raise KeyError("Column 'MSE' not found in summary DataFrame.")

    metric_map = {"QLIKE": qlike_col, "MSE": "MSE"}

    # Optional: save long-format table for debugging
    long_path = outdir / f"{args.prefix}_long.csv"
    df_all.sort_values(["algo", "block", "horizon"]).to_csv(long_path, index=False)
    print(f"[INFO] Saved long-format table to: {long_path}")

    # Build wide block tables for each family (values as formatted text)
    mlp_panel = make_family_block_panel_wide(
        df_all=df_all,
        family="MLP",
        blocks=args.blocks,
        horizons=args.horizons,
        metric_map=metric_map,
    )
    xgb_panel = make_family_block_panel_wide(
        df_all=df_all,
        family="XGBoost",
        blocks=args.blocks,
        horizons=args.horizons,
        metric_map=metric_map,
    )

    # Write both tables into a single Excel workbook
    excel_path = outdir / "multi_horizon_block_tables.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        mlp_panel.to_excel(writer, sheet_name="MLP")
        xgb_panel.to_excel(writer, sheet_name="XGB")
    print(f"[INFO] Saved MLP and XGB block tables to Excel: {excel_path}")

    # Bold best performers per (Horizon, Loss) column
    print("[INFO] Applying bold formatting to best performers ...")
    bold_column_minima(excel_path, sheet_name="MLP")
    bold_column_minima(excel_path, sheet_name="XGB")

    print("\n[INFO] Done.")
    print(
        "[INFO] Open 'multi_horizon_block_tables.xlsx' and use sheets 'MLP' and 'XGB' "
        "as Table 10 and Table 11."
    )


if __name__ == "__main__":
    main()
