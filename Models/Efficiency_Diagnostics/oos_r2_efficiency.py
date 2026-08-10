#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-
"""
oos_r2_efficiency.py
====================

End-to-end OOS efficiency diagnostics for XGB & MLP.

Step 1: For each horizon h and block b, compute out-of-sample R^2
        relative to a naive/random-walk variance benchmark:

    ΔR^2_OOS(F, b, h) = 1 - MSFE_model(F,b,h) / MSFE_naive(h),

    where y_true_t^(h) is the realized h-day variance, and the
    benchmark is the horizon-aligned naive/random-walk forecast:

        y_naive_t+h|t-1^(h) = y_true_t|t-h^(h).

Step 2: For each (family, horizon), run the Diebold–Mariano / West-style
        efficiency test of H0: MSFE_model = MSFE_naive against H1: MSFE_model < MSFE_naive
        using the HAC variance estimator with bandwidth (h - 1).

The script expects model forecast CSVs from the XGB / MLP pipelines with
a harmonised layout:

    date, y_true, y_model, y_naive

where:
    • date    = forecast origin date t
    • y_true  = realized h-day variance y_true_t+h|t^(h)
    • y_model = model forecast y_model_t+h|t^(h)
    • y_naive = naive/random-walk forecast y_naive_t+h|t-1^(h)

It produces:

1. Block-level R^2_OOS and efficiency tests per horizon h:
   -------------------------------------------------------

   For each forecast family F ∈ {XGB, MLP} and horizon h ∈ HORIZONS,
   one CSV:

       oos_r2_{family}_h{h}.csv

   with columns:
       block, n_obs, msfe_naive, msfe_model,
       r2_oos, r2_oos_percent,
       d_bar, t_dbar, p_dbar_two_sided, hac_lrv

2. Word-ready panels over blocks and horizons:
   -------------------------------------------

   Two wide panels (one for XGB, one for MLP):

    • oos_r2_panel_XGB.csv
    • oos_r2_panel_MLP.csv
    • oos_r2_tables.xlsx  (sheets: XGB, MLP)

Each panel:
    rows   = horizons h
    cols   = blocks B0..B3
    cell   = R^2_OOS (in %) with stars, e.g. "2.34**"

Usage
-----

From your Efficiency_Diagnostics folder:

    python3.11 oos_r2_efficiency.py \
      --xgb-pred-dir ../Xgboost/Output/XGB_forecasts \
      --mlp-pred-dir ../MLP/Output/MLP_forecasts \
      --blocks B0 B1 B2 B3 \
      --horizons 5 10 15 20 \
      --outdir ./Output/OOS_R2

"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Helpers: file discovery for XGB / MLP forecast files
# ---------------------------------------------------------------------


def find_pred_file_xgb(pred_dir: Path, block: str, h: int) -> Path:
    """
    Resolve the XGB forecast file for given block and horizon h.

    Expected pattern (example):
        XGB_blockB0_h5.csv

    Adjust this if your actual naming scheme differs.
    """
    candidates = list(pred_dir.glob(f"*{block}*h{h}*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No XGB forecast file found in {pred_dir} for block={block}, h={h}"
        )
    if len(candidates) > 1:
        print(
            f"[WARN] Multiple XGB files for block={block}, h={h}. "
            f"Using first: {candidates[0].name}"
        )
    return candidates[0]


def find_pred_file_mlp(pred_dir: Path, block: str, h: int) -> Path:
    """
    Resolve the MLP forecast file for given block and horizon h.

    Expected pattern (example):
        MLP_blockB0_h5.csv

    Adjust this if your actual naming scheme differs.
    """
    candidates = list(pred_dir.glob(f"*{block}*h{h}*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No MLP forecast file found in {pred_dir} for block={block}, h={h}"
        )
    if len(candidates) > 1:
        print(
            f"[WARN] Multiple MLP files for block={block}, h={h}. "
            f"Using first: {candidates[0].name}"
        )
    return candidates[0]


# ---------------------------------------------------------------------
# Diebold–Mariano / West-style test components
# ---------------------------------------------------------------------


def newey_west_lrv(d_t: np.ndarray, h: int) -> float:
    """
    Newey–West HAC long-run variance estimator for the loss-differential series d_t.

    Bandwidth is set to (h - 1) following typical practice for h-step-ahead DM tests.
    """
    d_t = np.asarray(d_t, dtype=float)
    T = len(d_t)
    if T <= 1:
        return np.nan

    # demean
    d_bar = np.mean(d_t)
    u_t = d_t - d_bar

    # bandwidth
    L = max(h - 1, 0)
    if L == 0:
        return float(np.mean(u_t**2))

    gamma0 = np.mean(u_t**2)
    lrv = gamma0
    for l in range(1, L + 1):
        cov = np.mean(u_t[l:] * u_t[:-l])
        weight = 1.0 - l / (L + 1.0)
        lrv += 2.0 * weight * cov

    return float(lrv)


def norm_cdf(x: float) -> float:
    """
    CDF of standard normal N(0,1).
    """
    return 0.5 * (1.0 + np.math.erf(x / np.sqrt(2.0)))


@dataclass
class OOSResult:
    block: str
    n_obs: int
    msfe_naive: float
    msfe_model: float
    r2_oos: float
    r2_oos_percent: float
    d_bar: float
    t_dbar: float
    p_dbar_two_sided: float
    hac_lrv: float


# ---------------------------------------------------------------------
# Core evaluation per family/horizon
# ---------------------------------------------------------------------


def run_for_family(
    family: str,
    algo: str,
    pred_dir: Path,
    blocks: list[str],
    h: int,
    outdir: Path,
):
    """
    Compute OOS R^2 vs naive for one family (XGB or MLP) and one horizon h.
    Writes: oos_r2_{family}_h{h}.csv in outdir.
    """
    results = []

    # Family-specific file resolver
    if family.upper() == "XGB":
        resolver = lambda b: find_pred_file_xgb(pred_dir, b, h)
    elif family.upper() == "MLP":
        resolver = lambda b: find_pred_file_mlp(pred_dir, b, h)
    else:
        raise ValueError(f"Unknown family: {family}. Expected XGB or MLP.")

    for b in blocks:
        try:
            path = resolver(b)
        except FileNotFoundError as e:
            print(f"[WARN] {e}")
            continue

        df = pd.read_csv(path)

        # Expect columns: date, y_true, y_model, y_naive
        required_cols = {"date", "y_true", "y_model", "y_naive"}
        if not required_cols.issubset(df.columns):
            raise ValueError(
                f"File {path} is missing required columns. "
                f"Expected: {required_cols}, got: {set(df.columns)}"
            )

        y_true = df["y_true"].to_numpy(dtype=float)
        y_model = df["y_model"].to_numpy(dtype=float)
        y_naive = df["y_naive"].to_numpy(dtype=float)

        # Filter non-missing observations
        mask = (
            np.isfinite(y_true)
            & np.isfinite(y_model)
            & np.isfinite(y_naive)
        )
        y_true = y_true[mask]
        y_model = y_model[mask]
        y_naive = y_naive[mask]

        n_obs = len(y_true)
        if n_obs == 0:
            print(
                f"[WARN] No valid observations for family={family}, block={b}, h={h}."
            )
            continue

        # Forecast errors
        e_naive = y_true - y_naive
        e_model = y_true - y_model

        msfe_naive = float(np.mean(e_naive ** 2))
        msfe_model = float(np.mean(e_model ** 2))

        # d_t and d_bar: dt = e_naive^2 - e_model^2
        d_t = e_naive ** 2 - e_model ** 2
        d_bar = float(np.mean(d_t))

        # R^2_OOS via MSFE ratio
        if msfe_naive > 0.0:
            msfe_ratio = msfe_model / msfe_naive
            r2_oos = 1.0 - msfe_ratio
        else:
            msfe_ratio = np.nan
            r2_oos = np.nan

        # Newey–West HAC t-stat for d_bar (bandwidth h-1)
        lrv = newey_west_lrv(d_t, h)
        if np.isnan(lrv) or lrv <= 0.0:
            t_stat = np.nan
            p_val = np.nan
        else:
            se_dbar = float(np.sqrt(lrv / n_obs))
            t_stat = d_bar / se_dbar
            p_val = 2.0 * (1.0 - norm_cdf(abs(t_stat)))

        results.append(
            {
                "family": family,
                "algo": algo,
                "block": b,
                "horizon": h,
                "n_obs": n_obs,
                "msfe_naive": msfe_naive,
                "msfe_model": msfe_model,
                "msfe_ratio": msfe_ratio,
                "d_bar": d_bar,
                "r2_oos": r2_oos,
                "r2_oos_percent": 100.0 * r2_oos if not np.isnan(r2_oos) else np.nan,
                "t_dbar": t_stat,
                "p_dbar_two_sided": p_val,
                "hac_lrv": lrv,
            }
        )

    res_df = pd.DataFrame(results)

    # Round OOS R^2 measures to three decimals for consistency
    for col in ["r2_oos", "r2_oos_percent"]:
        if col in res_df.columns:
            res_df[col] = res_df[col].round(3)

    outfile = outdir / f"oos_r2_{family}_h{h}.csv"
    res_df.to_csv(outfile, index=False)
    print(f"[INFO] Saved OOS R^2 results for {family}, h={h} to {outfile}")


# ---------------------------------------------------------------------
# Panel-building helpers (for Word-ready tables)
# ---------------------------------------------------------------------


def stars_from_p(p: float) -> str:
    """Map p-value to significance stars."""
    if pd.isna(p):
        return ""
    if p <= 0.01:
        return "***"
    if p <= 0.05:
        return "**"
    if p <= 0.10:
        return "*"
    return ""


def build_panel(
    oos_dir: Path,
    family: str,
    horizons: list[int],
    blocks: list[str],
) -> pd.DataFrame:
    """
    Build a wide panel: index = horizon h, columns = blocks,
    values = 'r2_oos_percent' + stars.
    """
    rows = []
    for h in horizons:
        path = oos_dir / f"oos_r2_{family}_h{h}.csv"
        if not path.exists():
            print(f"[WARN] Missing OOS CSV for family={family}, h={h}: {path}")
            continue

        df = pd.read_csv(path)
        row = {"h": h}

        for b in blocks:
            sub = df[df["block"] == b]
            if sub.empty:
                cell = ""
            else:
                r2 = sub["r2_oos_percent"].iloc[0]
                p = sub["p_dbar_two_sided"].iloc[0]
                star = stars_from_p(p)
                if pd.isna(r2):
                    cell = ""
                else:
                    cell = f"{r2:.3f}{star}"
            row[b] = cell
        rows.append(row)

    panel = pd.DataFrame(rows).set_index("h").sort_index()
    return panel


def save_panels_to_excel(
    oos_dir: Path,
    horizons: list[int],
    blocks: list[str],
    families: Tuple[str, str] = ("XGB", "MLP"),
    excel_name: str = "oos_r2_tables.xlsx",
):
    """
    Build and save panels for all families into one Excel workbook.
    """
    excel_path = oos_dir / excel_name
    with pd.ExcelWriter(excel_path) as writer:
        for fam in families:
            panel = build_panel(oos_dir, fam, horizons, blocks)
            panel.to_excel(writer, sheet_name=fam)
            # also store CSV for convenience
            panel.to_csv(oos_dir / f"oos_r2_panel_{fam}.csv")

    print(f"[INFO] Saved OOS R^2 panels to {excel_path}")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute OOS R^2 and efficiency tests vs naive benchmark."
    )

    parser.add_argument(
        "--xgb-pred-dir",
        type=Path,
        required=True,
        help="Directory with XGB forecast CSVs.",
    )
    parser.add_argument(
        "--mlp-pred-dir",
        type=Path,
        required=True,
        help="Directory with MLP forecast CSVs.",
    )
    parser.add_argument(
        "--blocks",
        nargs="+",
        required=True,
        help="List of blocks, e.g. B0 B1 B2 B3.",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        required=True,
        help="List of horizons h, e.g. 5 10 15 20.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        required=True,
        help="Output directory for OOS diagnostics.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    blocks = args.blocks
    horizons = args.horizons

    # Run for XGB and MLP
    for h in horizons:
        run_for_family(
            family="XGB",
            algo="XGBoost",
            pred_dir=args.xgb_pred_dir,
            blocks=blocks,
            h=h,
            outdir=outdir,
        )
        run_for_family(
            family="MLP",
            algo="MLP",
            pred_dir=args.mlp_pred_dir,
            blocks=blocks,
            h=h,
            outdir=outdir,
        )

    # Build and save panels
    save_panels_to_excel(
        oos_dir=outdir,
        horizons=horizons,
        blocks=blocks,
        families=("XGB", "MLP"),
        excel_name="oos_r2_tables.xlsx",
    )


if __name__ == "__main__":
    main()
