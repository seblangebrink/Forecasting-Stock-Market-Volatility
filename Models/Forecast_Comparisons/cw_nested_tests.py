#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-
"""
cw_nested_tests.py
==================
Clark–West nested forecast comparison for RV(h) models, with support for:

- Multiple model families (e.g. XGB, MLP) in a single run
- Multiple horizons (e.g. 5, 10, 15, 20) in a single run

[... docstring unchanged ...]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------
# Helpers for stars
# --------------------------------------------------------------------
def stars_from_p(p: float) -> str:
    """Map one-sided p-value to *, **, *** significance."""
    if pd.isna(p):
        return ""
    if p <= 0.01:
        return "***"
    if p <= 0.05:
        return "**"
    if p <= 0.10:
        return "*"
    return ""


# --------------------------------------------------------------------
# Clark–West test implementation
# --------------------------------------------------------------------
def newey_west_var(d: np.ndarray, max_lag: int) -> float:
    """
    Newey–West HAC variance estimator for the mean of d_t, using a
    Bartlett kernel and lag length max_lag.
    """
    d = np.asarray(d)
    T = d.shape[0]

    if T <= 1:
        return np.nan

    d_centered = d - d.mean()
    gamma0 = np.dot(d_centered, d_centered) / T  # autocov at lag 0

    if max_lag <= 0:
        return gamma0 / T

    var = gamma0
    for lag in range(1, min(max_lag, T - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov = np.dot(d_centered[lag:], d_centered[:-lag]) / T
        var += 2.0 * w * cov

    # Variance of the mean
    return var / T


def clark_west_test(y, f_small, f_big, h: int):
    """
    Clark–West (2007) nested forecast comparison test.

    [docstring unchanged]
    """
    y = np.asarray(y)
    f_small = np.asarray(f_small)
    f_big = np.asarray(f_big)

    e0 = y - f_small
    e1 = y - f_big

    # Clark–West adjusted differential
    d = e0**2 - (e1**2 - (f_small - f_big) ** 2)
    d_bar = d.mean()
    T = d.shape[0]

    if T <= 1:
        return {
            "d_bar": np.nan,
            "t_stat": np.nan,
            "p_one_sided": np.nan,
            "n_obs": T,
        }

    # Newey–West variance with Bartlett kernel, lag = h-1
    max_lag = max(h - 1, 0)
    var_mean = newey_west_var(d, max_lag=max_lag)
    if not np.isfinite(var_mean) or var_mean <= 0:
        return {
            "d_bar": d_bar,
            "t_stat": np.nan,
            "p_one_sided": np.nan,
            "n_obs": T,
        }

    se = np.sqrt(var_mean)
    t_stat = d_bar / se

    # One-sided p-value: H1: mean(d) > 0
    df = max(T - 1, 1)
    p_one_sided = 1.0 - stats.t.cdf(t_stat, df=df)

    return {
        "d_bar": d_bar,
        "t_stat": t_stat,
        "p_one_sided": p_one_sided,
        "n_obs": T,
    }


# --------------------------------------------------------------------
# Data loading helpers
# --------------------------------------------------------------------
def load_forecast_block(
    pred_dir: Path,
    block: str,
    algo_suffix: str,
    h: int,
):
    """
    Load a single forecast block for a given horizon h.
    """
    if h == 5:
        fname = pred_dir / f"preds_{block}_{algo_suffix}.csv"
    else:
        fname = pred_dir / f"preds_{block}_h{h}_{algo_suffix}.csv"

    if not fname.exists():
        raise FileNotFoundError(f"Forecast file not found: {fname}")

    df = pd.read_csv(fname)
    return df


def run_cw_for_family(
    family: str,
    algo_suffix: str,
    pred_dir: Path,
    blocks,
    base_block: str,
    h: int,
):
    """
    Run Clark–West tests for one model family and horizon.
    """
    # 1) Load base block
    base_df = load_forecast_block(pred_dir, base_block, algo_suffix, h)
    y_col = f"y_var{h}"
    yhat_col_base = f"yhat_var{h}"

    if y_col not in base_df.columns or yhat_col_base not in base_df.columns:
        raise KeyError(
            f"Base block file for {family}, h={h} must contain {y_col} and {yhat_col_base}"
        )

    base_df = base_df[["Date", y_col, yhat_col_base]].copy()
    base_df.rename(columns={yhat_col_base: "yhat_base"}, inplace=True)

    results = []

    for block in blocks:
        block_df = load_forecast_block(pred_dir, block, algo_suffix, h)

        yhat_col_block = f"yhat_var{h}"
        if y_col not in block_df.columns or yhat_col_block not in block_df.columns:
            raise KeyError(
                f"Block file for {family}, block={block}, h={h} must contain "
                f"{y_col} and {yhat_col_block}"
            )

        block_df = block_df[["Date", y_col, yhat_col_block]].copy()
        block_df.rename(columns={yhat_col_block: "yhat_block"}, inplace=True)

        # 2) Merge base and block on (Date, y)
        merged = pd.merge(
            base_df,
            block_df,
            on=["Date", y_col],
            how="inner",
            validate="one_to_one",
        )

        # Compute MSEs on the common OOS sample
        y = merged[y_col].values
        yhat_base = merged["yhat_base"].values
        yhat_block = merged["yhat_block"].values

        mse_base = np.mean((y - yhat_base) ** 2)
        mse_block = np.mean((y - yhat_block) ** 2)
        delta_mse = mse_block - mse_base

        # OOS R^2 of block relative to base:
        if mse_base > 0:
            mse_ratio = mse_block / mse_base
            r2_oos_rel_base = 1.0 - mse_ratio
            r2_oos_rel_base_percent = 100.0 * r2_oos_rel_base
        else:
            mse_ratio = np.nan
            r2_oos_rel_base = np.nan
            r2_oos_rel_base_percent = np.nan

        if block == base_block:
            mse_ratio = 1.0
            r2_oos_rel_base = 0.0
            r2_oos_rel_base_percent = 0.0

            cw_d_bar = np.nan
            cw_tstat = np.nan
            cw_p = np.nan
            n_obs = merged.shape[0]
            is_base = True
        else:
            cw_res = clark_west_test(
                y=y,
                f_small=yhat_base,
                f_big=yhat_block,
                h=h,
            )
            cw_d_bar = cw_res["d_bar"]
            cw_tstat = cw_res["t_stat"]
            cw_p = cw_res["p_one_sided"]
            n_obs = cw_res["n_obs"]
            is_base = False

        results.append(
            {
                "family": family,
                "horizon": h,
                "block": block,
                "mse_base": mse_base,
                "mse_block": mse_block,
                "delta_mse": delta_mse,
                "mse_ratio_block_over_base": mse_ratio,
                "r2_oos_rel_base": r2_oos_rel_base,
                "r2_oos_rel_base_percent": r2_oos_rel_base_percent,
                "cw_d_bar": cw_d_bar,
                "cw_tstat": cw_tstat,
                "cw_p_one_sided": cw_p,
                "n_obs": n_obs,
                "is_base": is_base,
            }
        )

    res_df = pd.DataFrame(results)
    return res_df


# --------------------------------------------------------------------
# CLI and main
# --------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Clark–West nested forecast comparison for RV(h) models "
        "across multiple families, blocks, and horizons."
    )

    parser.add_argument(
        "--families",
        nargs="+",
        required=True,
        help="Model families, e.g. XGB MLP",
    )
    parser.add_argument(
        "--algos",
        nargs="+",
        required=True,
        help="Algo suffixes for reading forecast files, e.g. xgb mlp "
        "(same length/order as --families).",
    )
    parser.add_argument(
        "--pred-dirs",
        nargs="+",
        required=True,
        help="Directories with forecast CSVs for each family "
        "(same length/order as --families).",
    )
    parser.add_argument(
        "--blocks",
        nargs="+",
        default=["B0", "B1", "B2", "B3"],
        help="Blocks to include (default: B0 B1 B2 B3).",
    )
    parser.add_argument(
        "--base-block",
        type=str,
        required=True,
        help="Baseline (nested) block, e.g. B0",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        required=True,
        help="Forecast horizons h, e.g. 5 10 15 20",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        required=True,
        help="Output directory for Clark–West Excel files.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not (
        len(args.families) == len(args.algos) == len(args.pred_dirs)
    ):
        raise ValueError(
            "Arguments --families, --algos, and --pred-dirs must have the same length "
            "and aligned ordering."
        )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for family, algo_suffix, pred_dir_str in zip(
        args.families, args.algos, args.pred_dirs
    ):
        pred_dir = Path(pred_dir_str)
        if not pred_dir.exists():
            raise FileNotFoundError(
                f"Prediction directory for family {family} not found: {pred_dir}"
            )

        print(f"\n[INFO] Running Clark–West tests for family={family}, algo={algo_suffix} ...")

        for h in args.horizons:
            print(f"  -> Horizon h={h}")
            res_df = run_cw_for_family(
                family=family,
                algo_suffix=algo_suffix,
                pred_dir=pred_dir,
                blocks=args.blocks,
                base_block=args.base_block,
                h=h,
            )

            # Save per-family, per-horizon results (detailed)
            out_path = outdir / f"cw_results_{family}_h{h}.xlsx"
            res_df.to_excel(out_path, index=False)
            print(f"     Saved Clark–West results to {out_path}")

            all_results.append(res_df)

    # Combined file + compact tables
    if all_results:
        big = pd.concat(all_results, ignore_index=True)

        # 1) full combined results
        combined_path = outdir / "cw_results_ALL_families_all_horizons.xlsx"
        big.to_excel(combined_path, index=False)
        print(f"\n[INFO] Saved combined results to {combined_path}")

        # 2) compact Word-ready tables: one sheet per family × horizon
        compact_path = outdir / "cw_tables.xlsx"

        # keep blocks in the user-specified order
        block_order = {b: i for i, b in enumerate(args.blocks)}
        big["block_order"] = big["block"].map(block_order)

        # use xlsxwriter so we can bold the best row
        with pd.ExcelWriter(compact_path, engine="xlsxwriter") as writer:
            workbook = writer.book
            bold_fmt = workbook.add_format({"bold": True})

            for fam in big["family"].unique():
                fam_df = big[big["family"] == fam]
                for h in sorted(fam_df["horizon"].unique()):
                    sub = fam_df[fam_df["horizon"] == h].copy()
                    sub = sub.sort_values("block_order").reset_index(drop=True)

                    # determine best model: highest R^2 vs base
                    best_idx = sub["r2_oos_rel_base_percent"].idxmax()
                    best_block = sub.loc[best_idx, "block"]
                    best_row_pos = int(best_idx)

                    # build formatted R^2% + stars, and CW p + stars
                    r2_fmt = []
                    p_fmt = []
                    for _, row in sub.iterrows():
                        r2 = row["r2_oos_rel_base_percent"]
                        p = row["cw_p_one_sided"]
                        star = stars_from_p(p)

                        if pd.isna(r2):
                            r2_fmt.append("")
                        else:
                            r2_fmt.append(f"{r2:.3f}{star}")

                        if pd.isna(p):
                            p_fmt.append("")
                        else:
                            p_fmt.append(f"{p:.3f}{star}")

                    sub["r2_oos_rel_base_percent_fmt"] = r2_fmt
                    sub["cw_p_one_sided_fmt"] = p_fmt

                    # compact table with only necessary columns
                    table = sub[
                        [
                            "block",
                            "mse_block",
                            "delta_mse",
                            "r2_oos_rel_base_percent_fmt",
                            "cw_p_one_sided_fmt",
                        ]
                    ].copy()

                    # rename to final, publication-ready headings
                    table.rename(
                        columns={
                            "block": "Block",
                            "mse_block": "MSE",
                            "delta_mse": "ΔMSE",
                            "r2_oos_rel_base_percent_fmt": "R² (vs B0, %)",
                            "cw_p_one_sided_fmt": "CW p-value",
                        },
                        inplace=True,
                    )

                    # NEW: format MSE and ΔMSE as TEXT with 3 decimals and '.'.
                    def _fmt_val(x):
                        if pd.isna(x):
                            return ""
                        try:
                            return f"{float(x):.3f}"
                        except Exception:
                            return ""

                    table["MSE"] = table["MSE"].apply(_fmt_val)
                    table["ΔMSE"] = table["ΔMSE"].apply(_fmt_val)

                    sheet_name = f"{fam}_h{h}"
                    sheet_name = sheet_name[:31]  # Excel sheet name limit

                    # write the table
                    table.to_excel(writer, sheet_name=sheet_name, index=False)
                    worksheet = writer.sheets[sheet_name]

                    # bold the row corresponding to the best block
                    worksheet.set_row(best_row_pos + 1, cell_format=bold_fmt)

        print(f"[INFO] Saved compact tables with stars/bold to {compact_path}")


if __name__ == "__main__":
    main()
