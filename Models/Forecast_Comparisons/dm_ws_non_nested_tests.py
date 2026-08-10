#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-
"""
dm_ws_non_nested_tests.py
=========================
Diebold–Mariano (DM) and Wilcoxon signed-rank (WS) tests for *non-nested*
forecast comparisons across multiple model *specifications* (model family + block),
with Kim & Won (2018)–style triangular matrices.

Designed to work with forecast files produced by, e.g.:
  • xgb_rv5_v2.py  (algo suffix: xgb)
  • mlp_rv5_v1.py  (algo suffix: mlp)

Each "specification" is identified by (model label, block), e.g.:
  "MLP_B0", "MLP_B1", ..., "XGB_B3".

Conventions (important)
-----------------------
We interpret:

  • Row spec    = *candidate* specification i
  • Column spec = *base* specification j

For every ordered pair (i, j), i != j, we define

    d_t = loss_candidate,t - loss_base,t
        = loss_row,t      - loss_col,t

By default we use **two-sided** DM and WS tests:

    H0: E[d_t] = 0   (row and column have equal expected loss)
    H1: E[d_t] ≠ 0   (row and column differ in expected loss)

If you instead use `--alternative less`, each non-diagonal cell (row=i, col=j)
answers:

    H0: E[d_t] >= 0   (row/candidate is not better than column/base)
    H1: E[d_t] <  0   (row/candidate has strictly lower expected loss than column/base)

and analogously for `--alternative greater`.

File naming convention (per model "algo" suffix, block, horizon h)
------------------------------------------------------------------
Within each model's pred_dir we expect:

  For h = 5:
    preds_{block}_{algo}.csv
      e.g. preds_B3_xgb.csv, preds_B3_mlp.csv

  For h != 5:
    preds_{block}_h{h}_{algo}.csv
      e.g. preds_B3_h10_xgb.csv, preds_B3_h10_mlp.csv

Each preds file must contain:
  Date, y_var{h}, yhat_var{h}

Usage example
-------------
TWO-SIDED tests (recommended for the thesis) where each cell asks whether
row and column differ in expected loss:

    python3.11 dm_ws_non_nested_tests.py \
      --horizons 5 10 15 20 \
      --blocks B0 B1 B2 B3 \
      --loss QLIKE \
      --alternative two-sided \
      --model "MLP:mlp:../MLP/Output/MLP_forecasts" \
      --model "XGB:xgb:../Xgboost/Output/XGB_forecasts" \
      --outdir Output/DM_WS_results

If you wanted one-sided tests (row better than column), you could use:

      --alternative less

Outputs
-------
For each horizon h, we write:

1) A *long-form* file of all ordered pairs (candidate, base):

    dm_ws_long_h{h}_{loss}_{alternative}.csv
    dm_ws_long_h{h}_{loss}_{alternative}.xlsx

   Columns:
     horizon, loss_type, alternative
     spec_i, spec_j         # spec_i = row/candidate, spec_j = col/base
     n_obs
     mean_loss_i, mean_loss_j
     mean_d                 # mean(loss_i - loss_j)
     nw_lags
     dm_t
     dm_p_one_sided, dm_p_two_sided
     ws_stat
     ws_p_one_sided, ws_p_two_sided

2) A Kim & Won–style *matrix* file:

    dm_ws_matrix_h{h}_{loss}_{alternative}.csv
    dm_ws_matrix_h{h}_{loss}_{alternative}.xlsx

   Rows/columns are specs in the same order. Entries:

     - If row_index < col_index: DM p-value (one- or two-sided, according to
       --alternative), for test "row (candidate) vs column (base)".
     - If row_index > col_index: WS p-value (same orientation: row (candidate)
       vs column (base)).
     - Diagonal: empty string "".

   In the Excel matrix, p-values are written with significance stars:
     *** if p < 0.01, ** if p < 0.05, * if p < 0.10.

You can directly copy this matrix from Excel into Word / LaTeX and format to match
Kim & Won (2018), with DM above and WS below the diagonal.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import erf, sqrt
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError as e:
    raise ImportError(
        "scipy is required for the Wilcoxon signed-rank test.\n"
        "Install via: pip install scipy"
    ) from e


# ---------------------------------------------------------------------
# Helpers: distributions, losses, HAC variance
# ---------------------------------------------------------------------


def norm_cdf(x: float) -> float:
    """Standard normal CDF using math.erf (no SciPy dependency)."""
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def qlike_loss(y_var: np.ndarray, yhat_var: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Per-observation QLIKE loss for variance forecasts:

        l_t = y_t / yhat_t - log(y_t / yhat_t) - 1

    Both y_t and yhat_t are clipped to be >= eps.
    """
    y = np.clip(np.asarray(y_var, dtype=float), eps, None)
    yhat = np.clip(np.asarray(yhat_var, dtype=float), eps, None)
    ratio = y / yhat
    return ratio - np.log(ratio) - 1.0


def mse_loss(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    """Per-observation squared error loss."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return (y - yhat) ** 2


def newey_west_variance(d: np.ndarray, max_lag: int) -> float:
    """
    Newey–West HAC variance estimator with Bartlett kernel.

    Returns an estimate of var(d_t), *not* var(mean(d_t)).
    """
    d = np.asarray(d, dtype=float)
    n = d.size
    if n < 2:
        return np.nan

    max_lag = int(max_lag)
    if max_lag < 0:
        max_lag = 0
    max_lag = min(max_lag, n - 1)

    d_centered = d - d.mean()
    gamma0 = np.dot(d_centered, d_centered) / n
    var_hat = gamma0

    for lag in range(1, max_lag + 1):
        cov = np.dot(d_centered[lag:], d_centered[:-lag]) / n
        weight = 1.0 - lag / (max_lag + 1.0)
        var_hat += 2.0 * weight * cov

    if var_hat <= 0:
        var_hat = float(np.var(d, ddof=1))

    return var_hat


# ---------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------


@dataclass
class ModelSpec:
    """
    Model family specification used for loading predictions.

    Fields:
        label    : human-readable name used in results (e.g. "MLP", "XGB")
        algo     : suffix used in file names (e.g. "mlp", "xgb")
        pred_dir : directory containing prediction CSV files
    """
    label: str
    algo: str
    pred_dir: Path


# ---------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------


def parse_model_spec(spec: str) -> ModelSpec:
    """
    Parse a model spec string of the form "Label:algo:/path/to/preds".

    Examples:
        "MLP:mlp:../MLP/Output/MLP_forecasts"
        "XGB:xgb:../Xgboost/Output/XGB_forecasts"
    """
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(
            f"Invalid --model spec '{spec}'. Expected format 'Label:algo:/path/to/preds'."
        )
    label, algo, pred_dir = parts
    return ModelSpec(label=label.strip(), algo=algo.strip(), pred_dir=Path(pred_dir.strip()))


def load_spec_block_horizon(
    model: ModelSpec,
    block: str,
    h: int,
) -> pd.DataFrame:
    """
    Load the forecast CSV for a given (model family, block, horizon) specification.

    Returns a DataFrame with columns:
        Date, y, yhat

    Where y and yhat are the realized and predicted h-day variances
    (aligned with the naming convention y_var{h}, yhat_var{h}).
    """
    if h == 5:
        fname = f"preds_{block}_{model.algo}.csv"
    else:
        fname = f"preds_{block}_h{h}_{model.algo}.csv"

    path = model.pred_dir / fname
    if not path.exists():
        raise FileNotFoundError(
            f"Forecast file not found for model '{model.label}', block '{block}', "
            f"horizon h={h}: {path}"
        )

    df = pd.read_csv(path)
    if "Date" not in df.columns:
        raise ValueError(f"'Date' column not found in {path}")

    suffix = "5" if h == 5 else str(h)
    y_col = f"y_var{suffix}"
    yhat_col = f"yhat_var{suffix}"

    if y_col not in df.columns or yhat_col not in df.columns:
        raise ValueError(
            f"Expected columns '{y_col}' and '{yhat_col}' in {path}, "
            f"but got columns: {list(df.columns)}"
        )

    out = df[["Date", y_col, yhat_col]].copy()
    out.rename(columns={y_col: "y", yhat_col: "yhat"}, inplace=True)
    out["Date"] = pd.to_datetime(out["Date"])
    return out.sort_values("Date").reset_index(drop=True)


def compute_losses(
    y: np.ndarray,
    yhat: np.ndarray,
    loss_type: str,
) -> np.ndarray:
    """Compute per-observation losses according to loss_type."""
    loss_type = loss_type.upper()
    if loss_type == "QLIKE":
        return qlike_loss(y, yhat)
    elif loss_type == "MSE":
        return mse_loss(y, yhat)
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}. Use 'QLIKE' or 'MSE'.")


def dm_ws_for_pair(
    loss_i: np.ndarray,
    loss_j: np.ndarray,
    h: int,
    alternative: str = "two-sided",
    nw_lags: int | None = None,
) -> Dict[str, float]:
    """
    Compute DM and WS statistics for two loss series (spec i vs spec j).

    d_t = loss_i,t - loss_j,t
        = loss_candidate,t - loss_base,t

    alternative:
        "two-sided" : H1: E[d] != 0
        "less"      : H1: E[d] <  0  (spec i has LOWER loss than spec j)
        "greater"   : H1: E[d] >  0  (spec i has HIGHER loss than spec j)
    """
    loss_i = np.asarray(loss_i, dtype=float)
    loss_j = np.asarray(loss_j, dtype=float)

    if loss_i.shape != loss_j.shape:
        raise ValueError("loss_i and loss_j must have the same shape.")

    d = loss_i - loss_j
    n = d.size
    if n < 2:
        return {
            "n_obs": n,
            "mean_d": np.nan,
            "nw_lags": np.nan,
            "dm_t": np.nan,
            "dm_p_one": np.nan,
            "dm_p_two": np.nan,
            "ws_stat": np.nan,
            "ws_p_one": np.nan,
            "ws_p_two": np.nan,
        }

    d_mean = float(d.mean())

    # Newey–West lags: default h-1 for h-step-ahead overlapping forecasts
    if nw_lags is None:
        nw_lags = max(h - 1, 0)
    nw_lags = int(nw_lags)

    var_d = newey_west_variance(d, max_lag=nw_lags)
    if not np.isfinite(var_d) or var_d <= 0.0:
        dm_t = np.nan
        dm_p_one = np.nan
        dm_p_two = np.nan
    else:
        se = np.sqrt(var_d / n)
        if se <= 0.0:
            dm_t = np.nan
            dm_p_one = np.nan
            dm_p_two = np.nan
        else:
            dm_t = d_mean / se
            # two-sided p-value
            dm_p_two = 2.0 * (1.0 - norm_cdf(abs(dm_t)))
            # one-sided p-value according to alternative
            alt = alternative.lower()
            if alt == "less":
                dm_p_one = norm_cdf(dm_t)          # P(Z <= t_obs)
            elif alt == "greater":
                dm_p_one = 1.0 - norm_cdf(dm_t)    # P(Z >= t_obs)
            else:  # "two-sided"
                dm_p_one = dm_p_two

    # Wilcoxon signed-rank test on d_t
    alt = alternative.lower()
    if alt not in {"two-sided", "less", "greater"}:
        alt = "two-sided"

    try:
        # two-sided
        ws_res_two = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
        ws_p_two = float(ws_res_two.pvalue)
        ws_stat = float(ws_res_two.statistic)

        if alt == "two-sided":
            ws_p_one = ws_p_two
        else:
            ws_res_one = stats.wilcoxon(d, alternative=alt, zero_method="wilcox")
            ws_p_one = float(ws_res_one.pvalue)
    except Exception:
        ws_stat = np.nan
        ws_p_one = np.nan
        ws_p_two = np.nan

    return {
        "n_obs": int(n),
        "mean_d": d_mean,
        "nw_lags": float(nw_lags),
        "dm_t": float(dm_t) if np.isfinite(dm_t) else np.nan,
        "dm_p_one": dm_p_one if np.isfinite(dm_p_one) else np.nan,
        "dm_p_two": dm_p_two if np.isfinite(dm_p_two) else np.nan,
        "ws_stat": ws_stat,
        "ws_p_one": ws_p_one if np.isfinite(ws_p_one) else np.nan,
        "ws_p_two": ws_p_two if np.isfinite(ws_p_two) else np.nan,
    }


def build_spec_list(models: List[ModelSpec], blocks: List[str]) -> List[Tuple[str, str, str]]:
    """
    Build an ordered list of specifications.

    Returns a list of tuples (spec_id, model_label, block), in the order:
        for model in models (as given on CLI):
            for block in blocks (as given on CLI):
                spec_id = f"{model.label}_{block}"
    """
    specs = []
    for m in models:
        for b in blocks:
            spec_id = f"{m.label}_{b}"
            specs.append((spec_id, m.label, b))
    return specs


def run_dm_ws_tests(
    horizons: List[int],
    blocks: List[str],
    models: List[ModelSpec],
    loss_type: str,
    alternative: str,
    outdir: Path,
    nw_lags: int | None = None,
) -> None:
    """
    Run DM + WS tests for all ordered specification pairs (candidate, base),
    across horizons.

    For each horizon h:
      - Load forecasts for all specs (model x block).
      - Align them on a common Date intersection (test window).
      - Compute per-spec losses.
      - For every ordered pair (row/candidate, col/base), compute DM & WS.
      - Write long-form CSV + Excel and Kim & Won–style matrix CSV + Excel.
        In the Excel matrix, p-values are written with significance stars.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    loss_type = loss_type.upper()
    alt = alternative.lower()
    if alt not in {"two-sided", "less", "greater"}:
        raise ValueError("alternative must be one of: 'two-sided', 'less', 'greater'.")

    # Fixed spec ordering, used for *all* horizons
    specs = build_spec_list(models, blocks)
    spec_ids = [s[0] for s in specs]

    for h in sorted(set(horizons)):
        long_results: List[Dict] = []

        print(f"\n[INFO] === Horizon h={h} days, loss={loss_type}, alt={alt} ===")

        # ------------------------------------------------------------------
        # 1) Load forecasts for all specs for this horizon
        # ------------------------------------------------------------------
        spec_data: Dict[str, pd.DataFrame] = {}
        for spec_id, model_label, block in specs:
            model = next(m for m in models if m.label == model_label)
            df_spec = load_spec_block_horizon(model, block, h)
            df_spec = df_spec.rename(
                columns={
                    "y": f"y_{spec_id}",
                    "yhat": f"yhat_{spec_id}",
                }
            )
            spec_data[spec_id] = df_spec

        # ------------------------------------------------------------------
        # 2) Align all specs on common Date intersection
        # ------------------------------------------------------------------
        merged = None
        for spec_id in spec_ids:
            df_s = spec_data[spec_id]
            if merged is None:
                merged = df_s
            else:
                merged = merged.merge(df_s, on="Date", how="inner")

        if merged is None or merged.empty:
            print(f"[WARN] No overlapping dates across all specs for h={h}. Skipping.")
            continue

        merged = merged.sort_values("Date").reset_index(drop=True)
        print(f"[INFO] Horizon h={h}: using {len(merged)} common test observations.")

        # Realized variance: use the first spec's y column
        y_col_base = f"y_{spec_ids[0]}"
        y_base = merged[y_col_base].values

        # ------------------------------------------------------------------
        # 3) Pairwise DM & WS for *all ordered* spec pairs
        # ------------------------------------------------------------------
        n_spec = len(spec_ids)
        dm_matrix = np.full((n_spec, n_spec), np.nan, dtype=float)
        ws_matrix = np.full((n_spec, n_spec), np.nan, dtype=float)

        for i in range(n_spec):
            for j in range(n_spec):
                if i == j:
                    continue

                spec_i = spec_ids[i]  # row / candidate
                spec_j = spec_ids[j]  # col / base

                yhat_i = merged[f"yhat_{spec_i}"].values
                yhat_j = merged[f"yhat_{spec_j}"].values

                loss_i = compute_losses(y_base, yhat_i, loss_type=loss_type)
                loss_j = compute_losses(y_base, yhat_j, loss_type=loss_type)

                test_res = dm_ws_for_pair(
                    loss_i, loss_j, h=h, alternative=alt, nw_lags=nw_lags
                )

                long_results.append(
                    {
                        "horizon": int(h),
                        "loss_type": loss_type,
                        "alternative": alt,
                        "spec_i": spec_i,
                        "spec_j": spec_j,
                        "n_obs": test_res["n_obs"],
                        "mean_loss_i": float(np.mean(loss_i)),
                        "mean_loss_j": float(np.mean(loss_j)),
                        "mean_d": test_res["mean_d"],  # mean(loss_i - loss_j)
                        "nw_lags": test_res["nw_lags"],
                        "dm_t": test_res["dm_t"],
                        "dm_p_one_sided": test_res["dm_p_one"],
                        "dm_p_two_sided": test_res["dm_p_two"],
                        "ws_stat": test_res["ws_stat"],
                        "ws_p_one_sided": test_res["ws_p_one"],
                        "ws_p_two_sided": test_res["ws_p_two"],
                    }
                )

                dm_p = test_res["dm_p_one"] if alt != "two-sided" else test_res["dm_p_two"]
                ws_p = test_res["ws_p_one"] if alt != "two-sided" else test_res["ws_p_two"]
                dm_matrix[i, j] = dm_p
                ws_matrix[i, j] = ws_p

        # ------------------------------------------------------------------
        # 4) Write long-form CSV + Excel
        # ------------------------------------------------------------------
        if not long_results:
            print(f"[WARN] No pairwise results computed for h={h}. Skipping output.")
            continue

        df_long = pd.DataFrame(long_results)
        df_long = df_long.sort_values(["spec_i", "spec_j"]).reset_index(drop=True)

        long_base = f"dm_ws_long_h{h}_{loss_type}_{alt}"
        long_csv_path = outdir / f"{long_base}.csv"
        long_xlsx_path = outdir / f"{long_base}.xlsx"

        df_long.to_csv(long_csv_path, index=False)
        df_long.to_excel(long_xlsx_path, index=False)
        print(f"[INFO] Saved long-form DM+WS results for h={h} to:")
        print(f"       CSV : {long_csv_path}")
        print(f"       XLSX: {long_xlsx_path}")

        # ------------------------------------------------------------------
        # 5) Build Kim & Won–style matrix CSV + Excel (with stars)
        # ------------------------------------------------------------------
        # Start with empty strings for all cells
        mat = [["" for _ in range(n_spec + 1)] for _ in range(n_spec + 1)]

        # Header row: first cell blank, then spec_ids as columns
        mat[0][0] = ""
        for j, spec_id in enumerate(spec_ids, start=1):
            mat[0][j] = spec_id

        # Fill rows (as plain numeric strings)
        for i, spec_row in enumerate(spec_ids, start=1):
            mat[i][0] = spec_row  # row label
            for j, spec_col in enumerate(spec_ids, start=1):
                if i == j:
                    mat[i][j] = ""  # diagonal empty
                elif i < j:
                    # upper triangle: DM p-value for (row i, col j)
                    p = dm_matrix[i - 1, j - 1]
                    mat[i][j] = "" if np.isnan(p) else f"{p:.4f}"
                else:
                    # lower triangle: WS p-value for (row i, col j)
                    p = ws_matrix[i - 1, j - 1]
                    mat[i][j] = "" if np.isnan(p) else f"{p:.4f}"

        df_mat = pd.DataFrame(mat[1:], columns=mat[0])

        mat_base = f"dm_ws_matrix_h{h}_{loss_type}_{alt}"
        mat_csv_path = outdir / f"{mat_base}.csv"
        mat_xlsx_path = outdir / f"{mat_base}.xlsx"

        # Save CSV (plain numeric strings)
        df_mat.to_csv(mat_csv_path, index=False)

        # Save Excel with significance stars using XlsxWriter
        # Convention: *** p<0.01, ** p<0.05, * p<0.10
        with pd.ExcelWriter(mat_xlsx_path, engine="xlsxwriter") as writer:
            sheet_name = "DM_WS_matrix"

            # First write the DataFrame as-is
            df_mat.to_excel(writer, index=False, sheet_name=sheet_name)

            workbook = writer.book
            worksheet = writer.sheets[sheet_name]

            n_rows, n_cols = df_mat.shape

            for r in range(n_rows):          # DataFrame row index
                for c in range(1, n_cols):   # start at 1 to skip spec_id column
                    val = df_mat.iat[r, c]
                    if val == "" or pd.isna(val):
                        continue

                    try:
                        p_val = float(val)
                    except (ValueError, TypeError):
                        continue

                    # Determine stars
                    if p_val < 0.01:
                        stars = "***"
                    elif p_val < 0.05:
                        stars = "**"
                    elif p_val < 0.10:
                        stars = "*"
                    else:
                        stars = ""

                    display = f"{float(val):.4f}{stars}" if stars else f"{float(val):.4f}"

                    # Excel row index = r + 1 (header row at 0)
                    # Excel col index = c (first column is spec label)
                    worksheet.write(r + 1, c, display)

        print(f"[INFO] Saved Kim & Won–style matrix for h={h} to:")
        print(f"       CSV : {mat_csv_path}")
        print(f"       XLSX: {mat_xlsx_path}")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Non-nested DM + WS forecast comparison across model specifications "
            "with Kim & Won–style triangular matrices and support for two-sided "
            "and one-sided tests."
        )
    )

    ap.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        required=True,
        help="Forecast horizons in days (e.g. 5 10 15 20).",
    )
    ap.add_argument(
        "--blocks",
        type=str,
        nargs="+",
        default=["B0", "B1", "B2", "B3"],
        help="Feature blocks to include (default: B0 B1 B2 B3).",
    )
    ap.add_argument(
        "--loss",
        type=str,
        choices=["QLIKE", "MSE", "qlike", "mse"],
        default="QLIKE",
        help="Loss function for DM/WS (default: QLIKE).",
    )
    ap.add_argument(
        "--alternative",
        type=str,
        choices=["two-sided", "less", "greater"],
        default="two-sided",
        help=(
            "Alternative hypothesis for DM/WS tests:\n"
            "  two-sided: E[d] != 0\n"
            "  less     : E[d] < 0  (row/candidate has LOWER loss than column/base)\n"
            "  greater  : E[d] > 0  (row/candidate has HIGHER loss than column/base)\n"
            "where d_t = loss_row,t - loss_col,t."
        ),
    )
    ap.add_argument(
        "--model",
        type=str,
        action="append",
        required=True,
        help=(
            "Model family specification of the form 'Label:algo:/path/to/preds'. "
            "Can be given multiple times.\n"
            "Example: --model 'MLP:mlp:../MLP/Output/MLP_forecasts' "
            "--model 'XGB:xgb:../Xgboost/Output/XGB_forecasts'"
        ),
    )
    ap.add_argument(
        "--nw-lags",
        type=int,
        default=None,
        help=(
            "Newey–West truncation lag for DM test. "
            "If omitted, uses h-1 for each horizon h."
        ),
    )
    ap.add_argument(
        "--outdir",
        type=Path,
        required=True,
        help="Directory where DM+WS result files will be written.",
    )

    args = ap.parse_args()

    models = [parse_model_spec(s) for s in args.model]
    if len(models) < 2:
        raise ValueError("At least two --model specs are required for pairwise comparisons.")

    run_dm_ws_tests(
        horizons=args.horizons,
        blocks=args.blocks,
        models=models,
        loss_type=args.loss,
        alternative=args.alternative,
        outdir=args.outdir,
        nw_lags=args.nw_lags,
    )


if __name__ == "__main__":
    main()
