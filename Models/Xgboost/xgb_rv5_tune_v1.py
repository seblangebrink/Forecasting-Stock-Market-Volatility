#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-
"""
xgb_rv5_tune_v1.py
==================
Hyperparameter search for 5-day realized variance XGBoost models on the
merged thesis panel (e.g. thesis_merged_panel_2010_2019_normal_awbtheme.xlsx).

Data assumptions
----------------
The input Excel file contains at least the following columns:

    Date
    SPX_log_return              # daily log return of the S&P 500
    omega, alpha1, beta1        # GARCH(1,1) parameters (if available)
    CO1 Comdty                  # Brent crude
    XAU Curncy                  # Gold
    USYC3M10 Index              # 3M–10Y US yield spread
    PCUSEQTR                    # Capacity utilisation
    VIX Index
    FEARS                       # FEARS-style sentiment index

Target and features
-------------------
Target: 5-day forward realized variance of returns:
    Ret_t      = scale * SPX_log_return_t        (scale = 100 if --percent-returns)
    rv_h_fwd_t = sum_{i=0..4} Ret_{t+i}^2

Lagged target feature:
    rv_h_lag1_t = rv_h_fwd_{t-1}

Feature blocks
--------------
B0 — Base:
    CO1 Comdty, XAU Curncy, USYC3M10 Index, PCUSEQTR, VIX Index, rv_h_lag1

B1 — Base + GARCH(1,1):
    B0 + (available GARCH parameters, typically omega, alpha1, beta1)

B2 — Base + FEARS:
    B0 + FEARS

B3 — Base + FEARS + GARCH(1,1):
    B0 + FEARS + (available GARCH parameters, typically omega, alpha1, beta1)

You can run a single block or all blocks:

    --block B0
    --block ALL

For each block the script writes:
    Output/XGB_tuning/
        tuning_results_{block}_xgb.csv
        best_config_{block}_xgb.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from itertools import product
from typing import List, Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from tqdm.auto import tqdm  # progress bar for tuning

# ---------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------

QLIKE_EPS = 1e-8  # truncate variance inputs for QLIKE safely away from zero


# ---------------------------------------------------------------------
# Helpers: data loading and target construction
# ---------------------------------------------------------------------

def _comma_decimal_to_float(x):
    """Convert numbers with comma decimal separator to float."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = str(x).strip().replace(" ", "")
    if s == "" or s.lower() in {"nan", "none", "#name?"}:
        return np.nan
    # If both '.' and ',' appear, assume thousand + decimal, e.g. "1.234,56"
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except Exception:
        return np.nan


def load_panel_and_build_target(
    path: Path,
    sheet: str | None,
    logret_col: str,
    start: str | None,
    end: str | None,
    percent_returns: bool,
    h: int = 5,
) -> pd.DataFrame:
    """
    Load merged thesis panel, clean numeric columns, and construct:
        Ret, rv_h_fwd, rv_h_lag1.
    """
    if sheet is not None:
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        df = pd.read_excel(path)

    # Identify and normalise date column
    date_col = None
    for c in df.columns:
        s = str(c).strip().lower()
        if s in {"date", "start date"}:
            date_col = c
            break
    if date_col is None:
        raise ValueError("Could not find a 'Date' column in the input panel.")

    df = df.copy()
    df.rename(columns={date_col: "Date"}, inplace=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    # Convert all non-date columns to numeric, handling comma decimals
    for c in df.columns:
        if c == "Date":
            continue
        df[c] = df[c].map(_comma_decimal_to_float)

    # Restrict sample window
    if start is not None:
        df = df[df["Date"] >= pd.to_datetime(start)]
    if end is not None:
        df = df[df["Date"] <= pd.to_datetime(end)]
    df = df.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)

    if logret_col not in df.columns:
        raise ValueError(
            f"log-return column '{logret_col}' not found. Available: "
            f"{list(df.columns)}"
        )

    # Realised-variance target
    scale = 100.0 if percent_returns else 1.0
    df["Ret"] = scale * df[logret_col].astype(float)
    r2 = df["Ret"] ** 2
    df["rv_h_fwd"] = r2.rolling(h).sum().shift(-h)
    df["rv_h_lag1"] = df["rv_h_fwd"].shift(1)

    return df


def qlike(y_var: np.ndarray, yhat_var: np.ndarray, eps: float = QLIKE_EPS) -> float:
    """QLIKE loss on variance forecasts, with safe truncation away from zero."""
    y_var = np.asarray(y_var, dtype=float)
    yhat_var = np.asarray(yhat_var, dtype=float)
    y_var = np.clip(y_var, eps, None)
    yhat_var = np.clip(yhat_var, eps, None)
    ratio = y_var / yhat_var
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def select_features(df: pd.DataFrame, block: str) -> List[str]:
    """
    Feature blocks (B0–B3). We only keep columns that exist.

    GARCH features are detected dynamically: any of
    ['omega', 'alpha1', 'beta1'] present in the panel will be used.
    """
    base = [
        "CO1 Comdty",
        "XAU Curncy",
        "USYC3M10 Index",
        "PCUSEQTR",
        "VIX Index",
        "rv_h_lag1",
    ]

    # Dynamically detect which GARCH(1,1) columns exist in this panel
    garch_candidates = ["omega", "alpha1", "beta1"]
    garch_feats = [c for c in garch_candidates if c in df.columns]

    fears_feat = "FEARS"
    have_garch = len(garch_feats) > 0
    have_fears = fears_feat in df.columns

    if block in {"B1", "B3"} and not have_garch:
        raise ValueError(
            f"Block {block} requires GARCH(1,1) parameters, "
            f"but none of {garch_candidates} are present in the panel."
        )
    if block in {"B2", "B3"} and not have_fears:
        raise ValueError(
            f"Block {block} requires FEARS, but '{fears_feat}' is missing."
        )

    if block == "B0":
        feats = base
    elif block == "B1":
        feats = base + garch_feats
    elif block == "B2":
        feats = base + [fears_feat]
    elif block == "B3":
        feats = base + [fears_feat] + garch_feats
    else:
        raise ValueError(f"Unknown block: {block}")

    # Keep only existing columns
    feats = [c for c in feats if c in df.columns]
    return feats


# ---------------------------------------------------------------------
# Hyperparameter grid + tuning logic
# ---------------------------------------------------------------------

def build_hyperparam_grid(args) -> List[Dict]:
    """
    Build a list of XGBoost hyperparameter dicts to try.
    If --n-trials is None or >= full grid size: full grid.
    Else: random subset of size n_trials (without replacement).
    """
    max_depth_grid = args.max_depth_grid
    lr_grid = args.learning_rate_grid
    min_child_grid = args.min_child_weight_grid
    subsample_grid = args.subsample_grid
    colsample_grid = args.colsample_bytree_grid
    reg_lambda_grid = args.reg_lambda_grid
    reg_alpha_grid = args.reg_alpha_grid

    all_combos = list(product(
        max_depth_grid,
        lr_grid,
        min_child_grid,
        subsample_grid,
        colsample_grid,
        reg_lambda_grid,
        reg_alpha_grid,
    ))

    rng = np.random.RandomState(args.random_seed)

    if args.n_trials is None or args.n_trials >= len(all_combos):
        chosen = all_combos
    else:
        idxs = rng.choice(len(all_combos), size=args.n_trials, replace=False)
        chosen = [all_combos[i] for i in idxs]

    grid = []
    for (md, lr, mcw, subs, colsub, rl, ra) in chosen:
        grid.append(dict(
            max_depth=int(md),
            learning_rate=float(lr),
            min_child_weight=float(mcw),
            subsample=float(subs),
            colsample_bytree=float(colsub),
            reg_lambda=float(rl),
            reg_alpha=float(ra),
        ))
    return grid


def tune_block(
    block: str,
    df_all: pd.DataFrame,
    args: argparse.Namespace,
    outdir: Path,
) -> None:
    """
    Run hyperparameter tuning for a single feature block.
    """
    feats = select_features(df_all, block)

    # Drop rows without target or features
    df = df_all.dropna(subset=["rv_h_fwd"] + feats).copy()

    train_end = pd.to_datetime(args.train_end)
    val_end = pd.to_datetime(args.val_end)

    tv_mask = df["Date"] <= val_end
    tr_mask = df["Date"] <= train_end
    val_mask = tv_mask & (~tr_mask)

    if tr_mask.sum() == 0 or val_mask.sum() == 0:
        raise ValueError(
            f"[{block}] Train or validation set is empty. "
            f"Check --train-end/--val-end and data coverage."
        )

    X_tr = df.loc[tr_mask, feats].values
    y_tr = df.loc[tr_mask, "rv_h_fwd"].values
    X_val = df.loc[val_mask, feats].values
    y_val = df.loc[val_mask, "rv_h_fwd"].values

    # Scaling (once, shared across all trials)
    if args.no_scale:
        X_tr_s = X_tr
        X_val_s = X_val
        scaler = None
    else:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)

    hp_grid = build_hyperparam_grid(args)

    results = []
    for trial_id, hp in enumerate(
        tqdm(hp_grid, desc=f"[{block}] hyperparameter trials", unit="trial"),
        start=1,
    ):
        params = dict(
            n_estimators=args.n_estimators,
            max_depth=hp["max_depth"],
            learning_rate=hp["learning_rate"],
            min_child_weight=hp["min_child_weight"],
            subsample=hp["subsample"],
            colsample_bytree=hp["colsample_bytree"],
            reg_lambda=hp["reg_lambda"],
            reg_alpha=hp["reg_alpha"],
            objective="reg:squarederror",
            eval_metric="rmse",
            early_stopping_rounds=args.early_stopping_rounds,
            n_jobs=0,
            random_state=args.random_seed,
            tree_method="hist",
        )

        model = xgb.XGBRegressor(**params)
        model.fit(
            X_tr_s, y_tr,
            eval_set=[(X_val_s, y_val)],
            verbose=False,
        )
        best_iter = int(getattr(model, "best_iteration", args.n_estimators))

        y_val_hat = model.predict(X_val_s)
        # Ensure strictly positive variance forecasts for QLIKE
        y_val_hat = np.clip(y_val_hat, QLIKE_EPS, None)

        mse_val = float(np.mean((y_val - y_val_hat) ** 2))
        mae_val = float(np.mean(np.abs(y_val - y_val_hat)))
        qlk_val = float(qlike(y_val, y_val_hat))

        row = {
            "trial_id": trial_id,
            "block": block,
            "max_depth": hp["max_depth"],
            "learning_rate": hp["learning_rate"],
            "min_child_weight": hp["min_child_weight"],
            "subsample": hp["subsample"],
            "colsample_bytree": hp["colsample_bytree"],
            "reg_lambda": hp["reg_lambda"],
            "reg_alpha": hp["reg_alpha"],
            "n_estimators_init": args.n_estimators,
            "best_iteration": best_iter,
            "val_MSE": mse_val,
            "val_MAE": mae_val,
            "val_QLIKE_var": qlk_val,
            "n_train": int(tr_mask.sum()),
            "n_val": int(val_mask.sum()),
        }
        results.append(row)

    res_df = pd.DataFrame(results)
    csv_path = outdir / f"tuning_results_{block}_xgb.csv"
    res_df.to_csv(csv_path, index=False)

    # Select best config according to primary loss
    loss_col_map = {
        "QLIKE": "val_QLIKE_var",
        "MSE": "val_MSE",
        "MAE": "val_MAE",
    }
    primary_loss_col = loss_col_map[args.primary_loss.upper()]
    best_idx = res_df[primary_loss_col].idxmin()
    best_row = res_df.loc[best_idx].to_dict()

    best_config = {
        "block": block,
        "train_start": str(df.loc[tr_mask, "Date"].min().date()),
        "train_end": args.train_end,
        "val_end": args.val_end,
        "primary_loss": primary_loss_col,
        "xgb_params": {
            "max_depth": int(best_row["max_depth"]),
            "learning_rate": float(best_row["learning_rate"]),
            "min_child_weight": float(best_row["min_child_weight"]),
            "subsample": float(best_row["subsample"]),
            "colsample_bytree": float(best_row["colsample_bytree"]),
            "reg_lambda": float(best_row["reg_lambda"]),
            "reg_alpha": float(best_row["reg_alpha"]),
            "n_estimators": int(best_row["best_iteration"]),
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": int(args.random_seed),
        },
        "val_metrics": {
            "MSE": float(best_row["val_MSE"]),
            "MAE": float(best_row["val_MAE"]),
            "QLIKE_var": float(best_row["val_QLIKE_var"]),
        },
        "data_info": {
            "n_train": int(best_row["n_train"]),
            "n_val": int(best_row["n_val"]),
            "percent_returns": bool(args.percent_returns),
            "scaled": not args.no_scale,
            "features": feats,
        },
    }

    json_path = outdir / f"best_config_{block}_xgb.json"
    with open(json_path, "w") as f:
        json.dump(best_config, f, indent=2)

    print(f"[{block}] Saved tuning results to {csv_path}")
    print(f"[{block}] Saved best config to {json_path}")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Hyperparameter tuning for XGB RV(5) models on the thesis panel."
    )
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--sheet", default=None)
    ap.add_argument(
        "--logret-col",
        required=True,
        type=str,
        help="Column name of SPX daily log return (e.g. 'SPX_log_return').",
    )
    ap.add_argument("--start", type=str, default=None)
    ap.add_argument("--end", type=str, default=None)

    g = ap.add_mutually_exclusive_group()
    g.add_argument(
        "--percent-returns",
        dest="percent_returns",
        action="store_true",
        help="Scale log returns by 100 (default).",
    )
    g.add_argument(
        "--log-returns",
        dest="percent_returns",
        action="store_false",
        help="Use raw log returns (no scaling).",
    )
    ap.set_defaults(percent_returns=True)

    ap.add_argument("--train-end", type=str, default="2015-12-31")
    ap.add_argument("--val-end", type=str, default="2017-12-31")

    ap.add_argument(
        "--block",
        required=True,
        choices=["B0", "B1", "B2", "B3", "ALL"],
    )

    ap.add_argument(
        "--no-scale",
        action="store_true",
        help="Disable StandardScaler on features.",
    )

    ap.add_argument("--outdir", type=Path, required=True)

    # Hyperparameter grids
    ap.add_argument("--max-depth-grid", nargs="*", type=int, default=[3, 4, 5])
    ap.add_argument("--learning-rate-grid", nargs="*", type=float, default=[0.01, 0.02, 0.05])
    ap.add_argument("--min-child-weight-grid", nargs="*", type=float, default=[1.0, 2.0, 4.0])
    ap.add_argument("--subsample-grid", nargs="*", type=float, default=[0.7, 0.9, 1.0])
    ap.add_argument("--colsample-bytree-grid", nargs="*", type=float, default=[0.6, 0.8, 1.0])
    ap.add_argument("--reg-lambda-grid", nargs="*", type=float, default=[0.0, 1.0, 3.0])
    ap.add_argument("--reg-alpha-grid", nargs="*", type=float, default=[0.0, 0.1, 1.0])

    ap.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Randomly sample this many combos from the full grid (default: full grid).",
    )
    ap.add_argument("--random-seed", type=int, default=7)
    ap.add_argument("--n-estimators", type=int, default=4000)
    ap.add_argument("--early-stopping-rounds", type=int, default=150)

    ap.add_argument(
        "--primary-loss",
        type=str,
        default="QLIKE",
        choices=["QLIKE", "MSE", "MAE"],
        help="Metric used to select best config (default: QLIKE).",
    )

    args = ap.parse_args()

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    # Load panel + build target once
    df_all = load_panel_and_build_target(
        path=args.input,
        sheet=args.sheet,
        logret_col=args.logret_col,
        start=args.start,
        end=args.end,
        percent_returns=bool(args.percent_returns),
        h=5,
    )

    print("[INFO] Columns in panel:", list(df_all.columns))

    blocks = ["B0", "B1", "B2", "B3"] if args.block == "ALL" else [args.block]

    for blk in blocks:
        print(f"\n[INFO] Tuning block {blk} ...")
        tune_block(blk, df_all, args, outdir)


if __name__ == "__main__":
    main()
