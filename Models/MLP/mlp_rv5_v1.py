#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-
"""
mlp_rv5_v1.py
=============
h-day realized variance forecasting with an MLP on the merged thesis panel.

This script performs *rolling-origin* out-of-sample forecasting using
(pre-)tuned hyperparameters (e.g. from mlp_rv5_tune_v1.py).

Now supports multiple horizons (e.g. 5/10/15/20 days) via --horizons.
For h=5, behaviour and file naming are backward compatible.

Target (aligned with XGB)
-------------------------
    Ret_t        = scale * SPX_log_return_t   (scale = 100 if --percent-returns)
    rv_h_fwd_t   = sum_{j=0..h-1} Ret_{t+j}^2   (h-day forward realized variance)
    rv_h_lag1_t  = rv_h_fwd_{t-1}

Feature blocks (B0–B3, identical to tuner/XGB)
----------------------------------------------
B0: Base
    CO1 Comdty, XAU Curncy, USYC3M10 Index, PCUSEQTR, VIX Index, rv_h_lag1

B1: Base + GARCH(1,1)
    B0 + (available GARCH parameters, typically omega, alpha1, beta1)

B2: Base + FEARS
    B0 + FEARS

B3: Base + FEARS + GARCH(1,1)
    B0 + FEARS + (available GARCH parameters, typically omega, alpha1, beta1)

Usage example
-------------
Single block, multiple horizons:

    python3.11 mlp_rv5_v1.py \
      --input thesis_merged_panel_2010_2019_normal_awbtheme.xlsx \
      --sheet Sheet1 \
      --logret-col SPX_log_return \
      --start 2010-01-01 \
      --end 2019-12-31 \
      --percent-returns \
      --train-end 2015-12-31 \
      --val-end 2017-12-31 \
      --block B3 \
      --best-config Output/MLP_tuning/best_config_B3_mlp.json \
      --horizons 5 10 15 20 \
      --outdir Output/MLP_forecasts

All blocks:

    --block ALL \
    --best-config "Output/MLP_tuning/best_config_{block}_mlp.json" \
    --horizons 5 10 15 20

Outputs (per block & horizon)
-----------------------------
For h=5 (backward compatible):

    preds_{block}_mlp.csv             # y_var5, yhat_var5, y_vol5, yhat_vol5
    summary_{block}_mlp.csv
    config_{block}_mlp.json

For h!=5:

    preds_{block}_h{h}_mlp.csv        # y_var{h}, yhat_var{h}, y_vol{h}, yhat_vol{h}
    summary_{block}_h{h}_mlp.csv
    config_{block}_h{h}_mlp.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------

QLIKE_EPS = 1e-8  # truncate variance inputs for QLIKE safely away from zero


# ---------------------------------------------------------------------
# Data loading + target
# ---------------------------------------------------------------------

def _comma_decimal_to_float(x):
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = str(x).strip().replace(" ", "")
    if s == "" or s.lower() in {"nan", "none", "#name?"}:
        return np.nan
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
    Load merged thesis panel, clean numerics, and construct:
        Ret, rv_h_fwd (for a default h), rv_h_lag1.

    For multi-horizon forecasting, rv_h_fwd and rv_h_lag1 are rebuilt
    inside rolling_origin_predict for each specific horizon, but this
    function guarantees that 'Ret' exists.
    """
    if sheet is not None:
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        df = pd.read_excel(path)

    # Date column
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

    # Numeric cleaning
    for c in df.columns:
        if c == "Date":
            continue
        df[c] = df[c].map(_comma_decimal_to_float)

    # Sample window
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

    scale = 100.0 if percent_returns else 1.0
    df["Ret"] = scale * df[logret_col].astype(float)

    # Default 5-day (or given h) target; horizon-specific targets will be
    # rebuilt inside rolling_origin_predict, but having these columns
    # defined is convenient.
    r2 = df["Ret"] ** 2
    df["rv_h_fwd"] = r2.rolling(h).sum().shift(-h)
    df["rv_h_lag1"] = df["rv_h_fwd"].shift(1)

    return df


def qlike(y_var: np.ndarray, yhat_var: np.ndarray, eps: float = QLIKE_EPS) -> float:
    y_var = np.clip(y_var, eps, None)
    yhat_var = np.clip(yhat_var, eps, None)
    return float(np.mean(y_var / yhat_var - np.log(y_var / yhat_var) - 1.0))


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

    feats = [c for c in feats if c in df.columns]
    return feats


@dataclass
class Config:
    block: str
    h: int
    start: str | None
    train_end: str
    val_end: str
    refit_every: int
    percent_returns: bool
    scale: bool


def default_mlp_params(random_state: int = 7) -> Dict:
    """
    Fallback MLP hyperparameters if no best_config JSON is provided.
    """
    return dict(
        hidden_layer_sizes=(64, 64),
        activation="relu",
        solver="adam",
        alpha=1e-3,
        batch_size="auto",
        learning_rate_init=1e-3,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=random_state,
        tol=1e-4,
    )


def rolling_origin_predict(
    df_all: pd.DataFrame,
    feats: List[str],
    cfg: Config,
    outdir: Path,
    mlp_params: Dict,
) -> pd.DataFrame:
    """
    Rolling-origin forecasting on dates > val_end for a given horizon h=cfg.h.

    For each horizon, we rebuild rv_h_fwd and rv_h_lag1 from Ret inside this
    function to ensure the lag structure matches the horizon.
    """
    h = int(cfg.h)

    if "Ret" not in df_all.columns:
        raise ValueError(
            "Column 'Ret' not found in panel. "
            "Ensure load_panel_and_build_target was called first."
        )

    # Horizon-specific target and lag
    df = df_all.copy()
    r2 = df["Ret"].astype(float) ** 2
    df["rv_h_fwd"] = r2.rolling(h).sum().shift(-h)
    df["rv_h_lag1"] = df["rv_h_fwd"].shift(1)

    df = df.dropna(subset=["rv_h_fwd"] + feats).sort_values("Date").reset_index(drop=True)

    train_end = pd.to_datetime(cfg.train_end)
    val_end = pd.to_datetime(cfg.val_end)

    # Train / val / test split
    tr_mask = df["Date"] <= train_end
    val_mask = (df["Date"] > train_end) & (df["Date"] <= val_end)
    te_mask = df["Date"] > val_end

    if tr_mask.sum() == 0 or val_mask.sum() == 0:
        raise ValueError(
            "Train or validation set is empty. Check --train-end/--val-end and data coverage."
        )
    if te_mask.sum() == 0:
        raise ValueError("No test dates beyond --val-end.")

    test_idx = np.where(te_mask.values)[0]
    step = max(int(cfg.refit_every), 1)
    cut_points = list(range(test_idx[0], test_idx[-1] + 1, step))
    if cut_points[-1] != test_idx[-1] + 1:
        cut_points.append(test_idx[-1] + 1)

    # File naming + column suffix
    if h == 5:
        suffix = "5"
        preds_name = outdir / f"preds_{cfg.block}_mlp.csv"
        summary_name = outdir / f"summary_{cfg.block}_mlp.csv"
        config_name = outdir / f"config_{cfg.block}_mlp.json"
    else:
        suffix = str(h)
        preds_name = outdir / f"preds_{cfg.block}_h{h}_mlp.csv"
        summary_name = outdir / f"summary_{cfg.block}_h{h}_mlp.csv"
        config_name = outdir / f"config_{cfg.block}_h{h}_mlp.json"

    y_col = f"y_var{suffix}"
    yhat_col = f"yhat_var{suffix}"

    preds = []

    for k in range(len(cut_points) - 1):
        left, right = cut_points[k], cut_points[k + 1]

        # Fit on all data before 'left'
        fit_mask = df.index < left
        X_fit = df.loc[fit_mask, feats].values
        y_fit = df.loc[fit_mask, "rv_h_fwd"].values

        scaler_k = StandardScaler() if cfg.scale else None
        if scaler_k is not None:
            X_fit = scaler_k.fit_transform(X_fit)

        model = MLPRegressor(**mlp_params)
        model.fit(X_fit, y_fit)

        # Predict on [left, right)
        X_chunk = df.iloc[left:right][feats].values
        if scaler_k is not None:
            X_chunk = scaler_k.transform(X_chunk)

        yhat_var_chunk = model.predict(X_chunk)
        yhat_var_chunk = np.clip(yhat_var_chunk, QLIKE_EPS, None)

        for j, idx in enumerate(range(left, right)):
            y_var = float(df.iloc[idx]["rv_h_fwd"])
            yhat_var = float(yhat_var_chunk[j])
            preds.append(
                {
                    "Date": df.iloc[idx]["Date"],
                    "algo": "MLP",
                    "block": cfg.block,
                    "horizon": h,
                    y_col: y_var,
                    yhat_col: yhat_var,
                    f"y_vol{suffix}": float(np.sqrt(max(y_var, 0.0))),
                    f"yhat_vol{suffix}": float(np.sqrt(max(yhat_var, 0.0))),
                }
            )

    pred_df = pd.DataFrame(preds).sort_values("Date").reset_index(drop=True)

    mse = mean_squared_error(pred_df[y_col], pred_df[yhat_col])
    mae = mean_absolute_error(pred_df[y_col], pred_df[yhat_col])
    qlk = qlike(pred_df[y_col].values, pred_df[yhat_col].values)

    outdir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(preds_name, index=False)
    pd.DataFrame(
        [
            {
                "algo": "MLP",
                "block": cfg.block,
                "horizon": h,
                "MSE": float(mse),
                "MAE": float(mae),
                "QLIKE_var": float(qlk),
            }
        ]
    ).to_csv(summary_name, index=False)

    with open(config_name, "w") as f:
        json.dump(
            {
                "config": cfg.__dict__,
                "features": feats,
                "mlp_params": mlp_params,
                "metrics": {
                    "MSE": float(mse),
                    "MAE": float(mae),
                    "QLIKE_var": float(qlk),
                },
            },
            f,
            indent=2,
            default=str,
        )

    print(f"[{cfg.block}, h={h}] Saved predictions to {preds_name}")
    print(f"[{cfg.block}, h={h}] Saved summary to {summary_name}")
    print(f"[{cfg.block}, h={h}] Saved config to {config_name}")

    return pred_df


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Rolling-origin h-day RV forecasts with MLP on the thesis panel."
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
        "--refit-every",
        type=int,
        default=21,
        help="Refit frequency in trading days on the test window.",
    )

    ap.add_argument(
        "--block",
        required=True,
        choices=["B0", "B1", "B2", "B3", "ALL"],
    )

    ap.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[5],
        help="Forecast horizons in days (e.g. 5 10 15 20). Default: 5.",
    )

    ap.add_argument(
        "--best-config",
        type=Path,
        default=None,
        help=(
            "Optional path to best_config_{block}_mlp.json from tuner. "
            "If omitted, internal default params are used. "
            "With '--block ALL', use a path containing '{block}' to format per block."
        ),
    )
    ap.add_argument(
        "--no-scale",
        action="store_true",
        help="Disable StandardScaler on features.",
    )
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument(
        "--random-seed",
        type=int,
        default=7,
        help="Random seed (used only for default params when no best-config is given).",
    )

    args = ap.parse_args()

    # Load panel once; horizon-specific targets are rebuilt inside rolling_origin_predict.
    df_all = load_panel_and_build_target(
        path=args.input,
        sheet=args.sheet,
        logret_col=args.logret_col,
        start=args.start,
        end=args.end,
        percent_returns=bool(args.percent_returns),
        h=5,
    )
    df_all = df_all.sort_values("Date").reset_index(drop=True)
    print("[INFO] Columns in panel:", list(df_all.columns))

    blocks = ["B0", "B1", "B2", "B3"] if args.block == "ALL" else [args.block]
    horizons = sorted(set(args.horizons))

    for blk in blocks:
        print(f"\n[INFO] Preparing MLP for block {blk} ...")

        feats = select_features(df_all, blk)

        if args.best_config is not None and args.block != "ALL":
            # Single-block run: read config from given JSON
            with open(args.best_config, "r") as f:
                cfg_json = json.load(f)
            mlp_params = cfg_json.get(
                "mlp_params", default_mlp_params(args.random_seed)
            )
        elif args.best_config is not None and args.block == "ALL":
            # ALL: expect separate files per block, derived from pattern
            cfg_path = args.best_config
            if "{block}" in str(cfg_path):
                cfg_path = Path(str(cfg_path).format(block=blk))
            if not cfg_path.exists():
                raise FileNotFoundError(
                    f"Best-config JSON for block {blk} not found at: {cfg_path}"
                )
            with open(cfg_path, "r") as f:
                cfg_json = json.load(f)
            mlp_params = cfg_json.get(
                "mlp_params", default_mlp_params(args.random_seed)
            )
        else:
            # No external best-config: fall back to defaults
            mlp_params = default_mlp_params(args.random_seed)

        for h in horizons:
            print(
                f"[INFO] Running rolling-origin MLP for block {blk}, "
                f"horizon h={h} ..."
            )
            cfg = Config(
                block=blk,
                h=h,
                start=args.start,
                train_end=args.train_end,
                val_end=args.val_end,
                refit_every=args.refit_every,
                percent_returns=bool(args.percent_returns),
                scale=not args.no_scale,
            )

            rolling_origin_predict(df_all, feats, cfg, args.outdir, mlp_params)


if __name__ == "__main__":
    main()
