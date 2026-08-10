#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-
"""
xgb_rv5_shap_and_plots_v1.py
============================
Compute SHAP values for 5-day realised variance XGBoost models
AND generate summary plots, including a single cross-block
(Base/GARCH/FEARS) decomposition figure using Lundberg-style group SHAP
aggregation.

This script:
- Reloads the merged thesis panel (same construction as the XGB scripts),
- Reads tuned hyperparameters + feature sets from best_config_{block}_xgb.json,
- Fits a single XGBoost model on the train+validation window,
- Computes SHAP values on the eval window (test or train+val),
- Writes CSVs with per-observation SHAP values and global importance,
- Builds:
    A) A single block-level decomposition plot:
       y-axis: blocks B0–B3
       x-axis: feature groups {Base, GARCH, FEARS}
       colour: share of total mean(|group SHAP|)
       (using Lundberg-style group SHAP aggregation, shown as a heatmap).
    B) SHAP summary (beeswarm) plots for blocks B2 and B3
       with pretty feature labels.
    C) SHAP dependence plots for FEARS under blocks B2 and B3,
       with no interaction colouring (pure effect vs own value).
    D) A time-series SHAP panel for FEARS in Block B3,
       plotting realised 5-day variance against a smoothed SHAP(FEARS) series.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Global feature group definitions (for plots)
# ---------------------------------------------------------------------

BASE_FEATS: List[str] = [
    "CO1 Comdty",
    "XAU Curncy",
    "USYC3M10 Index",
    "PCUSEQTR",
    "Put-Call Ratio",
    "VIX Index",
    "rv_h_lag1",
]

# GARCH(1,1): omega, alpha1, beta1
GARCH_FEATS: List[str] = ["omega", "alpha1", "beta1"]

# Only B0–B3 are used in the thesis design
ALL_BLOCKS: List[str] = ["B0", "B1", "B2", "B3"]

TARGET_LABEL = "5-day S&P 500 realised variance"


def block_spec_label(block: str) -> str:
    """
    Human-readable specification label for each block, used in plot file naming.
    """
    mapping = {
        "B0": "Block B0 (Base)",
        "B1": "Block B1 (Base + GARCH)",
        "B2": "Block B2 (Base + FEARS)",
        "B3": "Block B3 (Base + FEARS + GARCH)",
    }
    return mapping.get(block, f"Block {block}")


def pretty_feature_name(name: str) -> str:
    """
    Map raw feature names to nicer labels for SHAP beeswarm and dependence plots.
    Does NOT affect data alignment; only used for display.
    """
    # Macro / market variables
    if name == "VIX Index":
        return "VIX"
    if name == "CO1 Comdty":
        return "Brent crude oil price"
    if name == "XAU Curncy":
        return "Gold price"
    if name == "USYC3M10 Index":
        return "US term spread (10y–3m)"
    if name == "PCUSEQTR":
        return "Put-Call Ratio"

    # GARCH parameters
    if name == "alpha1":
        return "α₁"
    if name == "beta1":
        return "β₁"
    if name == "omega":
        return "ω"

    # Lagged realised variance
    if name == "rv_h_lag1":
        return "Lagged RV"

    # FEARS index (for dependence-plot x-axis and beeswarms)
    if name == "FEARS":
        return "FEARS index"

    # Default: leave unchanged
    return name


# ---------------------------------------------------------------------
# Helpers: data loading and target construction (same as xgb_rv5_v2)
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
    sheet: Optional[str],
    logret_col: str,
    start: Optional[str],
    end: Optional[str],
    percent_returns: bool,
    h: int = 5,
) -> pd.DataFrame:
    """Load panel and build 5-day RV target, matching xgb_rv5_v2.py."""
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

    # Same target definition as your XGB scripts (rolling sum, shift(-h))
    scale = 100.0 if percent_returns else 1.0
    df["Ret"] = scale * df[logret_col].astype(float)
    r2 = df["Ret"] ** 2
    df["rv_h_fwd"] = r2.rolling(h).sum().shift(-h)
    df["rv_h_lag1"] = df["rv_h_fwd"].shift(1)

    return df


@dataclass
class ShapConfig:
    block: str
    train_end: str
    val_end: str
    percent_returns: bool
    scale_features: bool
    eval_set: str          # "test" or "trainval"
    background_size: int
    max_eval: Optional[int]
    random_seed: int


# ---------------------------------------------------------------------
# Core SHAP routine
# ---------------------------------------------------------------------

def run_shap_for_block(
    block: str,
    args: argparse.Namespace,
    cfg_json: Dict,
) -> None:
    """Fit XGBoost for a given block and compute SHAP values."""
    data_info = cfg_json.get("data_info", {})
    xgb_params = cfg_json.get("xgb_params", {})

    # Configuration taken from tuning JSON
    train_end = cfg_json["train_end"]
    val_end = cfg_json["val_end"]
    percent_returns = bool(data_info.get("percent_returns", True))
    scale_features = bool(data_info.get("scaled", True))
    features = data_info.get("features")
    if not features:
        raise ValueError(
            f"best_config for block {block} does not contain 'features' in data_info."
        )

    shap_cfg = ShapConfig(
        block=block,
        train_end=train_end,
        val_end=val_end,
        percent_returns=percent_returns,
        scale_features=scale_features,
        eval_set=args.eval_set,
        background_size=args.background_size,
        max_eval=args.max_eval,
        random_seed=args.random_seed,
    )

    # Reload panel using the same percent_returns convention
    df_all = load_panel_and_build_target(
        path=args.input,
        sheet=args.sheet,
        logret_col=args.logret_col,
        start=args.start,
        end=args.end,
        percent_returns=shap_cfg.percent_returns,
        h=5,
    )
    df_all = df_all.sort_values("Date").reset_index(drop=True)

    # Drop rows without target or features
    needed_cols = ["rv_h_fwd"] + features
    df = df_all.dropna(subset=needed_cols).copy()
    df = df.sort_values("Date").reset_index(drop=True)

    dates = df["Date"].values
    X_all = df[features].values
    y_all = df["rv_h_fwd"].values

    val_end_dt = pd.to_datetime(shap_cfg.val_end)

    trainval_mask = df["Date"] <= val_end_dt
    test_mask = df["Date"] > val_end_dt

    if trainval_mask.sum() == 0:
        raise ValueError(f"[{block}] No train+val data after cleaning.")
    if shap_cfg.eval_set == "test" and test_mask.sum() == 0:
        print(f"[{block}] WARNING: no test data beyond val_end; using train+val for SHAP.")
        shap_cfg.eval_set = "trainval"

    # Indices
    trainval_idx = np.where(trainval_mask.values)[0]
    if shap_cfg.eval_set == "test":
        eval_mask_bool = test_mask.values
    else:
        eval_mask_bool = trainval_mask.values
    eval_idx_full = np.where(eval_mask_bool)[0]

    rng = np.random.RandomState(shap_cfg.random_seed)
    eval_idx = eval_idx_full
    if shap_cfg.max_eval is not None and eval_idx_full.size > shap_cfg.max_eval:
        eval_idx = rng.choice(eval_idx_full, size=shap_cfg.max_eval, replace=False)

    # Train and eval matrices
    X_train = X_all[trainval_idx]
    y_train = y_all[trainval_idx]

    X_eval = X_all[eval_idx]
    y_eval_target = y_all[eval_idx]
    eval_dates = dates[eval_idx]

    # Scaling
    scaler = StandardScaler() if shap_cfg.scale_features else None
    if scaler is not None:
        X_train_s = scaler.fit_transform(X_train)
        X_eval_s = scaler.transform(X_eval)
    else:
        X_train_s = X_train
        X_eval_s = X_eval

    # Fit model with tuned hyperparameters
    model = xgb.XGBRegressor(**xgb_params)
    model.fit(X_train_s, y_train, verbose=False)

    # Background for TreeExplainer: subsample of train+val
    if shap_cfg.background_size is not None and X_train_s.shape[0] > shap_cfg.background_size:
        idx_bg = rng.choice(X_train_s.shape[0], size=shap_cfg.background_size, replace=False)
        background = X_train_s[idx_bg]
    else:
        background = X_train_s

    explainer = shap.TreeExplainer(model, data=background)
    shap_values = explainer.shap_values(X_eval_s)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    # Predictions on the eval set
    yhat_eval = model.predict(X_eval_s)
    yhat_eval = np.clip(yhat_eval, 0.0, None)

    # Build per-observation SHAP dataframe (aligned with eval_idx dates)
    shap_df = pd.DataFrame(shap_values, columns=[f"shap_{c}" for c in features])
    out_df = pd.DataFrame({
        "Date": eval_dates,
        "y_var5": y_eval_target,
        "yhat_var5": yhat_eval,
    })
    out_df = pd.concat([out_df, shap_df], axis=1)
    out_df = out_df.sort_values("Date").reset_index(drop=True)

    # Global importance: mean |SHAP| per feature
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    imp_df = pd.DataFrame({
        "feature": features,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # Save outputs
    args.outdir.mkdir(parents=True, exist_ok=True)
    shap_values_path = args.outdir / f"shap_values_{block}_xgb.csv"
    shap_importance_path = args.outdir / f"shap_importance_{block}_xgb.csv"
    config_path = args.outdir / f"shap_config_{block}_xgb.json"

    out_df.to_csv(shap_values_path, index=False)
    imp_df.to_csv(shap_importance_path, index=False)

    with open(config_path, "w") as f:
        json.dump(
            {
                "block": block,
                "train_end": cfg_json["train_end"],
                "val_end": cfg_json["val_end"],
                "percent_returns": shap_cfg.percent_returns,
                "scale_features": shap_cfg.scale_features,
                "eval_set": shap_cfg.eval_set,
                "background_size": shap_cfg.background_size,
                "max_eval": shap_cfg.max_eval,
                "random_seed": shap_cfg.random_seed,
                "xgb_params": xgb_params,
                "features": features,
            },
            f,
            indent=2,
            default=str,
        )

    print(f"[{block}] SHAP values saved to: {shap_values_path}")
    print(f"[{block}] SHAP importance saved to: {shap_importance_path}")


# ---------------------------------------------------------------------
# Plotting helpers (group SHAP, beeswarm, dependence, time-series)
# ---------------------------------------------------------------------

def make_block_group_share_plot(shap_dir: Path,
                                blocks: List[str]) -> None:
    """
    Single figure using Lundberg-style group SHAP aggregation:
      - For each block, construct group SHAP values by summing feature SHAP
        values within each group (Base, GARCH, FEARS) per observation,
        then compute mean absolute group contribution.
      - The figure shows, for each block B0–B3, the share of total
        mean(|group SHAP|) accounted for by each group.

    Presented as a heatmap:
      rows   = blocks B0–B3
      cols   = feature groups {Base, GARCH, FEARS}
      colour = share of total mean(|group SHAP|)
    """
    rows = []

    for blk in blocks:
        shap_values_path = shap_dir / f"shap_values_{blk}_xgb.csv"
        if not shap_values_path.exists():
            print(f"[WARN] SHAP values file not found for {blk}: {shap_values_path}")
            continue

        df_shap = pd.read_csv(shap_values_path)
        shap_cols = [c for c in df_shap.columns if c.startswith("shap_")]
        if not shap_cols:
            print(f"[WARN] No SHAP columns found for {blk}.")
            continue

        feature_names = [c.replace("shap_", "") for c in shap_cols]
        shap_vals = df_shap[shap_cols].values

        feature_names_array = np.array(feature_names, dtype=object)
        base_mask = np.isin(feature_names_array, BASE_FEATS)
        garch_mask = np.isin(feature_names_array, GARCH_FEATS)
        fears_mask = (feature_names_array == "FEARS")

        def group_mean_abs(mask: np.ndarray) -> float:
            if mask.sum() == 0:
                return 0.0
            group_vals = shap_vals[:, mask].sum(axis=1)
            return float(np.mean(np.abs(group_vals)))

        base_imp = group_mean_abs(base_mask)
        garch_imp = group_mean_abs(garch_mask)
        fears_imp = group_mean_abs(fears_mask)

        total = base_imp + garch_imp + fears_imp
        if total <= 0:
            print(f"[WARN] Total group SHAP importance is non-positive for {blk}.")
            continue

        rows.append({
            "block": blk,
            "Base": base_imp / total,
            "GARCH": garch_imp / total,
            "FEARS": fears_imp / total,
        })

    if not rows:
        print("[ERR] No block rows constructed; check SHAP values CSVs.")
        return

    df_blocks = pd.DataFrame(rows)

    order = ["B0", "B1", "B2", "B3"]
    df_blocks["block"] = pd.Categorical(df_blocks["block"], categories=order, ordered=True)
    df_blocks = df_blocks.sort_values("block").reset_index(drop=True)

    groups = ["Base", "GARCH", "FEARS"]
    data = df_blocks[groups].values  # shape: (n_blocks, 3)

    fig, ax = plt.subplots(figsize=(6, 3))

    # Lighter sequential colormap for better readability
    im = ax.imshow(
        data,
        aspect="auto",
        vmin=0.0,
        vmax=1.0,
        origin="upper",
        cmap="YlOrRd",
    )

    # Axes ticks and labels
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_yticks(np.arange(len(df_blocks)))
    ax.set_yticklabels(df_blocks["block"])

    ax.set_xlabel("Feature group")
    ax.set_ylabel("XGBoost block")

    # Annotate each cell with percentage share
    for i in range(data.shape[0]):      # over blocks
        for j in range(data.shape[1]):  # over groups
            v = data[i, j]
            ax.text(
                j,
                i,
                f"{100 * v:.0f}%",
                ha="center",
                va="center",
                fontsize=8,
            )

    # Colourbar for scale
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Share of total mean(|group SHAP|)")

    plt.tight_layout()
    out_fig = shap_dir / "shap_block_group_shares_B0_B3_xgb_heatmap.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved Lundberg-style block-level group share HEATMAP to {out_fig}")


def make_beeswarm_for_block(args: argparse.Namespace,
                            block: str,
                            max_display: int = 20) -> None:
    """
    Beeswarm (dot) plot for a single block (B2/B3),
    using SHAP's default colour scheme and pretty feature labels.
    """
    shap_dir = args.outdir
    shap_values_path = shap_dir / f"shap_values_{block}_xgb.csv"
    cfg_path = shap_dir / f"shap_config_{block}_xgb.json"

    if not shap_values_path.exists():
        print(f"[WARN] SHAP values file not found for {block}: {shap_values_path}")
        return
    if not cfg_path.exists():
        print(f"[WARN] SHAP config file not found for {block}: {cfg_path}")
        return

    # Load SHAP values
    df_shap = pd.read_csv(shap_values_path)
    df_shap["Date"] = pd.to_datetime(df_shap["Date"])
    shap_cols = [c for c in df_shap.columns if c.startswith("shap_")]
    if not shap_cols:
        print(f"[WARN] No SHAP columns found for {block}.")
        return

    # Raw internal feature names (must match the panel columns)
    feature_names = [c.replace("shap_", "") for c in shap_cols]
    shap_values = df_shap[shap_cols].values

    # Load config to recover percent_returns
    with open(cfg_path, "r") as f:
        cfg_json = json.load(f)
    percent_returns = bool(cfg_json.get("percent_returns", True))

    # Reload panel and align on Date
    df_panel = load_panel_and_build_target(
        path=args.input,
        sheet=args.sheet,
        logret_col=args.logret_col,
        start=args.start,
        end=args.end,
        percent_returns=percent_returns,
        h=5,
    )
    df_panel = df_panel.sort_values("Date")
    df_panel = df_panel[df_panel["Date"].isin(df_shap["Date"])]
    df_panel = df_panel.sort_values("Date").reset_index(drop=True)

    # Align SHAP DF too
    df_shap = df_shap.sort_values("Date").reset_index(drop=True)

    # Use raw feature names here to select the right columns
    X_eval = df_panel[feature_names].values

    if shap_values.shape[0] != X_eval.shape[0]:
        print(f"[WARN] Row mismatch for {block}: "
              f"shap_values={shap_values.shape[0]}, X_eval={X_eval.shape[0]}")
        return

    # Build display names for the beeswarm plot (pretty labels)
    display_names = [pretty_feature_name(n) for n in feature_names]

    plt.figure(figsize=(7, 4))
    shap.summary_plot(
        shap_values,
        features=X_eval,
        feature_names=display_names,  # pretty labels for the plot
        plot_type="dot",              # classic beeswarm
        max_display=max_display,
        show=False,                   # we'll save via matplotlib
    )

    # No custom title
    plt.tight_layout()
    out_fig = shap_dir / f"shap_beeswarm_{block}_xgb.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved beeswarm for {block} to {out_fig}")


def make_dependence_plots(args: argparse.Namespace) -> None:
    """
    Dependence plots for FEARS:
      - B2: SHAP dependence for FEARS (Base + FEARS)
      - B3: SHAP dependence for FEARS (Base + FEARS + GARCH)
    """
    shap_dir = args.outdir

    specs = [
        ("B2", "FEARS", "shap_dependence_FEARS_B2_xgb.png"),
        ("B3", "FEARS", "shap_dependence_FEARS_B3_xgb.png"),
    ]

    for block, feature_name, out_name in specs:
        shap_values_path = shap_dir / f"shap_values_{block}_xgb.csv"
        cfg_path = shap_dir / f"shap_config_{block}_xgb.json"

        if not shap_values_path.exists():
            print(f"[WARN] SHAP values file not found for {block}: {shap_values_path}")
            continue
        if not cfg_path.exists():
            print(f"[WARN] SHAP config file not found for {block}: {cfg_path}")
            continue

        # 1) Load SHAP values
        df_shap = pd.read_csv(shap_values_path)
        df_shap["Date"] = pd.to_datetime(df_shap["Date"])
        shap_cols = [c for c in df_shap.columns if c.startswith("shap_")]
        feature_names = [c.replace("shap_", "") for c in shap_cols]
        shap_values = df_shap[shap_cols].values

        if feature_name not in feature_names:
            print(f"[WARN] Feature {feature_name} not found in SHAP columns for {block}.")
            continue

        # 2) Load config to recover percent_returns
        with open(cfg_path, "r") as f:
            cfg_json = json.load(f)
        percent_returns = bool(cfg_json.get("percent_returns", True))

        # 3) Reload panel and align on Date
        df_panel = load_panel_and_build_target(
            path=args.input,
            sheet=args.sheet,
            logret_col=args.logret_col,
            start=args.start,
            end=args.end,
            percent_returns=percent_returns,
            h=5,
        )
        df_panel = df_panel.sort_values("Date")
        df_panel = df_panel[df_panel["Date"].isin(df_shap["Date"])]
        df_panel = df_panel.sort_values("Date").reset_index(drop=True)

        # Align SHAP DF too
        df_shap = df_shap.sort_values("Date").reset_index(drop=True)

        X_eval = df_panel[feature_names].values

        if shap_values.shape[0] != X_eval.shape[0]:
            print(
                f"[WARN] Row mismatch for {block} dependence plot: "
                f"shap_values={shap_values.shape[0]}, X_eval={X_eval.shape[0]}"
            )
            continue

        # 4) SHAP dependence plot – no interaction colour (pure effect vs own value)
        plt.figure(figsize=(6, 4))
        shap.dependence_plot(
            feature_name,
            shap_values,
            X_eval,
            feature_names=feature_names,
            interaction_index=None,  # no interaction colouring
            show=False,
        )

        # No title; only x-label with pretty name
        plt.xlabel(pretty_feature_name(feature_name))

        plt.tight_layout()
        out_fig = shap_dir / out_name
        plt.savefig(out_fig, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[INFO] Saved dependence plot for {feature_name} in {block} to {out_fig}")


def make_fears_timeseries_plot(args: argparse.Namespace,
                               block: str = "B3",
                               smooth_window: int = 5) -> None:
    """
    Time-series panel for FEARS in a given XGBoost block (default: B3).

    Plots realised 5-day variance (y_var5) on the primary axis and
    a smoothed SHAP(FEARS) series on the secondary axis.

    Uses the SHAP values CSV produced earlier in the script.
    """
    shap_dir = args.outdir
    shap_values_path = shap_dir / f"shap_values_{block}_xgb.csv"

    if not shap_values_path.exists():
        print(f"[WARN] SHAP values file not found for {block}: {shap_values_path}")
        return

    df = pd.read_csv(shap_values_path)
    if "Date" not in df.columns or "y_var5" not in df.columns:
        print(f"[WARN] Expected columns 'Date' and 'y_var5' not found in {shap_values_path}.")
        return
    if "shap_FEARS" not in df.columns:
        print(f"[WARN] Column 'shap_FEARS' not found in {shap_values_path}.")
        return

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Optional smoothing of SHAP(FEARS) for clearer visualisation
    if smooth_window is not None and smooth_window > 1:
        df["shap_FEARS_smooth"] = df["shap_FEARS"].rolling(
            smooth_window, min_periods=1
        ).mean()
        shap_series = df["shap_FEARS_smooth"]
        shap_label = f"SHAP(FEARS), {smooth_window}-day MA"
    else:
        shap_series = df["shap_FEARS"]
        shap_label = "SHAP(FEARS)"

    fig, ax1 = plt.subplots(figsize=(10, 4))

    # Primary axis: realised 5-day variance (target)
    ax1.plot(df["Date"], df["y_var5"], linewidth=1, label="Realised 5-day variance")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Realised 5-day variance")
    ax1.tick_params(axis="y")

    # Secondary axis: SHAP(FEARS)
    ax2 = ax1.twinx()
    ax2.plot(df["Date"], shap_series, linestyle="--", linewidth=1, label=shap_label)
    ax2.set_ylabel("SHAP(FEARS) contribution")
    ax2.tick_params(axis="y")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    # No overall title
    plt.tight_layout()
    out_fig = shap_dir / f"shap_timeseries_FEARS_{block}_xgb.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved FEARS time-series panel for {block} to {out_fig}")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Compute SHAP values and plots for 5-day RV XGBoost models.")
    ap.add_argument("--input", required=True, type=Path,
                    help="Merged thesis panel (e.g. thesis_merged_panel_2010_2019_normal_awbtheme.xlsx).")
    ap.add_argument("--sheet", default=None,
                    help="Optional Excel sheet name.")
    ap.add_argument("--logret-col", required=True, type=str,
                    help="Column name of SPX daily log return (e.g. 'SPX_log_return').")
    ap.add_argument("--start", type=str, default=None,
                    help="Optional start date for sample window (YYYY-MM-DD).")
    ap.add_argument("--end", type=str, default=None,
                    help="Optional end date for sample window (YYYY-MM-DD).")

    ap.add_argument("--block", required=True,
                    choices=["B0", "B1", "B2", "B3", "ALL"],
                    help="Feature block to interpret, or ALL blocks sequentially.")

    ap.add_argument(
        "--best-config",
        type=Path,
        required=True,
        help=(
            "Path to best_config JSON. "
            "If --block is a single block, give the exact file "
            "(e.g. Output/XGB_tuning/best_config_B3_xgb.json). "
            "If --block ALL, this path may contain '{block}' which will "
            "be formatted per block "
            "(e.g. Output/XGB_tuning/best_config_{block}_xgb.json)."
        ),
    )

    ap.add_argument("--eval-set", choices=["test", "trainval"], default="test",
                    help="Where to compute SHAP values: test (default) or trainval.")
    ap.add_argument("--background-size", type=int, default=1000,
                    help="Max background size for TreeExplainer (train+val subsample).")
    ap.add_argument("--max-eval", type=int, default=None,
                    help="Optional cap on number of evaluation points for SHAP.")
    ap.add_argument("--random-seed", type=int, default=7)
    ap.add_argument("--outdir", type=Path, required=True,
                    help="Directory to write SHAP CSVs and plots to (e.g. Output/XGB_SHAP).")

    ap.add_argument("--no-plots", action="store_true",
                    help="If set, do not generate any plots (only CSV SHAP outputs).")

    args = ap.parse_args()

    if args.block == "ALL":
        blocks = ALL_BLOCKS
    else:
        blocks = [args.block]

    # Compute SHAP CSVs for requested blocks
    for blk in blocks:
        cfg_path = args.best_config
        if "{block}" in str(cfg_path):
            cfg_path = Path(str(cfg_path).format(block=blk))
        if not cfg_path.exists():
            raise FileNotFoundError(f"Best-config JSON for block {blk} not found at: {cfg_path}")

        with open(cfg_path, "r") as f:
            cfg_json = json.load(f)

        print(f"\n[INFO] Running SHAP for block {blk} using config: {cfg_path}")
        run_shap_for_block(blk, args, cfg_json)

    # ---- Plots ----
    if not args.no_plots:
        print("\n[FIGURE A] Block-level group share plot (Lundberg aggregation, heatmap) …")
        make_block_group_share_plot(args.outdir, ALL_BLOCKS)

        print("[FIGURE B] SHAP beeswarms for B2 and B3 …")
        make_beeswarm_for_block(args, "B2", max_display=20)
        make_beeswarm_for_block(args, "B3", max_display=20)

        print("[FIGURE C] Dependence plots for FEARS (B2 and B3) …")
        make_dependence_plots(args)

        print("[FIGURE D] Time-series SHAP panel for FEARS (B3) …")
        make_fears_timeseries_plot(args, block="B3", smooth_window=5)

        print("[DONE] All SHAP plots created.")
    else:
        print("[INFO] --no-plots set; skipped plot generation.")


if __name__ == "__main__":
    main()
