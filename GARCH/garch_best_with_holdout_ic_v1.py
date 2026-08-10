#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
garch_best_with_holdout_ic_v1.py
================================
Purpose
-------
Select the best GARCH(p,q) + distribution specification **using information criteria
computed on a TRAIN slice only**, while keeping an untouched TEST slice for future OOS
evaluation. This prevents leakage from the test set into model selection.

What's different vs your v7 script
----------------------------------
- Adds a chronological split (by --holdout-frac or --split-date).
- Fits all candidate specs **only on the training returns**.
- Reports ICs (AIC, BIC, HQIC), log-likelihood, persistence, etc., **based on TRAIN fit**.
- Writes a split_summary.json capturing dates/lengths for full/train/test.
- Keeps the 4dp formatting, bolded-best ICs in Excel, and Top-K diagnostics (on TRAIN).

Typical usage
-------------
python3 garch_best_with_holdout_ic_v1.py \
  --input Data.xlsx --price-col "SPX Index" \
  --origin-start 2010-01-01 --origin-end 2019-12-31 \  
  --p_list 1 2 --q_list 1 2 \
  --dists t ged skewt normal \
  --mean Constant --rescale False \
  --holdout-frac 0.20 \
  --top_k 3 --save_plots

Requirements
------------
numpy, pandas, matplotlib, scipy, statsmodels, arch, openpyxl (optional for Excel styling)
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Optional, Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import jarque_bera, skew, kurtosis, probplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
import statsmodels.api as sm
from arch import arch_model

# -----------------------
# Helpers for stacked Excel with "Dates" row
# -----------------------
def _comma_decimal_to_float(s):
    if pd.isna(s): return np.nan
    if isinstance(s, (int, float, np.number)): return float(s)
    s = str(s).strip().replace(" ", "")
    if s == "" or s.lower() in {"#name?", "nan", "none"}:
        return np.nan
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except Exception:
        return np.nan


def _is_dates_token(x):
    s = str(x).strip().lower().replace(":", "")
    return s in {"dates", "date", "datum"}


def _find_dates_row(df: pd.DataFrame):
    col0 = df.columns[0]
    mask = df[col0].astype(str).apply(_is_dates_token)
    idxs = mask[mask].index
    return None if len(idxs) == 0 else idxs[0]


def load_prices_with_stacked_header(path: Path, price_col: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=sheet_name, header=None, dtype=str)

    if isinstance(raw, dict):
        target_df, dates_row_idx = None, None
        for _, df in raw.items():
            if df.empty or df.shape[1] == 0:
                continue
            df = df.copy()
            df.iloc[:, 0] = df.iloc[:, 0].fillna("")
            j = _find_dates_row(df)
            if j is None:
                continue
            hdr = j - 2
            if hdr >= 0:
                hdrs = [str(x).strip() for x in list(df.iloc[hdr, :])]
                if price_col in hdrs:
                    target_df, dates_row_idx = df, j
                    break
        if target_df is None:
            for _, df in raw.items():
                if df.empty or df.shape[1] == 0:
                    continue
                df = df.copy()
                df.iloc[:, 0] = df.iloc[:, 0].fillna("")
                j = _find_dates_row(df)
                if j is not None:
                    target_df, dates_row_idx = df, j
                    break
        if target_df is None:
            raise ValueError("Could not locate a 'Dates' row in any sheet.")
    else:
        target_df = raw.copy()
        if target_df.shape[1] == 0:
            raise ValueError("Sheet is empty.")
        target_df.iloc[:, 0] = target_df.iloc[:, 0].fillna("")
        dates_row_idx = _find_dates_row(target_df)
        if dates_row_idx is None:
            raise ValueError("Could not locate a 'Dates' row in the sheet.")

    header_row_idx = dates_row_idx - 2
    if header_row_idx < 0:
        raise ValueError("Not enough rows above 'Dates' to determine headers.")
    headers = list(target_df.iloc[header_row_idx, :])
    headers = [("Date" if (k == 0 or _is_dates_token(x) or str(x).strip() == "") else str(x).strip())
               for k, x in enumerate(headers)]
    data = target_df.iloc[dates_row_idx + 1:, :len(headers)].copy()
    data.columns = headers
    if "Date" not in data.columns:
        data.rename(columns={data.columns[0]: "Date"}, inplace=True)
    if price_col not in data.columns:
        raise ValueError(f"Price column '{price_col}' not found in headers: {headers}")

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(subset=["Date"])
    data[price_col] = pd.to_numeric(data[price_col], errors="coerce")
    if data[price_col].isna().mean() > 0.5:
        data[price_col] = data[price_col].astype(str).map(_comma_decimal_to_float)

    data = (data.dropna(subset=[price_col])
                .sort_values("Date")
                .drop_duplicates("Date")
                .reset_index(drop=True))
    return data[["Date", price_col]].copy()


# -----------------------
# Diagnostics helpers
# -----------------------
def lb_test(x: np.ndarray, lags: int):
    df = acorr_ljungbox(x, lags=[lags], return_df=True)
    return float(df["lb_stat"].iloc[-1]), float(df["lb_pvalue"].iloc[-1])


def arch_lm_version_safe(std_resid: np.ndarray, lags: int):
    """Return (LM, LM_p, F, F_p) with broad compatibility across statsmodels versions."""
    try:
        lm, lm_pvalue, fstat, f_pvalue = het_arch(std_resid, nlags=lags)
        return float(lm), float(lm_pvalue), float(fstat), float(f_pvalue)
    except TypeError:
        pass
    try:
        lm, lm_pvalue, fstat, f_pvalue = het_arch(std_resid, maxlag=lags, autolag=None)
        return float(lm), float(lm_pvalue), float(fstat), float(f_pvalue)
    except TypeError:
        pass

    # Manual fallback
    e2 = np.asarray(std_resid, dtype=float)**2
    T = len(e2)
    if T <= lags + 1:
        return np.nan, np.nan, np.nan, np.nan
    y = e2[lags:]
    X = np.column_stack([e2[lags - j - 1: T - j - 1] for j in range(lags)])
    X = sm.add_constant(X, has_constant='add')
    model = sm.OLS(y, X, missing='drop').fit()
    R2 = model.rsquared
    from scipy.stats import f as fdist
    from scipy.stats import chi2 as chi2dist
    LM = len(y) * R2
    lm_p = 1.0 - chi2dist.cdf(LM, df=lags)
    k = X.shape[1] - 1
    F = (R2 / k) / ((1.0 - R2) / (len(y) - k - 1))
    F_p = 1.0 - fdist.cdf(F, dfn=k, dfd=len(y) - k - 1)
    return float(LM), float(lm_p), float(F), float(F_p)


def engle_ng_tests(std_resid: np.ndarray) -> Dict[str, Any]:
    """Asymmetry tests (sign and size) by Engle & Ng (1993)."""
    z = np.asarray(std_resid, dtype=float)
    z = z[np.isfinite(z)]
    if len(z) < 3:
        return {"sign": [np.nan, np.nan], "neg_size": [np.nan, np.nan],
                "pos_size": [np.nan, np.nan], "joint_F": [np.nan, np.nan]}

    z_lag = z[:-1]
    y = z[1:]**2
    Ineg = (z_lag < 0).astype(float)
    Ipos = (z_lag > 0).astype(float)

    def _ols_and_p(X, y):
        X = sm.add_constant(X, has_constant='add')
        res = sm.OLS(y, X).fit()
        beta = res.params[-1]; p = res.pvalues[-1]
        return float(beta), float(p)

    b_sign, p_sign = _ols_and_p(Ineg, y)
    b_neg, p_neg = _ols_and_p(Ineg * z_lag, y)
    b_pos, p_pos = _ols_and_p(Ipos * z_lag, y)

    X_joint = np.column_stack([Ineg, Ineg*z_lag, Ipos*z_lag])
    X_joint = sm.add_constant(X_joint, has_constant='add')
    res_joint = sm.OLS(y, X_joint).fit()
    F = float(res_joint.fvalue) if res_joint.fvalue is not None else np.nan
    F_p = float(res_joint.f_pvalue) if res_joint.f_pvalue is not None else np.nan

    return {
        "sign": [b_sign, p_sign],
        "neg_size": [b_neg, p_neg],
        "pos_size": [b_pos, p_pos],
        "joint_F": [F, F_p],
    }


def norm_tests(std_resid: np.ndarray):
    jb_stat, jb_p = jarque_bera(std_resid)
    sk = skew(std_resid, bias=False)
    ek = kurtosis(std_resid, fisher=True, bias=False)
    return float(jb_stat), float(jb_p), float(sk), float(ek)


def info_criteria(res):
    llf = float(getattr(res, "loglikelihood", np.nan))
    k = int(len(res.params))
    T = int(getattr(res, "nobs", len(res.resid)))
    T_safe = max(T, 3)
    aic = -2.0 * llf + 2.0 * k
    bic = -2.0 * llf + k * float(np.log(max(T, 1)))
    hqic = -2.0 * llf + 2.0 * k * float(np.log(np.log(T_safe)))
    return llf, aic, bic, hqic, k, T


def save_plots(dates: pd.DatetimeIndex, res, std_resid: np.ndarray, outdir: Path, spec_tag: str):
    pdir = outdir / "plots" / spec_tag
    pdir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    pd.Series(std_resid, index=dates[-len(std_resid):]).plot()
    plt.title(f"Std Residuals – {spec_tag}")
    plt.tight_layout()
    plt.savefig(pdir / "std_residuals.png", dpi=150); plt.close()

    plt.figure()
    pd.Series(res.conditional_volatility, index=dates[-len(res.conditional_volatility):]).plot()
    plt.title(f"Conditional Volatility – {spec_tag}")
    plt.tight_layout()
    plt.savefig(pdir / "conditional_volatility.png", dpi=150); plt.close()

    plt.figure(); plot_acf(std_resid, lags=40); plt.title(f"ACF Std Residuals – {spec_tag}")
    plt.tight_layout(); plt.savefig(pdir / "acf_std_resid.png", dpi=150); plt.close()

    plt.figure(); plot_pacf(std_resid, lags=40, method="ywm"); plt.title(f"PACF Std Residuals – {spec_tag}")
    plt.tight_layout(); plt.savefig(pdir / "pacf_std_resid.png", dpi=150); plt.close()

    plt.figure(); plot_acf(std_resid**2, lags=40); plt.title(f"ACF Squared Std Residuals – {spec_tag}")
    plt.tight_layout(); plt.savefig(pdir / "acf_sq_std_resid.png", dpi=150); plt.close()

    plt.figure(); plt.hist(std_resid, bins=50, density=True); plt.title(f"Histogram Std Residuals – {spec_tag}")
    plt.tight_layout(); plt.savefig(pdir / "hist_std_resid.png", dpi=150); plt.close()

    plt.figure(); probplot(std_resid, dist="norm", plot=plt); plt.title(f"QQ Std Residuals vs Normal – {spec_tag}")
    plt.tight_layout(); plt.savefig(pdir / "qq_std_resid.png", dpi=150); plt.close()

    plt.close('all')


# -----------------------
# Fitting helpers
# -----------------------
def fit_one(returns: pd.Series, p: int, q: int, dist: str, mean: str, ar_lags: int, rescale: bool, cov_type: str):
    mean = mean.lower()
    if mean == "zero":
        mean_spec = "Zero"; lags = None
    elif mean == "constant":
        mean_spec = "Constant"; lags = None
    elif mean == "ar":
        mean_spec = "ARX"; lags = max(1, int(ar_lags))
    else:
        raise ValueError("--mean must be one of Zero, Constant, AR")

    am = arch_model(returns, vol="GARCH", p=p, q=q, mean=mean_spec, lags=lags, dist=dist, rescale=rescale)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        res = am.fit(disp="off", update_freq=5, show_warning=False, cov_type=cov_type)
    return am, res


def spec_tag_str(p: int, q: int, dist: str, mean: str, ar_lags: int):
    ms = mean.capitalize()
    if ms == "Ar":
        ms = f"AR{ar_lags}"
    return f"GARCH({p},{q})-{dist.upper()}-{ms}"


# -----------------------
# Formatting helpers
# -----------------------
def format_float_cols_as_str(df: pd.DataFrame, ndp: int = 4) -> pd.DataFrame:
    out = df.copy()
    float_cols = [c for c in out.columns if pd.api.types.is_float_dtype(out[c])]
    for c in float_cols:
        out[c] = out[c].map(lambda v: (f"{v:.{ndp}f}" if pd.notna(v) else ""))
    return out


def style_bold_best_ics_and_4dp(df: pd.DataFrame, sheet_name: str, writer: pd.ExcelWriter):
    ic_cols = [c for c in ["bic", "aic", "hqic"] if c in df.columns]
    sty = df.style

    fmt_cols = [c for c in df.columns if pd.api.types.is_float_dtype(df[c])]
    if fmt_cols:
        sty = sty.format({c: "{:.4f}" for c in fmt_cols})

    if ic_cols:
        try:
            sty = sty.highlight_min(subset=ic_cols, props="font-weight: bold")
        except Exception:
            pass

    try:
        sty = sty.hide(axis="index")
    except Exception:
        try:
            sty = sty.hide_index()
        except Exception:
            pass

    sty.to_excel(writer, sheet_name=sheet_name)


def style_plain_4dp(df: pd.DataFrame, sheet_name: str, writer: pd.ExcelWriter):
    sty = df.style
    fmt_cols = [c for c in df.columns if pd.api.types.is_float_dtype(df[c])]
    if fmt_cols:
        sty = sty.format({c: "{:.4f}" for c in fmt_cols})
    try:
        sty = sty.hide(axis="index")
    except Exception:
        try:
            sty = sty.hide_index()
        except Exception:
            pass
    sty.to_excel(writer, sheet_name=sheet_name)


# -----------------------
# Main
# -----------------------
def main():
    ap = argparse.ArgumentParser(description="Grid GARCH(p,q) × distributions using TRAIN-only ICs; export summaries; Top-K diagnostics.")
    ap.add_argument("--input", required=True, help="Path to Data.xlsx with stacked header")
    ap.add_argument("--price-col", required=True, help="Price column label (e.g., 'SPX Index')")
    ap.add_argument("--sheet", default=None, help="Optional sheet name; default scans all")
    ap.add_argument("--start", default=None, help="Start date YYYY-MM-DD (optional)")
    ap.add_argument("--end",   default=None, help="End date YYYY-MM-DD (optional)")

    # Optional aliases to keep naming aligned with the rolling script
    ap.add_argument(
        "--origin-start",
        default=None,
        help="Alias for --start; if set, overrides --start"
    )
    ap.add_argument(
        "--origin-end",
        default=None,
        help="Alias for --end; if set, overrides --end"
    )

    ap.add_argument("--percent", type=str, default="True", help="If 'True', returns are 100*log; else log")
    ap.add_argument("--mean", type=str, default="Constant", choices=["Zero","Constant","AR"], help="Mean specification")
    ap.add_argument("--ar_lags", type=int, default=0, help="AR lags if --mean AR")
    ap.add_argument("--rescale", type=str, default="False", help="arch_model(rescale=...)")
    ap.add_argument("--p_list", type=int, nargs="+", default=[1], help="List of p orders")
    ap.add_argument("--q_list", type=int, nargs="+", default=[1], help="List of q orders")
    ap.add_argument("--dists", type=str, nargs="+", default=["t","normal","skewt","ged"], help="Innovation distributions")
    ap.add_argument("--arch_lags", type=int, default=12, help="Lags for ARCH-LM test on std residuals")
    ap.add_argument("--lb_lags", type=int, default=20, help="Lags for Ljung–Box on std residuals and squared")
    ap.add_argument("--cov_type", type=str, default="robust", choices=["robust","classic"], help="Covariance type for s.e.")
    ap.add_argument("--outdir", default="./garch_grid_holdout_out", help="Directory to save outputs")
    ap.add_argument("--top_k", type=int, default=3, help="Run detailed diagnostics for the best K specs by TRAIN BIC")
    ap.add_argument("--save_plots", action="store_true", help="If set, save per-spec plots (TRAIN residuals)")
    # Holdout controls
    ap.add_argument("--holdout-frac", type=float, default=0.20, help="Fraction of observations reserved (chronologically) for TEST")
    ap.add_argument("--split-date", type=str, default=None, help="Optional explicit TEST start date (YYYY-MM-DD); overrides --holdout-frac")
    args = ap.parse_args()

    # If origin_start/origin_end are given, treat them as the effective start/end
    if args.origin_start is not None:
        args.start = args.origin_start
    if args.origin_end is not None:
        args.end = args.origin_end

    input_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    (outdir / "details").mkdir(parents=True, exist_ok=True)
    (outdir / "plots").mkdir(parents=True, exist_ok=True)

    # Load & returns
    df = load_prices_with_stacked_header(input_path, args.price_col, args.sheet)
    if args.start:
        df = df[df["Date"] >= pd.to_datetime(args.start)]
    if args.end:
        df = df[df["Date"] <= pd.to_datetime(args.end)]
    df = df.reset_index(drop=True)

    percent = str(args.percent).lower() in {"true","1","yes","y"}
    rescale_flag = str(args.rescale).lower() in {"true","1","yes","y"}
    px = df[args.price_col].astype(float)
    ret_all = (100.0 * np.log(px).diff()) if percent else np.log(px).diff()
    ret_all.index = df["Date"]
    ret_all = ret_all.replace([np.inf, -np.inf], np.nan).dropna()

    # Chronological split
    if args.split_date:
        split_date = pd.to_datetime(args.split_date)
        ret_tr = ret_all[ret_all.index < split_date]
        ret_te = ret_all[ret_all.index >= split_date]
    else:
        n = len(ret_all)
        test_n = max(1, int(round(n * float(args.holdout_frac))))
        split_idx = n - test_n
        ret_tr = ret_all.iloc[:split_idx]
        ret_te = ret_all.iloc[split_idx:]

    if len(ret_tr) < 50:
        raise ValueError("Training slice too short after split. Adjust --start/--end or reduce --holdout-frac.")
    if len(ret_te) < 1:
        raise ValueError("No observations in TEST slice. Lower --holdout-frac or change --split-date.")

    # Save split summary
    split_info = {
        "full": {"n": int(len(ret_all)), "first": str(ret_all.index[0].date()), "last": str(ret_all.index[-1].date())},
        "train": {"n": int(len(ret_tr)), "first": str(ret_tr.index[0].date()), "last": str(ret_tr.index[-1].date())},
        "test": {"n": int(len(ret_te)), "first": str(ret_te.index[0].date()), "last": str(ret_te.index[-1].date())},
        "params": {"holdout_frac": args.holdout_frac, "split_date": args.split_date}
    }
    with open(outdir / "split_summary.json", "w") as f:
        json.dump(split_info, f, indent=2)

    rows: List[Dict[str, Any]] = []
    results_map: Dict[str, Any] = {}

    # ---------------- Fit grid on TRAIN ONLY ----------------
    for p in args.p_list:
        for q in args.q_list:
            for dist in args.dists:
                tag = spec_tag_str(p, q, dist, args.mean, args.ar_lags)
                print(f"== Fitting (TRAIN) {tag} ==")
                try:
                    am, res = fit_one(ret_tr, p=p, q=q, dist=dist, mean=args.mean,
                                      ar_lags=args.ar_lags, rescale=rescale_flag, cov_type=args.cov_type)
                    converged = bool(getattr(res, "converged", getattr(res, "convergence_flag", 0) == 0))

                    # Residuals and IC (TRAIN)
                    std_resid = np.asarray(res.std_resid)
                    std_resid = std_resid[np.isfinite(std_resid)]
                    llf, aic, bic, hqic, k, T = info_criteria(res)

                    # Persistence
                    params = res.params
                    alpha_sum = float(np.nansum([float(v) for k2, v in params.items() if str(k2).startswith("alpha[")]))
                    beta_sum  = float(np.nansum([float(v) for k2, v in params.items() if str(k2).startswith("beta[")]))
                    persistence = alpha_sum + beta_sum
                    half_life = -math.log(2) / math.log(persistence) if (0 < persistence < 1) else None

                    # Dist params (if present)
                    df_nu = params.get("nu", np.nan)
                    skew_lambda = params.get("lambda", np.nan)

                    # Diagnostics — TRAIN p-values only
                    arch_lm_LM, arch_lm_p_LM, arch_lm_F, arch_lm_p_F = arch_lm_version_safe(std_resid, lags=args.arch_lags)
                    _, lbQ_sq_p = lb_test(std_resid**2, lags=args.lb_lags)

                    # Row
                    rows.append({
                        "tag": tag, "p": p, "q": q, "dist": dist, "mean": args.mean, "ar_lags": args.ar_lags,
                        "converged": converged, "bic": bic, "aic": aic, "hqic": hqic, "llf": llf,
                        "alpha_sum": alpha_sum, "beta_sum": beta_sum, "persistence": persistence,
                        "half_life_days": half_life,
                        "df_nu": None if np.isnan(df_nu) else float(df_nu),
                        "skew_lambda": None if np.isnan(skew_lambda) else float(skew_lambda),
                        "nobs_train": T,
                        f"LB_sq_p({args.lb_lags})": lbQ_sq_p,
                        f"ARCHLM_p(LM,{args.arch_lags})": arch_lm_p_LM,
                        f"ARCHLM_p(F,{args.arch_lags})": arch_lm_p_F,
                        "note": ""
                    })
                    results_map[tag] = res

                    # Artifacts per model (TRAIN)
                    ddir = outdir / "details" / tag
                    ddir.mkdir(parents=True, exist_ok=True)
                    with open(ddir / "summary_train.txt", "w") as f:
                        f.write(str(res.summary()))
                    pd.DataFrame({
                        "resid_train": res.resid,
                        "cond_vol_train": res.conditional_volatility,
                        "std_resid_train": std_resid[-len(res.resid):] if len(std_resid) >= len(res.resid) else np.nan
                    }).to_csv(ddir / "residuals_train.csv", index=False)

                except Exception as e:
                    rows.append({
                        "tag": tag, "p": p, "q": q, "dist": dist, "mean": args.mean, "ar_lags": args.ar_lags,
                        "converged": False, "bic": None, "aic": None, "hqic": None, "llf": None,
                        "alpha_sum": None, "beta_sum": None, "persistence": None, "half_life_days": None,
                        "df_nu": None, "skew_lambda": None, "nobs_train": None,
                        f"LB_sq_p({args.lb_lags})": None,
                        f"ARCHLM_p(LM,{args.arch_lags})": None,
                        f"ARCHLM_p(F,{args.arch_lags})": None,
                        "note": str(e)
                    })
                finally:
                    if args.save_plots and tag in results_map:
                        res = results_map[tag]
                        std_resid = np.asarray(res.std_resid)
                        std_resid = std_resid[np.isfinite(std_resid)]
                        save_plots(ret_tr.index, res, std_resid, outdir, tag)
                        plt.close('all')

    # ---------------- Leaderboard & Overview (TRAIN ICs) ----------------
    df_rows = pd.DataFrame(rows)
    if 'note' not in df_rows.columns:
        df_rows['note'] = ""
    df_sorted = df_rows.sort_values(by=["bic", "aic", "hqic"], na_position="last").reset_index(drop=True)

    outdir.mkdir(parents=True, exist_ok=True)
    # CSV at 4dp
    (outdir / "model_comparison_trainIC.csv").write_text(df_sorted.to_csv(index=False, float_format="%.4f"))

    # Markdown summary (TRAIN p-values only for diagnostics, 4dp)
    with open(outdir / "model_comparison_trainIC.md", "w") as f:
        show_cols = ["tag","p","q","dist","mean","ar_lags","converged","bic","aic","hqic","llf",
                     "persistence","half_life_days","df_nu","skew_lambda","nobs_train",
                     f"LB_sq_p({args.lb_lags})", f"ARCHLM_p(LM,{args.arch_lags})", f"ARCHLM_p(F,{args.arch_lags})",
                     "note"]
        show_cols = [c for c in show_cols if c in df_sorted.columns]
        md_df = format_float_cols_as_str(df_sorted[show_cols], ndp=4)
        try:
            f.write(md_df.to_markdown(index=False))
        except Exception:
            f.write(md_df.to_string(index=False))

    # Build overview (trim columns; diagnostics = p-values only)
    lb_col = f"LB_sq_p({args.lb_lags})"
    lm_col = f"ARCHLM_p(LM,{args.arch_lags})"
    fp_col = f"ARCHLM_p(F,{args.arch_lags})"

    base_cols = [
        "tag", "converged", "bic", "aic", "hqic", "llf",
        "persistence", "half_life_days",
        "df_nu", "skew_lambda",
        "nobs_train",
        lb_col, lm_col, fp_col,
        "note"
    ]
    overview_cols = [c for c in base_cols if c in df_sorted.columns]
    overview_df = df_sorted[overview_cols].copy()

    # CSV copy of the overview (4dp)
    (outdir / "overview_trainIC.csv").write_text(overview_df.to_csv(index=False, float_format="%.4f"))

    # Write Excel with bolded best ICs + 4dp formatting
    try:
        with pd.ExcelWriter(outdir / "model_comparison_trainIC.xlsx", engine="openpyxl") as xw:
            style_bold_best_ics_and_4dp(df_sorted, "leaderboard_trainIC", xw)
            style_bold_best_ics_and_4dp(overview_df, "overview_trainIC", xw)
    except Exception as e:
        print(f"[WARN] Writing styled Excel failed: {e} (CSVs still written at 4dp)")

    # ---------------- Top-K detailed diagnostics (TRAIN p-values only, 4dp) ----------------
    top_k = int(args.top_k)
    top_df = df_sorted.head(top_k).copy()
    report_lines = [f"# Top {top_k} GARCH specs (TRAIN ICs) – residual diagnostics (p-values only, 4dp)", ""]
    diag_table_rows = []

    for _, row in top_df.iterrows():
        tag = row["tag"]
        res = results_map.get(tag, None)
        if res is None:
            continue

        std_resid = np.asarray(res.std_resid)
        std_resid = std_resid[np.isfinite(std_resid)]

        arch_lm_LM, arch_lm_p, arch_lm_F, arch_lm_Fp = arch_lm_version_safe(std_resid, lags=args.arch_lags)
        _, lbQ_r_p = lb_test(std_resid, lags=args.lb_lags)
        _, lbQ_sq_p = lb_test(std_resid**2, lags=args.lb_lags)
        jb, jb_p, skv, ek = norm_tests(std_resid)
        en = engle_ng_tests(std_resid)

        # JSON keeps full stats (unchanged precision)
        ddir = outdir / "details" / tag
        with open(ddir / "diagnostics_train.json", "w") as fjson:
            json.dump({
                "arch_lm": {"lags": args.arch_lags, "LM": arch_lm_LM, "LM_p": arch_lm_p, "F": arch_lm_F, "F_p": arch_lm_Fp},
                "lb_resid": {"lags": args.lb_lags, "p": lbQ_r_p},
                "lb_sq": {"lags": args.lb_lags, "p": lbQ_sq_p},
                "normality": {"p": jb_p, "JB": jb, "skew": skv, "excess_kurtosis": ek},
                "engle_ng": {"sign_p": en['sign'][1], "neg_size_p": en['neg_size'][1],
                             "pos_size_p": en['pos_size'][1], "joint_p": en['joint_F'][1]}
            }, fjson, indent=2)

        # Bullets at 4dp
        report_lines += [
            f"## {tag}",
            "",
            f"- BIC (train): {row['bic']:.4f} | AIC (train): {row['aic']:.4f} | HQIC (train): {row['hqic']:.4f} | logLik: {row['llf']:.4f}",
            f"- Persistence (∑α+∑β): {row['persistence']:.4f} | Half-life (days): {row['half_life_days'] if row['half_life_days'] is None else f'{row['half_life_days']:.4f}'}",
            f"- ARCH–LM({args.arch_lags}) p-values: LM={arch_lm_p:.4f}, F={arch_lm_Fp:.4f}",
            f"- Ljung–Box Q({args.lb_lags}) p-values: resid={lbQ_r_p:.4f}, squared={lbQ_sq_p:.4f}",
            f"- Jarque–Bera p-value: {jb_p:.4f}",
            f"- Engle–Ng p-values: sign={en['sign'][1]:.4f}; neg-size={en['neg_size'][1]:.4f}; "
            f"pos-size={en['pos_size'][1]:.4f}; joint={en['joint_F'][1]:.4f}",
            ""
        ]

        diag_table_rows.append({
            "tag": tag,
            "BIC_train": row["bic"], "AIC_train": row["aic"], "HQIC_train": row["hqic"],
            "persistence": row["persistence"], "half_life": row["half_life_days"],
            f"ARCHLM_p({args.arch_lags})": arch_lm_p,
            f"ARCHLM_Fp({args.arch_lags})": arch_lm_Fp,
            f"LB_resid_p({args.lb_lags})": lbQ_r_p,
            f"LB_sq_p({args.lb_lags})": lbQ_sq_p,
            "JB_p": jb_p,
            "EN_sign_p": en["sign"][1], "EN_neg_size_p": en["neg_size"][1],
            "EN_pos_size_p": en["pos_size"][1], "EN_joint_p": en["joint_F"][1]
        })

    report_path = outdir / "topK_diagnostics_train.md"
    with open(report_path, "w") as fmd:
        fmd.write("\n".join(report_lines))
        if len(diag_table_rows) > 0:
            fmd.write("\n\n---\n\n")
            md_df = pd.DataFrame(diag_table_rows)
            md_df = format_float_cols_as_str(md_df, ndp=4)
            try:
                fmd.write(md_df.to_markdown(index=False))
            except Exception:
                fmd.write(md_df.to_string(index=False))

    if len(diag_table_rows) > 0:
        try:
            with pd.ExcelWriter(outdir / "model_comparison_trainIC.xlsx", mode="a", engine="openpyxl", if_sheet_exists="replace") as xw:
                style_plain_4dp(pd.DataFrame(diag_table_rows), "topK_diag_train", xw)
        except Exception:
            try:
                with pd.ExcelWriter(outdir / "topK_diagnostics_train.xlsx") as xw2:
                    style_plain_4dp(pd.DataFrame(diag_table_rows), "topK_diag_train", xw2)
            except Exception:
                pass

    # ---------------- All-model text summaries (TRAIN) ----------------
    summaries_path = outdir / "all_model_summaries_train.txt"
    with open(summaries_path, "w") as ftxt:
        for _, row in df_sorted.iterrows():
            tag = row["tag"]
            ftxt.write(f"{'='*80}\n{tag}\n{'='*80}\n")
            res = results_map.get(tag)
            if res is None:
                ftxt.write("(no summary available)\n\n")
            else:
                ftxt.write(str(res.summary()) + "\n\n")

    # Convenience: write which spec is best by each IC (TRAIN)
    bests = {}
    for ic in ["bic","aic","hqic"]:
        try:
            bests[ic] = df_sorted.loc[df_sorted[ic].idx_min(), "tag"]
        except Exception:
            try:
                bests[ic] = df_sorted.sort_values(ic).iloc[0]["tag"]
            except Exception:
                bests[ic] = None
    with open(outdir / "winners_trainIC.json", "w") as fw:
        json.dump(bests, fw, indent=2)

    print("== Done ==")
    print(f"Split summary: {outdir/'split_summary.json'}")
    print(f"Leaderboard (train ICs): {outdir/'model_comparison_trainIC.csv'} / {outdir/'model_comparison_trainIC.xlsx'}")
    print(f"Overview (train ICs): {outdir/'overview_trainIC.csv'} (also in model_comparison_trainIC.xlsx → 'overview_trainIC')")
    print(f"TopK report (train, p-values only, 4dp): {report_path}")
    print("Per-model artifacts: details/<tag>/ (summary_train.txt, diagnostics_train.json, residuals_train.csv) and plots/<tag>/*.png (if --save_plots)")
    print(f"Winners by IC (train): {outdir/'winners_trainIC.json'}")

if __name__ == "__main__":
    main()
