#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-
"""
Rolling GARCH(p,q) with user-specified specification
====================================================
- Loads a price series from an Excel file with "stacked" headers.
- Computes log or percent log returns.
- Runs a **single-spec** rolling GARCH(p,q) with chosen distribution and mean.
- Uses a fixed rolling window length.
- Outputs parameter estimates and basic diagnostics per origin date.

usage: 
python3 garch_rolling_features_v1.py \
  --input Data.xlsx \
  --price-col "SPX Index" \
  --window 1000 \
  --p 1 --q 1 --dist ged \
  --origin-start 2010-01-01 \
  --origin-end   2019-12-31 \
  --output Rolling_GARCH_ged_const_SPX.xlsx


Defaults: GARCH(1,1) with GED innovations and Constant mean.
"""
import argparse
import re
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import warnings

from arch import arch_model

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _now_iso_z():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def emit(log_path: Path, event: str, level: str = "INFO", **fields):
    def _fmt(k, v):
        if isinstance(v, float):
            return f"{k}={v:.6g}"
        return f"{k}={v}"
    line = f"{_now_iso_z()} | {level:<5} | {event} | " + " ".join(_fmt(k, v) for k, v in fields.items())
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def sanitize_for_filename(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(s).strip()).strip("_")


def _comma_decimal_to_float(s):
    if pd.isna(s):
        return np.nan
    if isinstance(s, (int, float, np.number)):
        return float(s)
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


def _find_dates_row(df):
    col0 = df.columns[0]
    mask = df[col0].astype(str).apply(_is_dates_token)
    idxs = mask[mask].index
    return None if len(idxs) == 0 else idxs[0]


def load_prices_with_stacked_header(path, price_col, sheet_name=None) -> pd.DataFrame:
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
        raise ValueError(f"Price column '{price_col}' not found.")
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


def build_arg_parser():
    p = argparse.ArgumentParser(
        description="Rolling GARCH(p,q) with user-specified dist/mean. Outputs parameter estimates per origin."
    )
    p.add_argument("--input", required=True, help="Path to Excel file (e.g., Data.xlsx)")
    p.add_argument("--price-col", required=True, help='Column name with the price series (e.g., "SPX Index")')
    p.add_argument("--sheet", default=None, help="Excel sheet name (default: auto-scan stacked header)")
    p.add_argument("--start", type=str, default=None, help="Start date (YYYY-MM-DD)")
    p.add_argument("--end", type=str, default=None, help="End date (YYYY-MM-DD)")

    # Origin-date filter for the *output* rows
    p.add_argument(
        "--origin-start",
        type=str,
        default=None,
        help="Earliest origin date to keep in output (YYYY-MM-DD)"
    )
    p.add_argument(
        "--origin-end",
        type=str,
        default=None,
        help="Latest origin date to keep in output (YYYY-MM-DD)"
    )

    g_ret = p.add_mutually_exclusive_group()
    g_ret.add_argument("--percent-returns", dest="percent_returns", action="store_true",
                       help="Use 100 * log returns (default)")
    g_ret.add_argument("--log-returns", dest="percent_returns", action="store_false",
                       help="Use plain log returns")
    p.set_defaults(percent_returns=True)

    p.add_argument("--rescale", action="store_true",
                   help="arch_model rescale=True (default False)")

    # GARCH specification
    p.add_argument("--p", type=int, default=1, help="ARCH order p (default 1)")
    p.add_argument("--q", type=int, default=1, help="GARCH order q (default 1)")
    p.add_argument("--dist", type=str, default="ged",
                   choices=["ged", "t", "normal", "skewt"],
                   help="Innovation distribution (default: ged)")
    p.add_argument("--mean", type=str, default="Constant",
                   choices=["Zero", "Constant", "AR"],
                   help="Mean specification (default: Constant)")
    p.add_argument("--ar-lags", type=int, default=1,
                   help="Number of AR lags if mean=AR (default 1)")

    # Rolling window
    p.add_argument("--window", type=int, required=True,
                   help="Fixed rolling window size (e.g., 750, 1000)")

    # Optimiser / output
    p.add_argument("--opt-tol", type=float, default=1e-8,
                   help="Optimizer tolerance (default 1e-8)")
    p.add_argument("--maxiter", type=int, default=2000,
                   help="Optimizer maximum iterations (default 2000)")
    p.add_argument("--output", type=str, default=None,
                   help="Output Excel filename (default auto-generated)")
    p.add_argument("--log-dir", type=str, default="logs",
                   help="Directory to write logs")
    p.add_argument("--progress-every", type=int, default=1,
                   help="Emit progress every N origins (default 1)")

    return p


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    input_path = args.input
    price_col = args.price_col
    sheet_name = args.sheet

    start_date = pd.to_datetime(args.start) if args.start else None
    end_date = pd.to_datetime(args.end) if args.end else None

    origin_start = pd.to_datetime(args.origin_start) if args.origin_start else None
    origin_end = pd.to_datetime(args.origin_end) if args.origin_end else None

    use_percent_returns = bool(args.percent_returns)
    rescale_flag = bool(args.rescale)

    p_order = int(args.p)
    q_order = int(args.q)
    dist_name = args.dist.lower()
    mean_spec_input = args.mean
    ar_lags = int(args.ar_lags)

    window = int(args.window)
    if window <= 5:
        raise ValueError("Rolling window (--window) should be > 5; use e.g. 750 or 1000.")

    if mean_spec_input == "AR" and ar_lags < 1:
        raise ValueError("If mean=AR, please set --ar-lags >= 1.")

    # Map mean spec to arch_model
    if mean_spec_input == "Zero":
        mean_spec = "Zero"
        lags = None
    elif mean_spec_input == "Constant":
        mean_spec = "Constant"
        lags = None
    else:  # "AR"
        mean_spec = "ARX"
        lags = ar_lags

    spec_str = "GARCH({},{})-{}-{}".format(
        p_order, q_order, dist_name.upper(), mean_spec_input
    )

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / ("rolling_{}_{}.log".format(
        sanitize_for_filename(spec_str),
        datetime.now().strftime("%Y%m%d_%H%M%S"))
    )

    # Output file
    if args.output:
        output_xlsx = args.output
    else:
        output_xlsx = "Rolling_{}_params_{}.xlsx".format(
            spec_str,
            sanitize_for_filename(price_col)
        )

    emit(
        log_path,
        "job_started",
        price_col=price_col,
        start_date=str(start_date.date()) if start_date is not None else "None",
        end_date=str(end_date.date()) if end_date is not None else "None",
        p=p_order,
        q=q_order,
        dist=dist_name,
        mean=mean_spec_input,
        ar_lags=ar_lags if mean_spec_input == "AR" else 0,
        window=window,
        percent_returns=use_percent_returns,
        rescale_flag=rescale_flag,
        origin_start=str(origin_start.date()) if origin_start is not None else "None",
        origin_end=str(origin_end.date()) if origin_end is not None else "None",
    )

    # Load data
    idx = load_prices_with_stacked_header(input_path, price_col, sheet_name)
    if start_date is not None:
        idx = idx[idx["Date"] >= start_date]
    if end_date is not None:
        idx = idx[idx["Date"] <= end_date]
    idx = idx.reset_index(drop=True)

    # Returns
    if use_percent_returns:
        idx["Ret"] = 100.0 * np.log(idx[price_col]).diff()
    else:
        idx["Ret"] = np.log(idx[price_col]).diff()
    idx = idx.dropna(subset=["Ret"]).reset_index(drop=True)

    emit(
        log_path,
        "data_ready",
        rows=len(idx),
        first_date=str(idx["Date"].min().date()),
        last_date=str(idx["Date"].max().date()),
    )

    returns = idx["Ret"]

    first_origin = window - 1
    last_origin = len(returns) - 1
    total_iter = last_origin - first_origin + 1
    if total_iter <= 0:
        raise ValueError("Not enough data to start rolling. Check window size and date filters.")

    emit(
        log_path,
        "fit_plan",
        first_origin=int(first_origin),
        last_origin=int(last_origin),
        total=int(total_iter),
    )

    dates = []
    W_used = []
    converged = []

    omega = []
    # generic alpha/beta columns based on p,q
    alpha_cols = ["alpha{}".format(i) for i in range(1, p_order + 1)]
    beta_cols = ["beta{}".format(j) for j in range(1, q_order + 1)]
    alpha_vals = {col: [] for col in alpha_cols}
    beta_vals = {col: [] for col in beta_cols}

    nu_shape = []
    skew_lambda = []

    phi_sum = []
    stationary = []
    long_run_var = []

    AICs = []
    BICs = []
    LLs = []

    # t-stats and p-values
    omega_t = []
    omega_p = []
    alpha_t = {col + "_t": [] for col in alpha_cols}
    alpha_p = {col + "_p": [] for col in alpha_cols}
    beta_t = {col + "_t": [] for col in beta_cols}
    beta_p = {col + "_p": [] for col in beta_cols}
    nu_t = []
    nu_p = []
    skew_t = []
    skew_pval = []

    warm_params = None

    for ctr, i in enumerate(range(first_origin, last_origin + 1), start=1):
        train_start = i - (window - 1)
        y = returns.iloc[train_start: i + 1]

        m = arch_model(
            y,
            mean=mean_spec,
            lags=lags,
            vol="GARCH",
            p=p_order,
            q=q_order,
            dist=dist_name,
            rescale=rescale_flag,
        )

        try:
            r = m.fit(
                starting_values=warm_params,
                disp="off",
                show_warning=False,
                tol=float(args.opt_tol),
                options={"maxiter": int(args.maxiter)},
            )
            warm_params = r.params
            ok = bool(getattr(r, "converged", getattr(r, "convergence_flag", 0) == 0))
        except Exception as e:
            r = None
            ok = False
            emit(
                log_path,
                "fit_error",
                level="WARN",
                i=i,
                W=window,
                error=str(e),
            )

        origin_date = idx["Date"].iloc[i]
        dates.append(origin_date)
        W_used.append(window)
        converged.append(ok)

        if r is None:
            omega.append(np.nan)
            for col in alpha_cols:
                alpha_vals[col].append(np.nan)
            for col in beta_cols:
                beta_vals[col].append(np.nan)
            nu_shape.append(np.nan)
            skew_lambda.append(np.nan)
            phi_sum.append(np.nan)
            stationary.append(False)
            long_run_var.append(np.nan)
            AICs.append(np.nan)
            BICs.append(np.nan)
            LLs.append(np.nan)
            omega_t.append(np.nan)
            omega_p.append(np.nan)
            for key in alpha_t:
                alpha_t[key].append(np.nan)
            for key in alpha_p:
                alpha_p[key].append(np.nan)
            for key in beta_t:
                beta_t[key].append(np.nan)
            for key in beta_p:
                beta_p[key].append(np.nan)
            nu_t.append(np.nan)
            nu_p.append(np.nan)
            skew_t.append(np.nan)
            skew_pval.append(np.nan)
        else:
            params = r.params

            def pget(name):
                try:
                    return float(params.get(name, np.nan))
                except Exception:
                    try:
                        return float(params[name])
                    except Exception:
                        return np.nan

            om = pget("omega")
            omega.append(om)

            # alphas and betas
            alpha_list = []
            for k in range(1, p_order + 1):
                val = pget("alpha[{}]".format(k))
                alpha_vals["alpha{}".format(k)].append(val)
                alpha_list.append(val)

            beta_list = []
            for k in range(1, q_order + 1):
                val = pget("beta[{}]".format(k))
                beta_vals["beta{}".format(k)].append(val)
                beta_list.append(val)

            # shape / skew params
            nu_val = pget("nu")
            lam_val = pget("lambda")
            nu_shape.append(nu_val)
            skew_lambda.append(lam_val)

            # persistence and long-run variance
            phi = sum(x for x in alpha_list + beta_list if np.isfinite(x))
            phi_sum.append(phi)
            is_stat = bool(np.isfinite(phi) and phi < 1.0)
            stationary.append(is_stat)
            lr_var = (om / (1.0 - phi)) if (np.isfinite(om) and is_stat and phi < 0.999999) else np.nan
            long_run_var.append(lr_var)

            # ICs and log-likelihood
            AICs.append(getattr(r, "aic", np.nan))
            BICs.append(getattr(r, "bic", np.nan))
            LLs.append(getattr(r, "loglikelihood", np.nan))

            # t-values and p-values
            def sget(attr, key):
                try:
                    vec = getattr(r, attr)
                    if isinstance(vec, (pd.Series, dict)):
                        return float(vec.get(key, np.nan))
                    else:
                        return float(pd.Series(vec, index=params.index).get(key, np.nan))
                except Exception:
                    return np.nan

            omega_t.append(sget("tvalues", "omega"))
            omega_p.append(sget("pvalues", "omega"))

            for k in range(1, p_order + 1):
                key = "alpha[{}]".format(k)
                col = "alpha{}".format(k)
                alpha_t[col + "_t"].append(sget("tvalues", key))
                alpha_p[col + "_p"].append(sget("pvalues", key))

            for k in range(1, q_order + 1):
                key = "beta[{}]".format(k)
                col = "beta{}".format(k)
                beta_t[col + "_t"].append(sget("tvalues", key))
                beta_p[col + "_p"].append(sget("pvalues", key))

            if dist_name in {"ged", "t"}:
                nu_t.append(sget("tvalues", "nu"))
                nu_p.append(sget("pvalues", "nu"))
            else:
                nu_t.append(np.nan)
                nu_p.append(np.nan)

            if dist_name == "skewt":
                skew_t.append(sget("tvalues", "lambda"))
                skew_pval.append(sget("pvalues", "lambda"))
            else:
                skew_t.append(np.nan)
                skew_pval.append(np.nan)

        if (ctr % max(1, int(args.progress_every))) == 0:
            emit(
                log_path,
                "fit_progress",
                step=ctr,
                total=total_iter,
                pct=round(100.0 * ctr / total_iter, 2),
                origin=str(origin_date.date()),
                W=window,
                converged=ok,
            )

    # Assemble output
    out = {
        "date": dates,
        "W_used": W_used,
        "converged": converged,
        "omega": omega,
        "phi_alpha_sum_plus_beta": phi_sum,
        "stationary": stationary,
        "long_run_var": long_run_var,
        "AIC": AICs,
        "BIC": BICs,
        "loglik": LLs,
        "omega_t": omega_t,
        "omega_p": omega_p,
        "nu_shape": nu_shape,
        "nu_t": nu_t,
        "nu_p": nu_p,
        "skew_lambda": skew_lambda,
        "skew_t": skew_t,
        "skew_p": skew_pval,
        "price_col": [price_col] * len(dates),
        "return_scale": ["percent_log" if use_percent_returns else "log"] * len(dates),
        "model": [spec_str] * len(dates),
    }

    # Add alpha/beta params and stats
    for col in alpha_cols:
        out[col] = alpha_vals[col]
        out[col + "_t"] = alpha_t[col + "_t"]
        out[col + "_p"] = alpha_p[col + "_p"]

    for col in beta_cols:
        out[col] = beta_vals[col]
        out[col + "_t"] = beta_t[col + "_t"]
        out[col + "_p"] = beta_p[col + "_p"]

    res_df = pd.DataFrame(out)
    if origin_start is not None:
        res_df = res_df[res_df["date"] >= origin_start]
    if origin_end is not None:
        res_df = res_df[res_df["date"] <= origin_end]

    res_df.to_excel(output_xlsx, index=False)

    emit(
        log_path,
        "job_finished",
        rows=len(res_df),
        first_date=str(res_df["date"].iloc[0]),
        last_date=str(res_df["date"].iloc[-1]),
        output_xlsx=output_xlsx,
        log=str(log_path),
    )
    print(f"\nSaved parameters: {output_xlsx}\nLog: {log_path}\n")


if __name__ == "__main__":
    main()
