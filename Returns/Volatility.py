# Revised script with window-aware alignment and execution on the uploaded file.
# It reads '/mnt/data/Data.xlsx', computes outputs (excluding 1-day vol), saves an Excel, and previews a few sheets.

import re
from datetime import datetime
from typing import Dict, List

import numpy as np
import pandas as pd

# ===== USER CONFIG (for this run) =====
INPUT_PATH = "Data.xlsx"              # uploaded by you
SHEET_NAME = 0                        # 0 = first sheet
WINDOWS = [5, 10, 15]                 # 1-day REMOVED by default
TRADING_DAYS = 252
ALIGN_TO_ORIGIN = True                # place realized (t+1..t+w) on row t by shifting -w
EXPORT_VARIANCE_SHEETS = True
OUTPUT_PATH = "Volatility_Clean.xlsx" # new naming convention
# =====================================

def read_raw_no_header(path: str, sheet_name=0) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name, header=None)

def detect_header_row(df_raw: pd.DataFrame, max_scan_rows: int = 10) -> int:
    best_row, best_score = 0, -1e9
    for r in range(min(max_scan_rows, len(df_raw))):
        row = df_raw.iloc[r]
        str_mask = row.apply(lambda x: isinstance(x, str))
        num_strings = str_mask.sum()
        total = row.shape[0]
        contains_date_word = any(isinstance(x, str) and x.strip().lower() in
                                 ["date", "day", "time", "timestamp"] for x in row)
        contains_index_suffix = any(isinstance(x, str) and
                                    bool(re.search(r"\bindex\b$", str(x).strip(), flags=re.I)) for x in row)
        contains_many_strings = num_strings / max(total, 1) >= 0.5
        num_nans = row.isna().sum()
        score = 0
        score += 3 if contains_date_word else 0
        score += 2 if contains_index_suffix else 0
        score += 1 if contains_many_strings else 0
        score += -0.1 * num_nans
        idx_like = sum(1 for x in row if isinstance(x, str) and
                       (str(x).strip().endswith("Index") or re.match(r"^[A-Z]{2,5}(\s|$)", str(x).strip())))
        score += 0.2 * idx_like
        if score > best_score:
            best_score, best_row = score, r
    return best_row

def rebuild_from_header(df_raw: pd.DataFrame, header_row: int) -> pd.DataFrame:
    headers = df_raw.iloc[header_row].tolist()
    df = df_raw.iloc[header_row + 1:].copy()
    df.columns = [("Unnamed_" + str(i)) if pd.isna(h) else str(h).strip() for i, h in enumerate(headers)]
    df = df.dropna(how="all")
    date_like_cols = [c for c in df.columns if str(c).strip().lower() in ["date", "day", "time", "timestamp"]]
    date_col = date_like_cols[0] if date_like_cols else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[~df[date_col].isna()].sort_values(date_col)
    cols = [date_col] + [c for c in df.columns if c != date_col]
    df = df[cols]
    if date_col != "Date":
        df = df.rename(columns={date_col: "Date"})
    return df

def coerce_returns_frame(df: pd.DataFrame, min_numeric_ratio: float = 0.5) -> pd.DataFrame:
    out = pd.DataFrame({"Date": df["Date"]})
    for c in df.columns:
        if c == "Date":
            continue
        s = df[c].astype(str).str.replace(r"[,\s%]", "", regex=True).replace({"": np.nan})
        vals = pd.to_numeric(s, errors="coerce")
        if vals.notna().mean() >= min_numeric_ratio:
            out[c] = vals
    return out

def compute_rolling_std_vol(returns_df: pd.DataFrame, windows: List[int],
                            trading_days: int = 252, annualize: bool = True) -> Dict[int, pd.DataFrame]:
    out = {}
    work = returns_df.copy().sort_values("Date").set_index("Date")
    for w in windows:
        vol = pd.DataFrame(index=work.index)
        for col in work.columns:
            series = pd.to_numeric(work[col], errors="coerce").astype(float)
            rv = series.rolling(window=w, min_periods=w).std(ddof=0)  # population std
            vol[col] = rv * np.sqrt(trading_days) if annualize else rv
        out[w] = vol.reset_index()
    return out

def compute_aggregated_realized_vol(returns_df: pd.DataFrame, windows: List[int],
                                    trading_days: int = 252, annualize: bool = True) -> Dict[int, pd.DataFrame]:
    out = {}
    work = returns_df.copy().sort_values("Date").set_index("Date")
    for w in windows:
        vol = pd.DataFrame(index=work.index)
        for col in work.columns:
            series = pd.to_numeric(work[col], errors="coerce").astype(float)
            sumsq = (series ** 2).rolling(window=w, min_periods=w).sum()
            rv = np.sqrt(sumsq)
            vol[col] = rv * np.sqrt(trading_days / w) if annualize else rv
        out[w] = vol.reset_index()
    return out

def compute_aggregated_realized_variance(returns_df: pd.DataFrame, windows: List[int],
                                         trading_days: int = 252, annualize: bool = True) -> Dict[int, pd.DataFrame]:
    out = {}
    work = returns_df.copy().sort_values("Date").set_index("Date")
    for w in windows:
        var_df = pd.DataFrame(index=work.index)
        for col in work.columns:
            series = pd.to_numeric(work[col], errors="coerce").astype(float)
            sumsq = (series ** 2).rolling(window=w, min_periods=w).sum()
            var_df[col] = sumsq * (trading_days / w) if annualize else sumsq
        out[w] = var_df.reset_index()
    return out

def prices_to_returns(df_prices: pd.DataFrame, log=False) -> pd.DataFrame:
    out = pd.DataFrame({"Date": df_prices["Date"]})
    for c in df_prices.columns:
        if c == "Date":
            continue
        p = pd.to_numeric(df_prices[c], errors="coerce")
        if log:
            out[c] = np.log(p).diff()
        else:
            out[c] = p.pct_change()
    return out.dropna(subset=[c for c in out.columns if c != "Date"], how="all")

def align_to_origin_w(df: pd.DataFrame, w: int) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c != "Date":
            out[c] = out[c].shift(-w)  # place sum over (t+1..t+w) on row t
    return out

def main():
    df_raw = read_raw_no_header(INPUT_PATH, sheet_name=SHEET_NAME)
    hdr = detect_header_row(df_raw, max_scan_rows=10)
    df_clean = rebuild_from_header(df_raw, hdr)

    returns_like = coerce_returns_frame(df_clean, min_numeric_ratio=0.5)

    price_like_cols = []
    for c in returns_like.columns:
        if c == "Date":
            continue
        s = returns_like[c].dropna()
        if not s.empty and s.abs().median() > 1.0:
            price_like_cols.append(c)
    if price_like_cols:
        print("WARNING: These columns look price-like (median |value| > 1). Convert to returns if needed:", price_like_cols)

    # ---- SAFETY: drop any accidental 1-day window from config ----
    windows = [w for w in WINDOWS if w != 1]

    std_raw = compute_rolling_std_vol(returns_like, windows, TRADING_DAYS, annualize=False)
    std_ann = compute_rolling_std_vol(returns_like, windows, TRADING_DAYS, annualize=True)

    agg_vol_raw = compute_aggregated_realized_vol(returns_like, windows, TRADING_DAYS, annualize=False)
    agg_vol_ann = compute_aggregated_realized_vol(returns_like, windows, TRADING_DAYS, annualize=True)

    agg_var_raw = compute_aggregated_realized_variance(returns_like, windows, TRADING_DAYS, annualize=False) if EXPORT_VARIANCE_SHEETS else {}
    agg_var_ann = compute_aggregated_realized_variance(returns_like, windows, TRADING_DAYS, annualize=True)  if EXPORT_VARIANCE_SHEETS else {}

    if ALIGN_TO_ORIGIN:
        for w in windows:
            agg_vol_raw[w] = align_to_origin_w(agg_vol_raw[w], w)
            agg_vol_ann[w] = align_to_origin_w(agg_vol_ann[w], w)
            if EXPORT_VARIANCE_SHEETS:
                agg_var_raw[w] = align_to_origin_w(agg_var_raw[w], w)
                agg_var_ann[w] = align_to_origin_w(agg_var_ann[w], w)

    # ---- NEW NAMING: fixed file name 'Volatility_Clean.xlsx' ----
    out_path = OUTPUT_PATH or "Volatility_Clean.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for w, dfw in std_raw.items():
            dfw.to_excel(writer, sheet_name=f"Vol_{w}d_raw", index=False)
        for w, dfw in std_ann.items():
            dfw.to_excel(writer, sheet_name=f"Vol_{w}d_ann", index=False)
        for w, dfw in agg_vol_raw.items():
            dfw.to_excel(writer, sheet_name=f"AggVol_{w}d_raw", index=False)
        for w, dfw in agg_vol_ann.items():
            dfw.to_excel(writer, sheet_name=f"AggVol_{w}d_ann", index=False)
        if EXPORT_VARIANCE_SHEETS:
            for w, dfw in agg_var_raw.items():
                dfw.to_excel(writer, sheet_name=f"AggVar_{w}d_raw", index=False)
            for w, dfw in agg_var_ann.items():
                dfw.to_excel(writer, sheet_name=f"AggVar_{w}d_ann", index=False)

    print("Saved:", out_path)
    all_sheets = (
        [f"Vol_{w}d_raw" for w in windows] +
        [f"Vol_{w}d_ann" for w in windows] +
        [f"AggVol_{w}d_raw" for w in windows] +
        [f"AggVol_{w}d_ann" for w in windows]
    )
    if EXPORT_VARIANCE_SHEETS:
        all_sheets += [f"AggVar_{w}d_raw" for w in windows] + [f"AggVar_{w}d_ann" for w in windows]
    print("Sheets:", all_sheets)

if __name__ == "__main__":
    main()
