#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Oxylabs Google Trends pipeline — idempotent & robust
- Loads terms from TXT (top to bottom every run)
- Skips any term that already has a valid Excel in OUTPUT_DIR
- Worldwide when GEO="" (omit geo_location) or country (e.g. "US")
- Chunks + stitches to preserve daily granularity where possible
"""

import os
import re
import json
import time
import math
import random
import requests
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from dateutil.parser import parse as dtparse

# ========= USER CONFIG =========
TERMS_FILE = "sentiment_financial_terms_500.txt"  # your TXT file
OUTPUT_DIR = "Trends_Oxylabs"
GEO = ""                     # "" => worldwide, or e.g. "US"
START_DATE = "2004-01-01"
END_DATE   = "2025-01-01"
SAVE_RELATED = True
# ===============================

# Advanced config
FORCE_DAILY = True
CHUNK_DAYS = 220          # helps nudge daily resolution
OVERLAP_DAYS = 45         # overlap for scaling across chunks
THROTTLE_BETWEEN_TERMS = (1.0, 3.0)
MAX_RETRIES = 5
TIMEOUT_SEC = 180
BACKOFF_BASE = 2.0

OXY_ENDPOINT = "https://realtime.oxylabs.io/v1/queries"

# --- Auth ---
OXY_USER = os.getenv("OXYLABS_USERNAME")
OXY_PASS = os.getenv("OXYLABS_PASSWORD")
print(f"Auth OK → user: {OXY_USER} | pass length: {len(OXY_PASS) if OXY_PASS else 0}")

# -------------- helpers --------------

def safe_filename(name: str, maxlen: int = 120) -> str:
    name = name.strip()
    name = re.sub(r"[\\/:*?\"<>|]", "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    return (name[:maxlen]).rstrip(" .")

def _sleep_rand(a: float, b: float) -> None:
    time.sleep(random.uniform(a, b))

def _backoff_sleep(attempt: int) -> None:
    delay = (BACKOFF_BASE ** attempt) + random.random()
    time.sleep(delay)

def load_terms_from_txt(path: str) -> List[str]:
    assert os.path.exists(path), f"Terms file not found: {path}"
    with open(path, "r", encoding="utf-8") as f:
        raw = [ln.strip() for ln in f]
    seen, terms = set(), []
    for t in raw:
        if t and t not in seen:
            seen.add(t)
            terms.append(t)
    return terms

def has_valid_output(xlsx_path: str) -> bool:
    """Return True if file exists AND sheet 'interest_over_time' has date & interest with >=1 row."""
    if not os.path.exists(xlsx_path):
        return False
    try:
        with pd.ExcelFile(xlsx_path) as xf:
            if "interest_over_time" not in xf.sheet_names:
                return False
            df = pd.read_excel(xf, sheet_name="interest_over_time")
            need_cols = {"date", "interest"}
            if not need_cols.issubset(set(df.columns)):
                return False
            return len(df) > 0
    except Exception:
        # corrupt/unreadable -> treat as not valid so we can re-fetch
        return False

# -------------- Oxylabs call --------------

def oxylabs_trends_request(query: str, start_date: str, end_date: str, geo: str = "") -> Optional[Dict]:
    """
    Call google_trends_explore.
    Uses doc-style 'context' and optional 'geo_location'.
    Returns parsed dict or None.
    """
    assert OXY_USER and OXY_PASS, "Set OXYLABS_USERNAME and OXYLABS_PASSWORD env vars."

    payload = {
        "source": "google_trends_explore",
        "query": query,
        "context": [
            {"key": "date_from", "value": start_date},
            {"key": "date_to",   "value": end_date},
            # You can add: {"key": "search_type", "value": "web_search"}, {"key": "category_id", "value": 0}
        ],
        "user_agent_type": "desktop",
    }
    if geo:
        payload["geo_location"] = geo  # omit entirely for worldwide

    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(
                OXY_ENDPOINT,
                auth=(OXY_USER, OXY_PASS),
                json=payload,
                timeout=TIMEOUT_SEC,
            )
            # retry server/network issues
            if r.status_code >= 500 and attempt < MAX_RETRIES - 1:
                _backoff_sleep(attempt); continue
            r.raise_for_status()
            data = r.json()
            content = data["results"][0]["content"]
            # Some failures return empty/HTML; protect json loads
            return json.loads(content)
        except (json.JSONDecodeError, KeyError) as e:
            # Content not JSON or schema unexpected -> retry a few times then give up
            if attempt < MAX_RETRIES - 1:
                print(f"[{query}] Unexpected/empty content ({e}). Retrying…")
                _backoff_sleep(attempt); continue
            print(f"[{query}] Unexpected schema: {e}")
            return None
        except requests.RequestException as e:
            if attempt < MAX_RETRIES - 1:
                print(f"[{query}] Request error ({e}). Retrying…")
                _backoff_sleep(attempt); continue
            print(f"[{query}] Failed after {MAX_RETRIES} attempts: {e}")
            return None

# -------------- parsing --------------

def parse_interest_over_time(trend_data: Dict) -> pd.DataFrame:
    block = (trend_data or {}).get("interest_over_time", [])
    if not block:
        return pd.DataFrame()
    items = block[0].get("items", [])
    kw = block[0].get("keyword", "")
    df = pd.DataFrame(items)

    # Must have 'value'
    if "value" not in df.columns:
        return pd.DataFrame()

    # Parse time robustly (many formats, including weekly labels). Coerce invalid → NaT then drop.
    # This keeps us from crashing when Oxylabs returns non-ISO labels.
    if "time" in df.columns:
        dt = pd.to_datetime(df["time"], errors="coerce", utc=False)
        # Fallback: sometimes the field is called "date"
        if dt.isna().all() and "date" in df.columns:
            dt = pd.to_datetime(df["date"], errors="coerce", utc=False)
        df["date"] = dt.dt.date
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    else:
        return pd.DataFrame()

    # Drop rows where date parsing failed
    df = df.dropna(subset=["date"])

    # Standardize
    df = df.rename(columns={"value": "interest"})
    df["keyword"] = kw

    # keep only what we need
    keep = [c for c in ["date", "interest", "keyword"] if c in df.columns]
    if not {"date", "interest"}.issubset(set(keep)):
        return pd.DataFrame()
    return df[keep].sort_values("date")

def parse_breakdown_by_region(trend_data: Dict) -> pd.DataFrame:
    block = (trend_data or {}).get("breakdown_by_region", [])
    if not block: return pd.DataFrame()
    kw = block[0].get("keyword", "")
    df = pd.DataFrame(block[0].get("items", []))
    if not df.empty: df["keyword"] = kw
    return df

def parse_related_topics(trend_data: Dict) -> pd.DataFrame:
    block = (trend_data or {}).get("related_topics", [])
    if not block: return pd.DataFrame()
    kw = block[0].get("keyword", "")
    rows = []
    for item in block[0].get("items", []):
        topic = item.get("topic", {})
        rows.append({
            "mid": topic.get("mid"),
            "title": topic.get("title"),
            "type": topic.get("type"),
            "value": item.get("value"),
            "formatted_value": item.get("formatted_value"),
            "link": item.get("link"),
            "keyword": kw,
        })
    return pd.DataFrame(rows)

def parse_related_queries(trend_data: Dict) -> pd.DataFrame:
    block = (trend_data or {}).get("related_queries", [])
    if not block: return pd.DataFrame()
    kw = block[0].get("keyword", "")
    df = pd.DataFrame(block[0].get("items", []))
    if not df.empty: df["keyword"] = kw
    return df

# -------------- stitching --------------

def stitch_chunks_with_overlap_scaling(chunks: List[pd.DataFrame], overlap_days: int) -> pd.DataFrame:
    """Scale/append chunks across overlaps. Skips empty/invalid chunks gracefully."""
    valid = []
    for c in chunks:
        if c is None or c.empty:
            continue
        if not {"date", "interest"}.issubset(set(c.columns)):
            continue
        tmp = c.copy()
        tmp["date"] = pd.to_datetime(tmp["date"], errors="coerce").dt.date
        tmp = tmp.dropna(subset=["date"])
        if not tmp.empty:
            valid.append(tmp[["date", "interest"]])

    if not valid:
        return pd.DataFrame()

    stitched = valid[0].copy()
    for nxt in valid[1:]:
        if nxt.empty or stitched.empty:
            stitched = pd.concat([stitched, nxt], ignore_index=True)
            continue

        stitched_end = max(stitched["date"])
        nxt_start    = min(nxt["date"])

        # windows for overlap
        s_ov = stitched[pd.Series(stitched["date"]) >= (pd.to_datetime(stitched_end) - timedelta(days=overlap_days - 1)).date()]
        n_ov = nxt[(pd.Series(nxt["date"]) >= nxt_start) &
                   (pd.Series(nxt["date"]) <= (pd.to_datetime(nxt_start) + timedelta(days=overlap_days - 1)).date())]

        # compute scale
        scale = 1.0
        try:
            joined = s_ov.set_index("date").join(n_ov.set_index("date")[["interest"]],
                                                 how="inner", lsuffix="_prev", rsuffix="_curr")
            if not joined.empty and joined["interest_curr"].sum() > 0:
                scale = joined["interest_prev"].mean() / max(joined["interest_curr"].mean(), 1e-9)
            else:
                s_med = s_ov[s_ov["interest"] > 0]["interest"].tail(14).median()
                n_med = n_ov[n_ov["interest"] > 0]["interest"].head(14).median()
                if pd.notnull(n_med) and n_med:
                    scale = s_med / n_med
        except Exception:
            scale = 1.0

        nxt_scaled = nxt.copy()
        nxt_scaled["interest"] = nxt_scaled["interest"].astype(float) * float(scale)
        stitched = pd.concat([stitched, nxt_scaled[nxt_scaled["date"] > stitched_end]], ignore_index=True)

    # normalize to 0..100 (if non-zero)
    if stitched["interest"].max() > 0:
        stitched["interest"] = (stitched["interest"] / stitched["interest"].max()) * 100.0

    return stitched.sort_values("date").reset_index(drop=True)

# -------------- fetching --------------

def fetch_interest_with_chunking(term: str) -> pd.DataFrame:
    if not FORCE_DAILY:
        td = oxylabs_trends_request(term, START_DATE, END_DATE, geo=GEO)
        return parse_interest_over_time(td) if td else pd.DataFrame()

    start = dtparse(START_DATE).date()
    end   = dtparse(END_DATE).date()
    chunks, cursor = [], start

    while cursor <= end:
        cur_end = min(cursor + timedelta(days=CHUNK_DAYS), end)
        td = oxylabs_trends_request(term, cursor.isoformat(), cur_end.isoformat(), geo=GEO)
        if td:
            df = parse_interest_over_time(td)
            if df is not None and not df.empty:
                chunks.append(df)
            else:
                print(f"[{term}] Empty interest chunk {cursor}..{cur_end}")
        else:
            print(f"[{term}] Empty/failed chunk {cursor}..{cur_end}")
        cursor = cur_end + timedelta(days=1)
        _sleep_rand(0.8, 1.8)

    return stitch_chunks_with_overlap_scaling(chunks, overlap_days=OVERLAP_DAYS)

# -------------- output --------------

def save_term_to_excel(term: str, iot_df: pd.DataFrame, trend_data: Optional[Dict], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as xl:
        if iot_df is not None and not iot_df.empty:
            iot_df.to_excel(xl, sheet_name="interest_over_time", index=False)
        if SAVE_RELATED and trend_data:
            bbr = parse_breakdown_by_region(trend_data)
            rt  = parse_related_topics(trend_data)
            rq  = parse_related_queries(trend_data)
            if not bbr.empty: bbr.to_excel(xl, sheet_name="breakdown_by_region", index=False)
            if not rt.empty:  rt.to_excel(xl,  sheet_name="related_topics",      index=False)
            if not rq.empty:  rq.to_excel(xl,  sheet_name="related_queries",     index=False)
    print(f"[{term}] Saved → {output_path}")

# -------------- main --------------

def main():
    terms = load_terms_from_txt(TERMS_FILE)
    assert terms, "No terms found in the TXT file."
    print(f"Loaded {len(terms)} terms from: {TERMS_FILE}")
    assert dtparse(END_DATE) >= dtparse(START_DATE), "END_DATE must be after START_DATE"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for term in terms:  # always start from top; skip already-done
        out_file = os.path.join(OUTPUT_DIR, f"{safe_filename(term)}.xlsx")
        if has_valid_output(out_file):
            print(f"[{term}] Already complete; skipping.")
            continue

        try:
            print(f"\n=== {term} | geo='{GEO or 'WORLDWIDE'}' | {START_DATE} → {END_DATE} ===")

            # Pull one full-window response for related_* sheets (optional)
            full_td = oxylabs_trends_request(term, START_DATE, END_DATE, geo=GEO)
            # interest_over_time is built from chunks for better granularity
            iot_df = fetch_interest_with_chunking(term)

            if (iot_df is None or iot_df.empty) and not SAVE_RELATED:
                print(f"[{term}] No interest data; skipping.")
                continue

            save_term_to_excel(term, iot_df, full_td, out_file)
            _sleep_rand(*THROTTLE_BETWEEN_TERMS)

        except KeyboardInterrupt:
            print("\nInterrupted by user. Exiting gracefully…")
            break
        except Exception as e:
            print(f"[{term}] Unhandled error: {e}")

if __name__ == "__main__":
    main()
