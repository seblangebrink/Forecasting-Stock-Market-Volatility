# Does Retail Search-Based Sentiment Improve Volatility Forecasts?

Code and data pipeline for a master's thesis on **forecasting S&P 500 realised variance** with
machine-learning models that combine standard market/macro predictors, GARCH(1,1) structure, and a
**FEARS-style investor-sentiment index** built from raw Google search volume.

---

## 1. Research question

> Does a search-based sentiment index (FEARS) carry **incremental** out-of-sample information about
> future equity-market variance, once you already condition on option-implied volatility, macro
> state variables, the lagged realised variance, and the parameters of a fitted GARCH(1,1)?

The design answers this by nesting four feature blocks and testing them against each other at four
forecast horizons with two model families:

| Block  | Feature set                                                       |
| ------ | ----------------------------------------------------------------- |
| **B0** | Base: Brent, gold, US term spread (10y–3m), put–call ratio, VIX, lagged RV(h) |
| **B1** | B0 + GARCH(1,1) parameters (ω, α₁, β₁)                            |
| **B2** | B0 + FEARS                                                        |
| **B3** | B0 + FEARS + GARCH(1,1) parameters                                |

Model families: **XGBoost** (gradient-boosted trees) and an **MLP** (feed-forward neural net).
Horizons: **h = 5, 10, 15, 20** trading days. Sample: **2010-01-01 – 2019-12-31**, SPX trading-day
calendar.

`

## 2. What this project adds

**1. A FEARS index built from scratch, not borrowed.**
Da, Engelberg & Gao (2015) is only distributed as a legacy series. This project reconstructs the
index end-to-end: a 654-term financial-sentiment vocabulary, daily worldwide Google search-volume
(SVI) collected term-by-term through the Oxylabs Trends API with chunking and overlap-stitching to
preserve *daily* granularity, coverage screening, and the full DEG selection procedure. The result
is a sentiment index that runs on a modern sample and whose every construction choice is auditable
in code rather than taken on faith.

**2. Sentiment is tested against a genuinely hard benchmark.**
Most sentiment-and-volatility papers show that sentiment beats a weak baseline. Here FEARS must
improve on VIX, the lagged realised variance, macro state variables, *and* the conditional-variance
dynamics of a properly selected GARCH — which is what B1 vs. B2 vs. B3 isolates.

**3. GARCH enters as features, not as a competing forecast.**
Instead of treating GARCH as a rival model, the rolling parameter estimates (ω, α₁, β₁) are handed
to the ML models as inputs. This asks a sharper question: does the *parametric structure* of
conditional volatility still add anything once a flexible learner has the raw predictors?

**4. No-lookahead discipline throughout.**
Every stage is built so that nothing from the evaluation window leaks backwards:
GARCH specification is chosen by information criteria on a **train slice only**; FEARS term
selection uses an **expanding semiannual** window with window-local standardisation; hyperparameters
are tuned on train+validation only; test forecasts are produced **rolling-origin** with periodic
refits. This is the part that is easy to get wrong and that most quietly inflates published results.

**5. Statistical inference, not just a leaderboard.**
Loss differences are tested rather than eyeballed — Clark–West for nested comparisons, Diebold–
Mariano and Wilcoxon signed-rank for non-nested ones (Kim & Won style triangular matrices), and a
Diebold–Mariano/West efficiency test of each model against a horizon-aligned random-walk variance
benchmark, all with HAC/Newey–West variance estimators at bandwidth h−1.

**6. Interpretability tied to the hypothesis.**
SHAP is aggregated to the *block* level (Base / GARCH / FEARS), so attribution is reported in the
same units as the research question — how much of the model's explained variation the sentiment
group actually carries — plus beeswarm, dependence, and time-series SHAP panels for FEARS itself.

**7. Everything is a reproducible script.**
Each stage is a documented CLI with explicit inputs, outputs, and logged run parameters. Tables and
figures in the thesis are regenerated from the raw data by re-running the chain, not assembled by
hand in Excel.

---

## 3. Pipeline at a glance

```
  Google Trends (Oxylabs)          Bloomberg / market data
          │                                  │
          ▼                                  ▼
 ┌──────────────────┐              ┌──────────────────┐
 │  CollectFears/   │              │    Returns/      │
 │  SVI → FEARS     │              │ prices → log ret │
 └────────┬─────────┘              │ realised vol/var │
          │                        └────────┬─────────┘
          │                                 │
          │                        ┌────────▼─────────┐
          │                        │     GARCH/       │
          │                        │ spec search (IC  │
          │                        │ on train only) → │
          │                        │ rolling ω,α₁,β₁  │
          │                        └────────┬─────────┘
          │                                 │
          └──────────────┬──────────────────┘
                         ▼
              ┌─────────────────────┐        ┌──────────────────┐
              │  Merge_all_models/  │───────▶│  Summary_Stats/  │
              │   merged panel      │        │  Tables 1–2      │
              └──────────┬──────────┘        └──────────────────┘
                         ▼
              ┌─────────────────────────────┐
              │   Models/Xgboost, Models/MLP│
              │   tune → rolling-origin OOS │
              │   forecasts → SHAP          │
              └──────────┬──────────────────┘
                         ▼
   ┌─────────────────────┴───────────────────────────┐
   ▼                     ▼                           ▼
Efficiency_        Forecast_                 Multiple_Horizon_
Diagnostics/       Comparisons/              Table/
R²_OOS + DM        CW (nested),              QLIKE/MSE by
efficiency         DM & WS (non-nested)      block × horizon
```

---

## 4. Repository map

| Directory             | Role                                                                 |
| --------------------- | -------------------------------------------------------------------- |
| `CollectFears/`       | Google-Trends collection, SVI cleaning, FEARS index construction      |
| `Returns/`            | SPX log returns, realised volatility/variance, return diagnostics     |
| `GARCH/`              | GARCH specification search with hold-out, rolling parameter estimates |
| `Merge_all_models/`   | Builds the single merged daily panel used by every model              |
| `Summary_Stats/`      | Descriptive statistics and correlation tables                         |
| `Models/Xgboost/`     | XGBoost tuning, rolling-origin forecasts, SHAP                        |
| `Models/MLP/`         | MLP tuning, rolling-origin forecasts, SHAP                            |
| `Models/Efficiency_Diagnostics/` | Out-of-sample R² vs. random walk + DM/West efficiency tests |
| `Models/Forecast_Comparisons/`   | Clark–West (nested), Diebold–Mariano & Wilcoxon (non-nested) |
| `Models/Multiple_Horizon_Table/` | QLIKE/MSE loss tables across blocks × horizons             |

---

## 5. Stage-by-stage workflow

### Stage 1 — Search-volume collection and the FEARS index (`CollectFears/`)

| Step | Script | What it does |
| ---- | ------ | ------------ |
| 1.1 | `Collect_Search_Terms_Oxy.py` | Pulls daily worldwide SVI for each term in `sentiment_financial_terms_500.txt` (654 terms) via the Oxylabs Trends endpoint, 2004–2025. Idempotent: skips terms with a valid existing file, chunks requests (220-day windows, 45-day overlap) and stitches them to keep daily resolution, with randomised throttling and exponential backoff. → `Trends_Oxylabs/<term>.xlsx` |
| 1.2 | `aggregate_trends_oxylabs.py` | Collapses the per-term files into one wide date × term matrix. → `combined_file_copy.xlsx` |
| 1.3 | `nan_proportion_oxylabs.py`, `nan_counts_by_column.py` | Coverage audit per file and per column (appendix material). |
| 1.4 | `prep_svi_0p8.py` | Coverage screen on 2010-01-01 – 2019-12-31: keeps terms with ≥ 80 % non-missing (**154 kept, 497 dropped**); leading/trailing gaps → 0, internal gaps → linear interpolation. → `combined_filtered.xlsx`, `svi_coverage_report_0p8.xlsx`, kept/dropped term lists |
| 1.5 | `FEARS_pipeline_replicate_deg2015.py` | **Main index build.** Da–Engelberg–Gao (RFS 2015) procedure: log SVI, first differences, expanding **semiannual** boundaries, term-by-term regressions of SPX log returns on Δlog SVI, window-local standardisation (no lookahead), top-K most-negative terms per window, FEARS = average of their standardised Δlog SVI. → `fears_daily.xlsx`, `selections_semiannual.xlsx`, `tstats_semiannual.xlsx` (+ full-sample top-K mode for robustness: `fears_fullsample.xlsx`, `tstats_fullsample.xlsx`) |
| 1.6 | `FEARS_pipeline.py` | Earlier variant: backward six-month rolling windows, MinMax/z-scaling, optional winsorising and weekday/month de-seasonalising. Kept as a robustness alternative. |
| 1.7 | `reformat_selections.py` | Renames `t_up_to_YYYY-MM-DD` columns to compact `2010H2 … 2019H2` headers for the appendix. |

Helpers: `split_combined_to_terms.py` (wide → per-term, to resume collection),
`filter_impute_trends.py` / `filter_fill_combined.py` (alternative screening/imputation rules).

Credentials come from the environment, never the repo:

```bash
export OXYLABS_USERNAME=... OXYLABS_PASSWORD=...
```

### Stage 2 — Returns and realised variance (`Returns/`)

| Script | What it does |
| ------ | ------------ |
| `Volatility.py` | Reads `Data.xlsx` (stacked Bloomberg-style headers, auto-detected), builds log returns, rolling volatility and forward realised variance for 5/10/15-day windows. → `Volatility_Clean.xlsx` |
| `realized_volatility_engine.py` | Generalised CLI version: backward-looking `Vol_{w}d`, forward-looking `AggVol_{w}d` / `AggVar_{w}d`, aligned to the forecast origin by shifting −w, with raw and annualised variants. |
| `return_diagnostics.py` | Jarque–Bera, skew/kurtosis, ADF and Phillips–Perron, Engle ARCH-LM, Ljung–Box on squared returns. → `diagnostics_returns.{json,txt}` — this is what justifies a GED-innovation GARCH downstream. |
| `returns.py` | Slimmer normality/stationarity-only version. |

### Stage 3 — GARCH specification and rolling parameters (`GARCH/`)

```bash
python3 garch_best_with_holdout_ic_v1.py \
  --input Data.xlsx --price-col "SPX Index" \
  --origin-start 2010-01-01 --origin-end 2019-12-31 \
  --p_list 1 2 --q_list 1 2 --dists t ged skewt normal \
  --mean Constant --holdout-frac 0.20 --top_k 3 --save_plots
```

Fits the full (p, q) × distribution grid **on the training slice only** (2010-01-04 – 2018-01-01,
n = 2 086; test 2018-01-02 – 2019-12-31, n = 521 held back untouched) and ranks by AIC/BIC/HQIC.
Selected: **GARCH(1,1)-GED-Constant** on BIC and HQIC (AIC prefers GARCH(2,1)-GED). Outputs land in
`garch_grid_holdout_out/` — comparison tables, `winners_trainIC.json`, `split_summary.json`,
top-K residual diagnostics and plots.

```bash
python3 garch_rolling_features_v1.py \
  --input Data.xlsx --price-col "SPX Index" --window 1000 \
  --p 1 --q 1 --dist ged --origin-start 2010-01-01 --origin-end 2019-12-31 \
  --output Rolling_GARCH_ged_const_SPX.xlsx
```

Re-estimates the chosen spec on a fixed 1 000-day rolling window at every origin date and writes
per-date ω, α₁, β₁ plus convergence diagnostics — these become the B1/B3 features. Runs are logged
to `logs/` with timestamps and parameters. Both GED and Normal variants are produced; the merged
panel used in the thesis is the Normal one (`Rolling_GARCH_normal_const_SPX.xlsx`).

### Stage 4 — Merge into one panel (`Merge_all_models/`)

```bash
python3.11 build_thesis_with_spx.py \
  --spx SPX_log_returns.xlsx --garch Rolling_GARCH_normal_const_SPX.xlsx \
  --thesis "thesis data.xlsx" --fears fears_daily.xlsx \
  --awb awb_theme_factors_pca1.xlsx \
  --out thesis_merged_panel_2010_2019_normal_awbtheme.xlsx \
  --start 2010-01-01 --end 2019-12-31
```

Left-joins everything onto the **SPX trading-day calendar** so no non-trading dates sneak in:
returns, rolling GARCH parameters, macro/market series, FEARS, and AWB theme factors.
→ `thesis_merged_panel_2010_2019_normal_awbtheme.xlsx`, the single input to every model script.

Panel columns:

| Column | Meaning |
| ------ | ------- |
| `SPX_log_return` | Daily S&P 500 log return |
| `omega`, `alpha1`, `beta1` | Rolling GARCH(1,1) parameters |
| `CO1 Comdty` | Brent crude |
| `XAU Curncy` | Gold |
| `USYC3M10 Index` | US term spread (10y–3m) |
| `PCUSEQTR` | Put–call ratio |
| `VIX Index` | VIX |
| `FEARS` | Search-based sentiment index (Stage 1) |
| `AWB_THEME_0..6` | PCA theme factors — carried in the panel, **dropped before modelling** |

### Stage 5 — Descriptives (`Summary_Stats/`)

`thesis_summary_stats.py` builds RV5 and RV5_lag1 from the panel, drops the AWB columns, and writes
`SummaryStats` (count, mean, sd, quartiles, skew, kurtosis, Jarque–Bera) and `Correlation` sheets
with thesis-ready variable labels. → `thesis_summary_stats_output.xlsx`

### Stage 6 — Forecasting models (`Models/Xgboost/`, `Models/MLP/`)

Both families share an identical target, split, and block definition, so any difference is the model
and not the setup.

**Target.** `Ret_t = 100 × SPX_log_return_t`; `rv_h_fwd_t = Σ_{j=1..h} Ret²_{t+j}`;
`rv_h_lag1_t = rv_h_fwd_{t−1}`.

**Splits.** Train ≤ 2015-12-31 · validation 2016-01-01 – 2017-12-31 · test > 2017-12-31.

**6a. Tune** — `xgb_rv5_tune_v1.py` / `mlp_rv5_tune_v1.py`

```bash
python3.11 xgb_rv5_tune_v1.py \
  --input thesis_merged_panel_2010_2019_normal_awbtheme.xlsx \
  --block ALL --percent-returns \
  --train-end 2015-12-31 --val-end 2017-12-31 \
  --outdir Output/XGB_tuning_normal_awbtheme
```

Grid search scored on the validation window only. → `tuning_results_{block}_*.csv`,
`best_config_{block}_*.json`

**6b. Forecast** — `xgb_rv5_v2.py` / `mlp_rv5_v1.py`

```bash
python3.11 xgb_rv5_v2.py \
  --input thesis_merged_panel_2010_2019_normal_awbtheme.xlsx \
  --block ALL --best-config "Output/XGB_tuning_normal_awbtheme/best_config_{block}_xgb.json" \
  --horizons 5 10 15 20 --percent-returns \
  --train-end 2015-12-31 --val-end 2017-12-31 --refit-every 21 \
  --outdir Output/XGB_forecasts
```

**Rolling-origin** evaluation over the test window: the model is refit every 21 trading days on all
data available up to that origin, and the horizon-specific target and lag are rebuilt inside the
loop so the lag structure always matches h. Forecasts are clipped away from zero before QLIKE.
→ `preds_{block}[_h{h}]_{algo}.csv`, `summary_…csv` (MSE, MAE, QLIKE_var), `config_…json`

**6c. Attribute** — `xgb_rv5_shap_and_plots_v1.py` / `mlp_rv5_shap_and_plots_v1.py`

Refits on train+validation, computes SHAP on the evaluation window, and produces the block-level
Base/GARCH/FEARS decomposition heat map, beeswarm plots for B2 and B3, FEARS dependence plots, and a
FEARS SHAP time-series panel against realised variance. → `Output/*_SHAP*/`

### Stage 7 — Evaluation and inference (`Models/…`)

| Script | Test | Output |
| ------ | ---- | ------ |
| `Efficiency_Diagnostics/oos_r2_efficiency.py` | ΔR²_OOS against a horizon-aligned random-walk variance benchmark, plus a Diebold–Mariano/West efficiency test with HAC bandwidth h−1 | `Output/OOS_R2/oos_r2_{family}_h{h}.csv`, `oos_r2_panel_{family}.csv`, `oos_r2_tables.xlsx` |
| `Forecast_Comparisons/cw_nested_tests.py` | **Clark–West** for nested comparisons (B0 ⊂ B1/B2/B3), Newey–West HAC, one-sided | `Output/CW_results/` |
| `Forecast_Comparisons/dm_ws_non_nested_tests.py` | **Diebold–Mariano** and **Wilcoxon signed-rank** across all (family × block) specifications, Kim & Won triangular matrices, two-sided by default | `Output/DM_WS_results/` |
| `Multiple_Horizon_Table/build_multiple_horizon_table.py` | QLIKE and MSE by block × horizon, best cell bolded | `Output/multi_horizon_block_tables.xlsx`, `multi_horizon_losses_long.csv` |

Example:

```bash
python3.11 dm_ws_non_nested_tests.py --horizons 5 10 15 20 --blocks B0 B1 B2 B3 \
  --loss QLIKE --alternative two-sided \
  --model "MLP:mlp:../MLP/Output/MLP_forecasts" \
  --model "XGB:xgb:../Xgboost/Output/XGB_forecasts" \
  --outdir Output/DM_WS_results
```

---

## 6. Reproducing the results

```bash
# 1. Sentiment
cd CollectFears
export OXYLABS_USERNAME=... OXYLABS_PASSWORD=...
python3 Collect_Search_Terms_Oxy.py
python3 aggregate_trends_oxylabs.py --dir Trends_Oxylabs --output combined_file_copy.xlsx
python3 prep_svi_0p8.py
python3 FEARS_pipeline_replicate_deg2015.py --input combined_filtered.xlsx --spx SPX_close_prices.xlsx

# 2. Returns  →  3. GARCH  →  4. Panel  →  5. Descriptives
#    (see the commands in each stage above)

# 6. Models — for each of Models/Xgboost and Models/MLP
python3.11 <algo>_rv5_tune_v1.py  --block ALL ...
python3.11 <algo>_rv5_v2.py       --block ALL --horizons 5 10 15 20 ...
python3.11 <algo>_rv5_shap_and_plots_v1.py ...

# 7. Evaluation
python3.11 Models/Efficiency_Diagnostics/oos_r2_efficiency.py ...
python3.11 Models/Forecast_Comparisons/cw_nested_tests.py ...
python3.11 Models/Forecast_Comparisons/dm_ws_non_nested_tests.py ...
python3.11 Models/Multiple_Horizon_Table/build_multiple_horizon_table.py
```

Stages 1–5 run under the repo-root `.venv` (Python 3.13). The model stages target **Python 3.11**
(`Models/Xgboost/.venv`), which is what the pinned `xgboost` / `shap` builds expect.

Dependencies: `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `arch`, `xgboost`, `shap`,
`matplotlib`, `openpyxl`, `requests`, `python-dateutil`, `tqdm`.

---

## 7. Conventions worth knowing before reading the output

- **Return scaling.** Models run with `--percent-returns`, i.e. `Ret = 100 × log return`, so variance
  is in squared-percent units. Losses are not comparable to unscaled runs.
- **Two RV alignments coexist, deliberately.** `Summary_Stats` reports a *contemporaneous* RV5
  (`Σ_{i=0..4} Ret²_{t+i}`, shift −(h−1)) for description; the models forecast a *strictly forward*
  RV (`Σ_{j=1..h} Ret²_{t+j}`, shift −h). Quote the model definition when discussing forecasts.
- **Overlapping horizons.** h-day forward variance overlaps across origins, hence HAC/Newey–West
  variance estimators with bandwidth h−1 everywhere in Stage 7.
- **File naming.** h = 5 keeps the original unsuffixed names (`preds_B3_xgb.csv`); other horizons get
  an `_h{h}` infix. Every consumer script follows this rule.
- **AWB theme factors** ride along in the panel for provenance but are excluded from all feature
  blocks and from the summary-statistics table.
- **`normal_awbtheme`** in a filename identifies the panel vintage: Normal-innovation rolling GARCH
  parameters, AWB factors present. `Output/*_SHAP/` and `Output/*_tuning/` without the suffix are
  earlier vintages, retained for comparison.

---

## 8. Headline out-of-sample result

ΔR²_OOS (%) against the random-walk variance benchmark on the test window — from
`Models/Efficiency_Diagnostics/Output/OOS_R2/` (`*` p ≤ 0.10, `**` p ≤ 0.05, `***` p ≤ 0.01):

| h  | XGB B0 | XGB B1 | XGB B2 | XGB B3 | MLP B0 | MLP B1 | MLP B2 | MLP B3 |
| -- | ------ | ------ | ------ | ------ | ------ | ------ | ------ | -------- |
| 5  | −2.99  | −10.45 | **4.76** | 2.32 | 2.10 | −31.73 | 2.50 | −71.46** |
| 10 | −21.22 | −15.96* | −24.77 | −11.68 | −1.43 | −27.54 | −16.29 | −111.73* |
| 15 | 4.60   | −0.62  | −0.69  | −12.62 | 13.23 | −152.97 | −10.53 | −11.88 |
| 20 | −6.39  | −14.81 | −30.50** | −17.89 | 4.41 | −89.59 | −26.49 | −32.60** |

Read alongside the QLIKE/MSE tables in `Models/Multiple_Horizon_Table/Output/` and the CW / DM / WS
results in `Models/Forecast_Comparisons/Output/`. The pattern to interpret in the thesis is that
gains are concentrated at the short horizon and in the FEARS-only block (B2) for XGBoost, while
adding GARCH parameters on top (B1, B3) is generally costly — most severely for the MLP, which is
the parameter-count-sensitive learner.

---

## 9. Data sources

- **Google search volume** — Oxylabs Google Trends API, daily, worldwide, 2004–2025.
- **Market and macro series** — Bloomberg export (`Data.xlsx`, `thesis data.xlsx`): SPX prices,
  VIX, Brent (CO1), gold (XAU), US 3M–10Y spread, put–call ratio.
- **Everything else** is derived in-repo by the stages above.

Raw vendor data is not redistributable; the scripts document exactly which columns are needed so the
chain can be re-run against your own extract.
