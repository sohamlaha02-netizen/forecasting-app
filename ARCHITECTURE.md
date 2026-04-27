# Architecture & Design Decisions

This document explains the "why" behind each architectural choice. Read `README.md` first for what the system does; read this to understand why it does it that way.

## Layered design

```
  main.py / app.py           <- entry points (CLI or UI)
       |
       v
  forecasting_engine.py      <- orchestration per SKU
       |
       +---> models/*        <- each model exposes forecast(ts, horizon, seasonality)
       |        |
       |        +---> preprocessing/cleaner.py
       |        +---> utils/postprocess.py
       |
       +---> utils/data_loader.py
       +---> utils/validator.py
```

Each layer has one responsibility and is importable in isolation.

## The 7 models

### Non-seasonal (for ALL_SEASON SKUs)

**Linear Regression** — trend + sin/cos seasonal features. Baseline model. Fast, interpretable, handles linear trends well.

**Holt** — double exponential smoothing with damped trend. Good when trend is slowly-decaying but seasonality is weak.

**ARIMA** — non-seasonal AR + differencing + MA. Auto-order search across `[(1,1,1), (0,1,1)]` by AIC. Handles autocorrelation cleanly.

**XGBoost** — gradient-boosted trees on lag and rolling features. Captures nonlinear interactions that statistical models miss. Recursive multi-step forecast (feed predictions back as lag1).

**Random Forest** — same feature set as XGBoost but trained in log-space (`log(y)` then `exp(fc)`). Log transform stabilizes variance for SKUs with high coefficient-of-variation.

### Seasonal (for WINTER / SUMMER SKUs)

**Holt-Winters** — triple exponential smoothing. Tries multiplicative seasonality first, falls back to additive. The right tool when seasonal pattern amplitude scales with level.

**SARIMA** — seasonal ARIMA with period 12. Auto-order search across `[(1,0,1)(1,1,0,12), (0,1,1)(0,1,1,12)]`. Handles autocorrelation + seasonality jointly.

## Key design decisions

### 1. Why WAPE instead of MAPE for model selection?

MAPE = `mean(|err / actual|)`. For SKUs where some months have 5 units, a forecast of 15 gives 200% error on that month. Averaging blows up and the "best model" is whichever one happened to land on the tiny actual. MAPE explodes on intermittent demand.

WAPE = `Σ|err| / Σ|actual|`. Volume-weighted. Errors on small actuals get small weight. This matches the business's own accuracy metric `1 - Σ|err| / Σactual`, so model selection optimizes for what gets measured.

The engine still **reports** per-model WAPE scores in the output, not MAPE.

### 2. Why 12-month test window instead of 3?

The old code picked the best model by comparing just 3 months of test actuals. With high-variance SKUs, one lucky month could make a bad model look great. 12 months of test data gives 4x the statistical power; the "best" model is meaningfully better.

The cost: 4x more forecast calls during model evaluation. For 2,500 SKUs with 5 candidate models, that's ~125k forecasts during selection. Acceptable because each forecast is `O(few ms)`.

### 3. Why two post-processing tracks?

The old system blended **every** forecast toward `avg(last 3 months)` and clipped to that average ±30%. For Winter SKUs, Dec-Feb is peak and Mar is trough:

```
  Dec 2025: 60k    <- peak
  Jan 2026: 15k    <- declining
  Feb 2026:  5k    <- near off-season
  avg3:     26k

  Our forecast for Mar 2026 (an off-season month): clipped to [26k*0.7, 26k*1.3] = [18k, 34k]
  Actual Mar 2026: ~300 units
  → Forecast is off by 100x
```

The `avg3` anchor is wrong for products with strong seasonality. The fix: for seasonal SKUs, anchor to same-month-last-year (YoY) instead of recent average.

**Non-seasonal track (All-Season):**
1. Soft blend toward `avg3`
2. Cap to `avg3 ± 30%`
3. Enforce +2% MoM growth (only for consecutive positive values)
4. YoY blend with weight 0.90

**Seasonal track (Winter/Summer):**
1. YoY guardrail: clip to same-month-last-year `× [0.70, 1.15]`
2. YoY blend with weight 0.60

### 4. Why blend with YoY at all?

During diagnosis we reverse-engineered the old production forecast. Its Mar FC correlates **0.99** with the previous year's Mar. The old system was essentially "take last-year's same month, apply small adjustment".

Pure YoY scored 82.5% on a stratified sample. Our best statistical models alone scored ~65%. Blending them got us to 76%+. YoY is a strong signal the models were ignoring.

The weights (0.90 for non-seasonal, 0.60 for seasonal) were empirically tuned on the validation sample. Seasonal models contribute their own strong signal, so their YoY weight is lower.

### 5. Why auto-order search for ARIMA/SARIMA?

Fixed orders work for the median SKU but fail for outliers. Auto-search tries a small grid (2 candidates each) and picks lowest AIC. Candidates were chosen to cover the most common FMCG demand patterns:
- `(1,1,1)` — generic differenced ARMA
- `(0,1,1)` — IMA(1,1), equivalent to simple exponential smoothing

Cost: 2x model fits per SKU vs fixed. Negligible.

### 6. Why a shift-aware validator?

During development we found 97% of rows in the first `TEST_DATA.xlsx` had their month columns offset by 4 months relative to the validation file. A row's "2026-02" column actually contained Oct 2025 data.

Without shift detection, validation was meaningless — we'd compare our Nov 2025 forecast against March 2026 actuals. `utils/validator.py:detect_row_shift` finds the offset per-row by minimizing value-disagreement on overlapping months, then applies that offset to forecast labels before validation.

If future input files have the same bug, validation still produces correct accuracy numbers. The bug is in the data; the validator works around it.

### 7. Why per-SKU fallbacks?

A pipeline for 2,500 SKUs will have weird SKUs — all-zero history, one spike and flat, single-value series, etc. A single failed model fit must not kill the run.

Each model's `forecast()` is wrapped in `try/except` and returns a naive last-value forecast on any exception. The engine itself has an outer `try/except` that further falls back. `Error_Log` column records what went wrong per SKU.

Every SKU gets a forecast, always.

### 8. Why model registry instead of hard-coded conditionals?

The old engine had hard-coded `if seasonal: run_sarima; else: run_arima`. Adding a model meant editing the engine. The new `models/__init__.py:eligible_models()` returns a dict keyed by model name; adding a model is one line.

The registry also enforces eligibility rules: the engine asks `eligible_models(seasonality)` and iterates. There's no path where a Seasonal model gets run on an All-Season SKU.

## Data handling rationale

### Missing months
Linear interpolation + bfill/ffill at edges. This is standard for monthly demand — short gaps come from reporting issues, not true zero demand.

### True zeros
**Non-seasonal**: replaced by rolling 6-month median of positives. If the last 6 months were "10, 12, 0, 15, 11, 13", the zero is replaced with median(10,12,15,11,13)=12. Keeps the series stationary.

**Seasonal**: replaced by same-calendar-month median over the last 24 months. If Jan 2025 is zero, we look at Jan 2024, Jan 2023 for the replacement. Preserves seasonality.

### Outliers
**Non-seasonal**: rolling IQR clip. Last 12 months' Q1-1.5·IQR to Q3+1.5·IQR. Conservative — only trims true outliers.

**Seasonal**: per-calendar-month 5-95 percentile clip. Preserves seasonal spikes that would otherwise be flagged as outliers by a naive IQR.

### Floor at 0.01
Needed for RF log-transform and to prevent statsmodels numerical issues. Effectively zero for all practical purposes.

## What we did NOT do (by design)

- **No deep learning.** LSTMs and transformers would need 10x the data and GPU compute. ROI is negative at this scale.
- **No exogenous features.** No promotions, no weather, no price. The business didn't provide them; adding speculative ones would reduce model explainability.
- **No per-SKU hyperparameter tuning.** One YoY weight per seasonality track. Tuning per-SKU would overfit on the small test window.
- **No ensemble of all models.** We tested it; the best-of-N selection wins because bad models drag ensembles down on outlier SKUs.
- **No model persistence.** Each run retrains. For 2,500 SKUs this takes ~15 minutes single-threaded; not worth the complexity of a model cache.

## Future work (if accuracy needs to improve further)

1. **Grouped hierarchical reconciliation** — forecast at brand and depot levels, reconcile bottom-up. Would help small-volume SKUs borrow strength from their group.

2. **External regressors for SARIMAX** — holidays, monsoon (relevant for Indian FMCG), major promotions.

3. **Probabilistic forecasts** — replace point forecasts with quantiles. Safety stock calculations care about P90 not P50.

4. **Online learning** — keep best-model-per-SKU as state, re-backtest monthly instead of every run. Speeds up 10x for recurring runs.

5. **Separate treatment of intermittent SKUs** — Croston's method (in Doc 2 but not required) is the industry standard for SKUs where demand occurs in sporadic bursts.
