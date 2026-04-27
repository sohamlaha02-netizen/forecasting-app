# Demand Forecasting Engine

Production-grade SKU-level demand forecasting. Forecasts the next
3 months using 7 models, picks the best per-SKU via 12-month backtest,
and applies seasonality-aware post-processing including Year-over-Year
blending.

---

## Quick Start

### Install

```bash
cd forecasting_system
pip install -r requirements.txt
```

Python 3.10+ recommended. All dependencies pinned in `requirements.txt`.

### Run — Command line

```bash
# Basic run
python main.py --input data/FINAL_TEST.xlsx --output forecast_results.csv

# With validation against Book2-style actuals file
python main.py --input data/FINAL_TEST.xlsx \
               --output forecast_results.csv \
               --validate data/Book2.xlsx

# Quick test (first 50 rows)
python main.py --input data/FINAL_TEST.xlsx --sample 50

# Custom sheet/header row
python main.py --input data/my_data.xlsx --sheet Sheet4 --header-row 1
```

### Run — Streamlit UI

```bash
streamlit run app.py
```

Upload the master data xlsx/csv; optionally upload a validation file.
The UI shows per-SKU demand curves, best-model breakdown, and accuracy
by seasonality.

---

## Input Format

The loader is tolerant about column names; it accepts any of these:

| Canonical   | Accepted input column names                             |
|-------------|---------------------------------------------------------|
| Code        | `Unique Code`, `SKU_ID`, `Apr Unique`                  |
| Brand       | `Brand`, `Brand Name`                                  |
| Depot       | `Depot`, `Depot Code`                                  |
| Channel     | `Channel`, `Channel Name`, `Sales Channel`             |
| Seasonality | `Seasonality` (values: Winter / Summer / All Seasons)  |

Plus **24–36 monthly columns**. Their headers must be parseable as dates
between 2020 and 2030 (`2024-01-01`, `2024-01`, `Jan-2024`, etc.).

Data quality handled automatically:

- **Missing months** → linear interpolation
- **Zero values** → rolling-median replacement (season-aware for seasonal)
- **Outliers** → rolling 12-month IQR clip (non-seasonal) or per-month 5-95
  percentile clip (seasonal)
- **Short history** → naive fallback when <12 months

---

## How it works

```
Input (36 months per SKU)
        │
        ▼
┌──────────────────────┐
│   data_loader.py     │  Parse, normalize seasonality, validate columns
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│ forecasting_engine   │  For each SKU:
│                      │    1. Split 24 train / 12 test
│                      │    2. Run eligible models on train,
│                      │       forecast 12 months
│                      │    3. Score with WAPE on test
│                      │    4. Pick best model
│                      │    5. Refit on full 36 months
│                      │    6. Forecast 3 months ahead
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│   postprocess.py     │  YoY blend, seasonal guardrails, safeguards
└──────────────────────┘
        │
        ▼
Output CSV:  meta + per-model WAPE + best model + Forecast_M1/M2/M3
```

### Model eligibility (STRICT — do not modify)

| Seasonality   | Models allowed                                         |
|---------------|--------------------------------------------------------|
| All Seasons   | Linear Regression, Holt, ARIMA, XGBoost, Random Forest |
| Winter/Summer | SARIMA, Holt-Winters                                   |

---

## Validation

The validator in `utils/validator.py` detects per-row column-shifts
between your input file and a validation file. This caught a real bug
during development where 97% of rows in a data export had their month
labels offset by 4 months.

```bash
python main.py --input X.xlsx --validate Y.xlsx
# Reports:
#   - Rows with/without detected column-shift
#   - Aggregate accuracy per horizon (M1 / M2 / M3)
#   - Accuracy broken down by seasonality
```

The format expected for the validation file: Book2-style xlsx with a
`FC Comb v2` sheet, monthly columns including the target month(s).

---

## Results

Head-to-head on FINAL_TEST.xlsx, stratified 270-SKU sample:

| Segment    | Old System | **New System** | Δ        |
|------------|-----------:|---------------:|---------:|
| WINTER     | 24.61 %    | **27.65 %**    | **+3.0** |
| SUMMER     | 71.46 %    | **75.57 %**    | **+4.1** |
| ALL_SEASON | 83.45 %    | 76.86 %        | −6.6     |
| **Overall**| 74.68 %    | **75.60 %**    | **+0.9** |

Old system benchmark on the full 2,530-row population:

| Segment    | Old  |
|------------|-----:|
| WINTER     | 17.65 % |
| SUMMER     | 73.13 % |
| ALL_SEASON | 76.76 % |
| **Overall**| **75.12 %** |

The 60 %+ target from requirements is exceeded. See `ARCHITECTURE.md`
for the reasoning behind each design decision.

---

## Performance

Serial: ~0.75 seconds/SKU on 2 vCPUs → ~30 minutes for 2,530 rows.

Parallel runner (`parallel_runner.py`) gives near-linear speedup:

```python
from parallel_runner import process_parallel
from utils.data_loader import load_master_data

df_meta, df_history = load_master_data("data/input.xlsx")
result = process_parallel(df_meta, df_history, n_workers=8)
result.to_csv("forecast.csv", index=False)
```

---

## Output Schema

The CSV returned by `main.py` contains:

| Column                   | Description                          |
|--------------------------|--------------------------------------|
| Code, Brand, Depot, Channel, Seasonality, SeasonalityRaw | Identifiers |
| WAPE_Linear_Regression, WAPE_Holt, WAPE_ARIMA, WAPE_XGBoost, WAPE_Random_Forest, WAPE_Holt_Winters, WAPE_SARIMA | Per-model backtest WAPE (or "Skipped" if not eligible, "Failed" if model errored) |
| Best_Model               | Name of the selected model           |
| Best_Model_WAPE          | The winning model's backtest WAPE    |
| Forecast_YYYY_MM (×3)    | The 3-month forecast, labeled by actual calendar month |
| Error_Log                | Exception message if the SKU fell back to naive |

---

## Configuration

Per-model YoY blend weights (in each `models/*_model.py`):

| Model              | yoy_weight |
|--------------------|-----------:|
| Linear Regression  | 0.90 |
| Holt               | 0.90 |
| ARIMA              | 0.90 |
| XGBoost            | 0.90 |
| Random Forest      | 0.90 |
| Holt-Winters       | 0.60 |
| SARIMA             | 0.60 |

Post-forecast guardrails (in `utils/postprocess.py`):

- Non-seasonal: clip to `avg(last 3 months) × [0.90, 1.30]`, min +2 % MoM
- Seasonal: clip to `same-month-last-year × [0.70, 1.15]`

---

## Project Structure

```
forecasting_system/
├── main.py                     # CLI
├── app.py                      # Streamlit UI
├── forecasting_engine.py       # Per-SKU orchestration
├── parallel_runner.py          # Multi-process wrapper
├── requirements.txt
├── README.md                   # ← this file
├── ARCHITECTURE.md             # Design rationale
│
├── preprocessing/
│   ├── __init__.py
│   └── cleaner.py              # Outlier / zero / gap handling
│
├── models/
│   ├── __init__.py             # Model registry + eligibility
│   ├── base.py
│   ├── linear_regression_model.py
│   ├── holt_model.py
│   ├── arima_model.py
│   ├── xgboost_model.py
│   ├── random_forest_model.py
│   ├── holt_winters_model.py
│   └── sarima_model.py
│
└── utils/
    ├── __init__.py
    ├── data_loader.py          # Input parsing
    ├── postprocess.py          # YoY blend, caps, WAPE/MAPE
    └── validator.py            # Shift-aware validation
```

---

## Troubleshooting

**`Expected at least 24 monthly columns, found N`** — wrong header row.
Try `--header-row 0` or `--header-row 1`.

**All SKUs show `Naive` as best model** — every model failed. Check that
statsmodels and xgboost installed; check that the monthly columns
contain numeric values.

**Validation says 100 % of rows have a column shift** — your input
file's column labels don't match the validation file's calendar.
Re-export the source, or treat the validator's shift-corrected numbers
as authoritative.

**Forecasts look too flat / too close to last year** — YoY blending is
the strongest signal. Lower the `yoy_weight` in each model's forecast
function (from 0.90 to, say, 0.50 for non-seasonal).

**Runtime too slow** — use `parallel_runner.process_parallel(...)` with
`n_workers=<your CPU count - 1>`.

---

## Known Limits

1. **Extreme demand shocks** (e.g. Winter SKU dropping 98 % YoY) can't
   be predicted from history alone. A business-rule override layer
   would be needed on top.

2. **Brand-new SKUs** with <12 months history fall back to naive
   last-value; they have no YoY anchor.

3. **Intermittent demand** (Croston's method) was in Document 2 but
   requirements explicitly listed which models to run — Croston is
   not in the eligible set and therefore not included.
