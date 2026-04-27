"""
Additive wrapper around `forecasting_engine.process_all_skus`.

Splits the input by history length:
  * rows with >= MIN_MONTHS_FOR_MAIN_ENGINE non-NaN months → main engine
  * remaining rows → short-history fallback

The main engine's logic, model selection, YoY blending, output schema,
and numeric values are IDENTICAL to when called directly. Only rows
that previously fell into the engine's internal "Naive" fallback path
now receive the business-defined rule-based fallback instead.

To opt out, call `forecasting_engine.process_all_skus` directly — it
is untouched.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd

from fallback import (
    MIN_MONTHS_FOR_MAIN_ENGINE,
    DEFAULT_GROWTH_ALL_SEASON,
    DEFAULT_GROWTH_SEASONAL,
    forecast_short_history,
)
from forecasting_engine import process_all_skus
from utils.data_loader import row_as_series


def _row_has_enough_history(hist_row: pd.Series, min_months: int) -> bool:
    """Count non-NaN monthly observations in a single row."""
    return int(pd.to_numeric(hist_row, errors="coerce").notna().sum()) >= min_months


def _build_fallback_output(
    df_meta_subset: pd.DataFrame,
    df_history_subset: pd.DataFrame,
    growth_all_season: float,
    growth_seasonal: float,
    final_horizon: int,
    target_first_month: pd.Timestamp | None,
) -> pd.DataFrame:
    """Produce the same-shape output dataframe that the main engine
    emits, but populated via the short-history fallback rules.

    Key columns produced (matching main engine):
      Code, Brand, Depot, Channel, Seasonality, SeasonalityRaw,
      WAPE_* (one per model, all "Skipped-ShortHistory"),
      Best_Model, Best_Model_WAPE,
      Forecast_M1..Forecast_M{final_horizon},
      Error_Log
    """
    # Mirror the model names used in models/__init__.py::ALL_MODELS
    _ALL_MODELS_WAPE_COLS = [
        "WAPE_Linear_Regression", "WAPE_Holt", "WAPE_ARIMA",
        "WAPE_XGBoost", "WAPE_Random_Forest",
        "WAPE_Holt_Winters", "WAPE_SARIMA",
    ]

    date_cols = sorted(df_history_subset.columns)
    rows_out = []
    for pos in range(len(df_meta_subset)):
        meta_row = df_meta_subset.iloc[pos].to_dict()
        hist_row = df_history_subset.iloc[pos]
        seasonality = meta_row.get("Seasonality", "ALL_SEASON")

        ts = row_as_series(hist_row, date_cols).dropna()
        # If target_first_month is given, step the ts index forward so
        # that the LAST real observation correctly precedes the target
        # window. For fallback we only care about month labels for the
        # seasonal YoY lookup — we leave ts at its natural calendar.
        fc, method = forecast_short_history(
            ts,
            seasonality=seasonality,
            growth_all_season=growth_all_season,
            growth_seasonal=growth_seasonal,
            horizon=final_horizon,
        )

        row_out = dict(meta_row)
        for c in _ALL_MODELS_WAPE_COLS:
            row_out[c] = "Skipped-ShortHistory"
        row_out["Best_Model"] = method
        row_out["Best_Model_WAPE"] = None
        for h in range(final_horizon):
            row_out[f"Forecast_M{h+1}"] = round(float(fc[h]), 2)
        row_out["Error_Log"] = f"history<{MIN_MONTHS_FOR_MAIN_ENGINE} months"
        rows_out.append(row_out)

    return pd.DataFrame(rows_out)



def process_all_skus_with_fallback(
    df_meta: pd.DataFrame,
    df_history: pd.DataFrame,
    n_train: int = 24,
    final_horizon: int = 3,
    progress_callback: Callable | None = None,
    max_rows: int | None = None,
    min_months_for_main_engine: int = MIN_MONTHS_FOR_MAIN_ENGINE,
    growth_all_season: float = DEFAULT_GROWTH_ALL_SEASON,
    growth_seasonal: float = DEFAULT_GROWTH_SEASONAL,
    target_first_month: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Drop-in replacement for `process_all_skus` that additionally
    applies the business-defined short-history fallback.

    All rows with >= `min_months_for_main_engine` non-NaN monthly values
    go to the main engine (behavior identical to
    `process_all_skus(...)` on that subset). The rest go to the
    fallback rules.

    Row order in the output matches the input order.
    """
    df_meta = df_meta.reset_index(drop=True)
    df_history = df_history.reset_index(drop=True)
    if max_rows is not None:
        df_meta = df_meta.iloc[:max_rows]
        df_history = df_history.iloc[:max_rows]

    n_total = len(df_meta)

    # All rows — regardless of Seasonality label (including "DISCONTINUED") —
    # are split purely by history length. No row gets pre-filtered or zeroed out.
    main_mask = np.array([
        _row_has_enough_history(df_history.iloc[i], min_months_for_main_engine)
        for i in range(n_total)
    ])
    main_idx = np.where(main_mask)[0]
    fb_idx = np.where(~main_mask)[0]

    if progress_callback:
        progress_callback(0, n_total, 0)

    parts = []

    if len(main_idx) > 0:
        dm_main = df_meta.iloc[main_idx].reset_index(drop=True)
        dh_main = df_history.iloc[main_idx].reset_index(drop=True)

        t0 = time.time()
        def _cb(i, total, eta):
            if progress_callback is None:
                return
            done = i
            elapsed = time.time() - t0
            eta_full = int((n_total - done) * (elapsed / max(done, 1)))
            progress_callback(done, n_total, eta_full)

        main_out = process_all_skus(
            dm_main, dh_main,
            n_train=n_train,
            final_horizon=final_horizon,
            progress_callback=_cb,
            max_rows=None,
            target_first_month=target_first_month,
        )
        main_out["_orig_idx"] = main_idx
        parts.append(main_out)

    if len(fb_idx) > 0:
        dm_fb = df_meta.iloc[fb_idx].reset_index(drop=True)
        dh_fb = df_history.iloc[fb_idx].reset_index(drop=True)
        fb_out = _build_fallback_output(
            dm_fb, dh_fb,
            growth_all_season=growth_all_season,
            growth_seasonal=growth_seasonal,
            final_horizon=final_horizon,
            target_first_month=target_first_month,
        )
        fb_out["_orig_idx"] = fb_idx
        parts.append(fb_out)

    if progress_callback:
        progress_callback(n_total, n_total, 0)

    combined = pd.concat(parts, ignore_index=True)
    combined = combined.sort_values("_orig_idx", kind="stable").drop(columns=["_orig_idx"])
    combined = combined.reset_index(drop=True)
    return combined
