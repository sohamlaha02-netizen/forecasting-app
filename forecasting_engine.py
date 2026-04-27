"""
Core forecasting engine.

For each SKU:
  1. Split history: first 24 months train, last 12 months test.
  2. Run every eligible model on the 24-month training window; generate
     a 12-month forecast; score with WAPE on the 12-month test window.
  3. Pick the model with the lowest WAPE as "best".
  4. Retrain the best model on the full 36-month history and produce the
     final 3-month forecast (Mar/Apr/May 2026 given our TEST_DATA).
  5. Log MAPE/WAPE per model + chosen model for every SKU.

Why WAPE instead of MAPE for selection?
  MAPE explodes on near-zero actuals. For intermittent Winter SKUs whose
  Mar value is 50 units, a forecast of 100 gives MAPE=100%. WAPE weights
  by volume so the same error on a 50-unit SKU counts less than the same
  error on a 50,000-unit SKU. This matches the business-level aggregate
  accuracy metric (1 - Σ|err| / Σ|actual|).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from models import ALL_MODELS, eligible_models
from utils.data_loader import row_as_series, split_train_test
from utils.postprocess import wape


@dataclass
class SKUResult:
    row_idx: int
    meta: dict
    model_scores: dict = field(default_factory=dict)   # model -> WAPE on test
    best_model: str = ""
    best_model_wape: float = 999.99
    forecast: np.ndarray = field(default_factory=lambda: np.zeros(3))
    error: str = ""


def _score_model_on_test(forecast_fn: Callable, ts_train: pd.Series,
                         y_test: np.ndarray, horizon: int,
                         seasonality: str) -> tuple[np.ndarray, float]:
    """Run a model on the training window and return (forecast, WAPE)."""
    preds = forecast_fn(ts_train, horizon=horizon, seasonality=seasonality)
    score = wape(y_test, preds)
    return preds, score


def forecast_sku(
    row: pd.Series,
    date_cols,
    n_train: int = 24,
    final_horizon: int = 3,
    seasonality: str | None = None,
    meta: dict | None = None,
    target_first_month: "pd.Timestamp | None" = None,
) -> SKUResult:
    """Forecast a single SKU end-to-end.

    target_first_month: if given, forecasts are computed to COVER the
    calendar months [target_first_month, target_first_month + (horizon-1)].
    This matters when a row has trailing NaN values (i.e. the real
    last-observed month is earlier than the column labels suggest —
    for instance after realignment). We forecast from the true last
    observation forward, then slice out the target window.
    """
    meta = meta or {}
    seasonality = (seasonality or meta.get("Seasonality") or "ALL_SEASON").upper()

    ts_full = row_as_series(row, date_cols)
    result = SKUResult(row_idx=int(row.name), meta=meta)

    try:
        train_cols = sorted(date_cols)[:n_train]
        test_cols = sorted(date_cols)[n_train:]
        ts_train = ts_full.loc[train_cols]
        y_test = pd.to_numeric(ts_full.loc[test_cols], errors="coerce").fillna(0).values

        test_horizon = len(test_cols)
        if test_horizon == 0 or len(ts_train.dropna()) < 12:
            # Not enough data for backtest — just naive
            last = float(ts_train.dropna().iloc[-1]) if ts_train.dropna().size else 0.0
            result.forecast = np.repeat(last, final_horizon)
            result.best_model = "Naive"
            result.error = "Insufficient data for backtest"
            return result

        # 1. Evaluate every eligible model
        models = eligible_models(seasonality)
        best_model_name = None
        best_score = np.inf
        for name, fn in models.items():
            try:
                _, score = _score_model_on_test(fn, ts_train, y_test,
                                                test_horizon, seasonality)
                result.model_scores[name] = round(score, 2)
                if score < best_score:
                    best_score = score
                    best_model_name = name
            except Exception as e:
                result.model_scores[name] = f"Failed: {type(e).__name__}"

        if best_model_name is None:
            last = float(ts_full.dropna().iloc[-1]) if ts_full.dropna().size else 0.0
            result.forecast = np.repeat(last, final_horizon)
            result.best_model = "Naive"
            result.error = "All models failed"
            return result

        # 2. Determine how many months to actually forecast
        last_real = ts_full.dropna().index.max()
        if target_first_month is not None and last_real is not None:
            months_from_last_to_target = (
                (target_first_month.year - last_real.year) * 12
                + (target_first_month.month - last_real.month)
            )
            # Forecast from last_real+1 up to target + (final_horizon - 1)
            total_horizon = max(final_horizon,
                                months_from_last_to_target + final_horizon - 1)
            slice_start = max(0, months_from_last_to_target - 1)
        else:
            total_horizon = final_horizon
            slice_start = 0

        # 3. Retrain best on FULL history, forecast
        best_fn = ALL_MODELS[best_model_name]
        full_fc = best_fn(ts_full, horizon=total_horizon, seasonality=seasonality)
        final_fc = full_fc[slice_start:slice_start + final_horizon]
        if len(final_fc) < final_horizon:
            # Pad with the last forecasted value if something went wrong
            pad = np.repeat(final_fc[-1] if len(final_fc) else 0.0,
                            final_horizon - len(final_fc))
            final_fc = np.concatenate([final_fc, pad])

        result.best_model = best_model_name
        result.best_model_wape = round(float(best_score), 2)
        result.forecast = np.asarray(final_fc, dtype=float)

    except Exception as e:
        last = float(ts_full.dropna().iloc[-1]) if ts_full.dropna().size else 0.0
        result.forecast = np.repeat(last, final_horizon)
        result.best_model = "Naive"
        result.error = f"{type(e).__name__}: {e}"
    return result


def process_all_skus(
    df_meta: pd.DataFrame,
    df_history: pd.DataFrame,
    n_train: int = 24,
    final_horizon: int = 3,
    progress_callback=None,
    max_rows: int | None = None,
    target_first_month: "pd.Timestamp | None" = None,
) -> pd.DataFrame:
    """Run the full pipeline over every row.

    Returns a DataFrame combining metadata + per-model MAPE/WAPE +
    best model + 3-month forecast columns.
    """
    n_total = len(df_meta) if max_rows is None else min(max_rows, len(df_meta))
    date_cols = sorted(df_history.columns)
    # Default: forecast starting right after the last labeled column
    if target_first_month is None:
        target_first_month = date_cols[-1] + pd.DateOffset(months=1)
    t0 = time.time()

    out_rows = []
    for i in range(n_total):
        meta_row = df_meta.iloc[i].to_dict()
        hist_row = df_history.iloc[i]
        hist_row.name = i
        seasonality = meta_row.get("Seasonality", "ALL_SEASON")

        r = forecast_sku(
            hist_row,
            date_cols=date_cols,
            n_train=n_train,
            final_horizon=final_horizon,
            seasonality=seasonality,
            meta=meta_row,
            target_first_month=target_first_month,
        )

        row_out = dict(meta_row)
        for m_name in ALL_MODELS:
            key = f"WAPE_{m_name.replace(' ', '_').replace('-', '_')}"
            row_out[key] = r.model_scores.get(m_name, "Skipped")
        row_out["Best_Model"] = r.best_model
        row_out["Best_Model_WAPE"] = r.best_model_wape
        for h in range(final_horizon):
            row_out[f"Forecast_M{h+1}"] = round(float(r.forecast[h]), 2)
        row_out["Error_Log"] = r.error

        out_rows.append(row_out)

        if progress_callback is not None:
            elapsed = time.time() - t0
            eta_sec = int((n_total - (i + 1)) * (elapsed / (i + 1)))
            progress_callback(i + 1, n_total, eta_sec)

    return pd.DataFrame(out_rows)
