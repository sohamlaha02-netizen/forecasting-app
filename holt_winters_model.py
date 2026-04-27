"""Holt-Winters (Triple Exponential Smoothing).
Uses season-aware cleaning + YoY guardrail (+15% / -30%)."""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from preprocessing import ensure_monthly_frequency, clean_seasonal
from utils.postprocess import apply_yoy_guardrail, apply_yoy_blend, final_safeguard

from .base import safe_last_value_forecast, has_enough_data

warnings.filterwarnings("ignore")


def forecast(ts_raw: pd.Series, horizon: int = 3, seasonality: str = "WINTER") -> np.ndarray:
    ts = ensure_monthly_frequency(ts_raw.copy())
    if not has_enough_data(ts, 24):
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    ts = clean_seasonal(ts)

    # Try multiplicative first (preferred for FMCG), fall back to additive
    fc = None
    for seasonal_type in ("mul", "add"):
        try:
            model = ExponentialSmoothing(
                ts,
                trend="add",
                damped_trend=True,
                seasonal=seasonal_type,
                seasonal_periods=12,
            )
            result = model.fit()
            fc = np.asarray(result.forecast(horizon), dtype=float)
            if np.all(np.isfinite(fc)):
                break
        except Exception:
            continue

    if fc is None or not np.all(np.isfinite(fc)):
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    fc = apply_yoy_guardrail(fc, ts, upper_pct=0.15, lower_pct=0.30)
    fc = apply_yoy_blend(fc, ts, yoy_weight=0.6)
    return final_safeguard(fc)
