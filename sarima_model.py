"""SARIMA with a small seasonal-order search.
For seasonal SKUs only. YoY guardrail applied post-forecast."""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from preprocessing import ensure_monthly_frequency, clean_seasonal
from utils.postprocess import apply_yoy_guardrail, apply_yoy_blend, final_safeguard

from .base import safe_last_value_forecast, has_enough_data

warnings.filterwarnings("ignore")

_SARIMA_CANDIDATES = [
    ((1, 0, 1), (1, 1, 0, 12)),
    ((0, 1, 1), (0, 1, 1, 12)),
]


def _best_sarima(ts):
    best = None
    best_aic = np.inf
    for order, seasonal_order in _SARIMA_CANDIDATES:
        try:
            m = SARIMAX(
                ts,
                order=order,
                seasonal_order=seasonal_order,
                trend="n",
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            if np.isfinite(m.aic) and m.aic < best_aic:
                best_aic = m.aic
                best = m
        except Exception:
            continue
    return best


def forecast(ts_raw: pd.Series, horizon: int = 3, seasonality: str = "WINTER") -> np.ndarray:
    ts = ensure_monthly_frequency(ts_raw.copy())
    if not has_enough_data(ts, 24):
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    ts = clean_seasonal(ts)

    try:
        fit = _best_sarima(ts)
        if fit is None:
            return final_safeguard(safe_last_value_forecast(ts, horizon))
        fc = np.asarray(fit.forecast(horizon), dtype=float)
        if not np.all(np.isfinite(fc)):
            return final_safeguard(safe_last_value_forecast(ts, horizon))
    except Exception:
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    fc = apply_yoy_guardrail(fc, ts, upper_pct=0.15, lower_pct=0.30)
    fc = apply_yoy_blend(fc, ts, yoy_weight=0.6)
    return final_safeguard(fc)
