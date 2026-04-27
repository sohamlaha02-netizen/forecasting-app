"""ARIMA with light auto-order search.

The auto search tries a small grid of orders and picks the lowest AIC.
If statsmodels fails, falls back to (1,1,1). If that fails, naive."""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from preprocessing import ensure_monthly_frequency, clean_non_seasonal
from utils.postprocess import apply_non_seasonal_caps, apply_yoy_blend, final_safeguard

from .base import safe_last_value_forecast, has_enough_data

warnings.filterwarnings("ignore")

# Order candidates — keep small to stay fast at 2.5k SKUs
_ARIMA_CANDIDATES = [(1, 1, 1), (0, 1, 1)]


def _best_arima_order(ts_values):
    best = None
    best_aic = np.inf
    for order in _ARIMA_CANDIDATES:
        try:
            m = ARIMA(
                ts_values,
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit()
            if np.isfinite(m.aic) and m.aic < best_aic:
                best_aic = m.aic
                best = m
        except Exception:
            continue
    return best


def forecast(ts_raw: pd.Series, horizon: int = 3, seasonality: str = "ALL_SEASON") -> np.ndarray:
    ts = ensure_monthly_frequency(ts_raw.copy())
    if not has_enough_data(ts, 24):
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    ts = clean_non_seasonal(ts)

    try:
        fit = _best_arima_order(ts.values)
        if fit is None:
            return final_safeguard(safe_last_value_forecast(ts, horizon))
        fc = np.asarray(fit.forecast(horizon), dtype=float)
    except Exception:
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    fc = apply_non_seasonal_caps(fc, ts)
    fc = apply_yoy_blend(fc, ts, yoy_weight=0.90)
    return final_safeguard(fc)
