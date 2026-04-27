"""Holt's linear trend with damping. Non-seasonal."""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import Holt

from preprocessing import ensure_monthly_frequency, clean_non_seasonal
from utils.postprocess import apply_non_seasonal_caps, apply_yoy_blend, final_safeguard

from .base import safe_last_value_forecast, has_enough_data

warnings.filterwarnings("ignore")


def forecast(ts_raw: pd.Series, horizon: int = 3, seasonality: str = "ALL_SEASON") -> np.ndarray:
    ts = ensure_monthly_frequency(ts_raw.copy())
    if not has_enough_data(ts, 12):
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    ts = clean_non_seasonal(ts)

    try:
        model = Holt(ts.values, damped_trend=True)
        fit = model.fit()
        fc = np.asarray(fit.forecast(horizon), dtype=float)
    except Exception:
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    fc = apply_non_seasonal_caps(fc, ts)
    fc = apply_yoy_blend(fc, ts, yoy_weight=0.90)
    return final_safeguard(fc)
