"""Linear Regression with sin/cos seasonal features.
Document 2 logic + non-seasonal caps."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from preprocessing import ensure_monthly_frequency, clean_non_seasonal
from utils.postprocess import apply_non_seasonal_caps, apply_yoy_blend, final_safeguard

from .base import safe_last_value_forecast, has_enough_data


def forecast(ts_raw: pd.Series, horizon: int = 3, seasonality: str = "ALL_SEASON") -> np.ndarray:
    ts = ensure_monthly_frequency(ts_raw.copy())
    if not has_enough_data(ts, 12):
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    ts = clean_non_seasonal(ts)

    try:
        t = np.arange(len(ts))
        m = ts.index.month
        X = np.column_stack([t, np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)])
        model = LinearRegression().fit(X, ts.values)

        future_t = np.arange(len(ts), len(ts) + horizon)
        future_month = [((ts.index[-1].month + i) - 1) % 12 + 1 for i in range(1, horizon + 1)]
        future_X = np.column_stack([
            future_t,
            np.sin(2 * np.pi * np.array(future_month) / 12),
            np.cos(2 * np.pi * np.array(future_month) / 12),
        ])
        fc = model.predict(future_X).astype(float)
    except Exception:
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    fc = apply_non_seasonal_caps(fc, ts)
    fc = apply_yoy_blend(fc, ts, yoy_weight=0.90)
    return final_safeguard(fc)
