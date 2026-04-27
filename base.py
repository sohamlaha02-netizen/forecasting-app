"""
Common model utilities.

Every model in this package follows the contract:
  forecast(ts_raw, horizon=3, seasonality='ALL_SEASON') -> np.ndarray[horizon]

`ts_raw` is a pandas Series with a DatetimeIndex of monthly frequency.
Implementations must NEVER raise on bad input — they return a safe
fallback (last observed value) and set an internal `last_error` attr
so the engine can log it.
"""

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def safe_last_value_forecast(ts: pd.Series, horizon: int = 3) -> np.ndarray:
    """Naive fallback: repeat the last observation."""
    if len(ts) == 0:
        return np.zeros(horizon)
    return np.repeat(float(ts.iloc[-1]), horizon)


def has_enough_data(ts: pd.Series, min_length: int) -> bool:
    """Model should short-circuit to fallback if data is too short or flat."""
    if len(ts) < min_length:
        return False
    if float(ts.std()) == 0:
        return False
    return True
