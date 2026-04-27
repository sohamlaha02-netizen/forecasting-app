"""
Short-history fallback.

For rows where the main engine's 24-train / 12-test split is not
statistically meaningful, a simple rule-based forecast is used instead.

Trigger: row has strictly fewer than MIN_MONTHS_FOR_MAIN_ENGINE
non-NaN observations.

Rules (per business spec):
  * Non-seasonal ("All Seasons"):
        fc = mean(last 3 available months) * (1 + growth_all_season)
  * Seasonal ("Winter" / "Summer"):
        fc = same-month-last-year value * (1 + growth_seasonal)
        (falls back to last-3-month mean if same-month-last-year is not available)

This module produces a 3-month horizon by default and never throws.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

# Main-engine eligibility threshold — only affects which path a row takes.
# NOT a modeling parameter.
MIN_MONTHS_FOR_MAIN_ENGINE: int = 30

DEFAULT_GROWTH_ALL_SEASON: float = 0.10
DEFAULT_GROWTH_SEASONAL: float = 0.15


def is_seasonal(seasonality: str | None) -> bool:
    if seasonality is None:
        return False
    s = str(seasonality).upper().strip()
    return s in ("WINTER", "SUMMER")


def _yoy_value_for(ts: pd.Series, target_date: pd.Timestamp) -> float | None:
    """Return the value of `ts` exactly 12 months before `target_date`,
    if present and non-null. Otherwise None."""
    yoy_date = target_date - pd.DateOffset(months=12)
    if yoy_date in ts.index:
        v = ts.loc[yoy_date]
        if pd.notna(v):
            return float(v)
    return None


def forecast_short_history(
    ts: pd.Series,
    seasonality: str | None,
    growth_all_season: float = DEFAULT_GROWTH_ALL_SEASON,
    growth_seasonal: float = DEFAULT_GROWTH_SEASONAL,
    horizon: int = 3,
) -> Tuple[np.ndarray, str]:
    """Compute fallback forecast for a short-history SKU.

    Parameters
    ----------
    ts : pd.Series
        Monthly history. May contain NaNs. Index must be DatetimeIndex
        or parseable as dates.
    seasonality : str | None
        Row's seasonality tag. Treated as seasonal if value is Winter
        or Summer; otherwise non-seasonal.
    growth_all_season, growth_seasonal : float
        Multiplicative growth factors (e.g. 0.10 means +10%).
    horizon : int
        Number of months to forecast (default 3).

    Returns
    -------
    (forecast, method_label) : (np.ndarray of shape [horizon], str)
        Forecast is always non-negative. `method_label` describes the
        rule actually used, for logging:
          - "Fallback_AllSeasons_Growth"
          - "Fallback_Seasonal_YoYGrowth"       (all horizon steps used YoY)
          - "Fallback_Seasonal_MixedGrowth"     (some steps YoY, some mean)
          - "Fallback_Seasonal_MeanGrowth"      (no YoY data available)
          - "Fallback_Naive"                    (empty history)
    """
    clean = ts.dropna() if isinstance(ts, pd.Series) else pd.Series(dtype=float)
    if len(clean) == 0:
        return np.zeros(horizon, dtype=float), "Fallback_Naive"

    # Ensure datetime index so we can compute same-month-last-year
    if not isinstance(clean.index, pd.DatetimeIndex):
        try:
            clean.index = pd.to_datetime(clean.index)
        except Exception:
            # Fall back to non-seasonal treatment
            avg3 = float(clean.tail(3).mean())
            fc = np.repeat(avg3 * (1 + growth_all_season), horizon)
            return np.maximum(fc, 0.0), "Fallback_AllSeasons_Growth"

    last_observed = clean.index.max()
    avg3 = float(clean.tail(3).mean())

    if not is_seasonal(seasonality):
        # Case A — All Seasons: last-3-month mean * (1 + growth)
        fc_val = avg3 * (1 + growth_all_season)
        return np.maximum(np.repeat(fc_val, horizon), 0.0), "Fallback_AllSeasons_Growth"

    # Case B — Seasonal: same-month-last-year * (1 + growth), per horizon step
    out = np.zeros(horizon, dtype=float)
    yoy_hits = 0

    for h in range(1, horizon + 1):
        target = last_observed + pd.DateOffset(months=h)
        yoy = _yoy_value_for(clean, target)
        if yoy is not None:
            out[h - 1] = yoy * (1 + growth_seasonal)
            yoy_hits += 1
        else:
            # Degrade gracefully to mean-growth; use growth_all_season because
            # growth_seasonal is a YoY rate and doesn't apply to a mean baseline.
            out[h - 1] = avg3 * (1 + growth_all_season)

    # Label reflects what actually ran across all horizon steps
    if yoy_hits == horizon:
        method = "Fallback_Seasonal_YoYGrowth"
    elif yoy_hits == 0:
        method = "Fallback_Seasonal_MeanGrowth"
    else:
        method = "Fallback_Seasonal_MixedGrowth"

    return np.maximum(out, 0.0), method


def compute_fallback_wape(
    ts: pd.Series,
    seasonality: str | None,
    growth_all_season: float = DEFAULT_GROWTH_ALL_SEASON,
    growth_seasonal: float = DEFAULT_GROWTH_SEASONAL,
    n_test: int = 3,
) -> float | None:
    """Estimate WAPE for the fallback method using a held-out validation split.

    Holds out the last `n_test` non-NaN observations as actuals, trains the
    fallback rule on the remaining history, and returns WAPE so accuracy is
    comparable with main-engine rows.

    Parameters
    ----------
    ts : pd.Series
        Full monthly history (same series passed to forecast_short_history).
    seasonality : str | None
        Row's seasonality tag.
    growth_all_season, growth_seasonal : float
        Same growth factors used for forecasting.
    n_test : int
        Number of trailing months to hold out (default 3, matching horizon).

    Returns
    -------
    float | None
        WAPE in [0, inf), or None if there is insufficient history to split
        (fewer than n_test + 1 non-NaN observations).
    """
    clean = ts.dropna() if isinstance(ts, pd.Series) else pd.Series(dtype=float)
    if len(clean) < n_test + 1:
        return None

    train = clean.iloc[:-n_test]
    actuals = clean.iloc[-n_test:].values.astype(float)

    preds, _ = forecast_short_history(
        train,
        seasonality=seasonality,
        growth_all_season=growth_all_season,
        growth_seasonal=growth_seasonal,
        horizon=n_test,
    )

    total_actual = np.sum(np.abs(actuals))
    if total_actual == 0:
        return None  # WAPE undefined when all actuals are zero

    wape = float(np.sum(np.abs(actuals - preds)) / total_actual * 100)
    return round(wape, 4)
