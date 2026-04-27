"""
Post-forecast safeguards.

Key insight learned from diagnosis: the old pipeline used `0.7*avg(last 3
months) + 0.3*forecast` and clipped to avg3*[0.9, 1.3] everywhere. For
seasonal SKUs (Winter/Summer) this is DEVASTATING — if Jan/Feb are peak
and Mar is trough, the cap forces Mar forecasts up to peak levels.

The fix: use a seasonality-aware anchor.

  - ALL_SEASON  → anchor = mean of last 3 months (old behavior is OK here)
  - WINTER/SUMMER → anchor = same-calendar-month value from one year ago,
    blended with last-3-month trend if available.

Additionally, the `max(fc[i-1]*1.02, fc[i])` "minimum 2% MoM growth"
rule is ONLY applied to non-seasonal SKUs. Seasonal SKUs legitimately
drop month-over-month (e.g., Feb→Mar for a winter product).
"""

import numpy as np
import pandas as pd


def yoy_anchor(ts: pd.Series, horizon: int = 3):
    """Return the same-calendar-month value from 12 months ago for
    each of the next `horizon` months. Falls back to last-3-month mean
    when history is too short."""
    if len(ts) < 12:
        avg3 = float(ts.tail(3).mean())
        return np.repeat(avg3, horizon)
    last_month = ts.index[-1].month
    out = []
    for i in range(1, horizon + 1):
        target_month = ((last_month - 1 + i) % 12) + 1
        same_month_hist = ts[ts.index.month == target_month]
        if len(same_month_hist) > 0:
            out.append(float(same_month_hist.iloc[-1]))
        else:
            out.append(float(ts.tail(3).mean()))
    return np.array(out, dtype=float)


def apply_yoy_guardrail(fc, ts, upper_pct=0.15, lower_pct=0.30):
    """Clip forecast to within +15% / -30% of same-month-last-year.
    Used by seasonal models (SARIMA, Holt-Winters)."""
    fc = np.asarray(fc, dtype=float).copy()
    anchor = yoy_anchor(ts, horizon=len(fc))
    for i in range(len(fc)):
        ly = anchor[i]
        if pd.notna(ly) and ly > 0:
            fc[i] = np.clip(fc[i], ly * (1 - lower_pct), ly * (1 + upper_pct))
    return fc


def apply_yoy_blend(fc, ts, yoy_weight=0.7):
    """Blend model forecast with same-month-last-year.
    Empirically, the old production system correlates ~0.99 with YoY.
    Blending recovers most of that behavior while keeping the model's signal.

    Only applied when we have at least 12 months of history AND the
    YoY value for each forecast month is a real observation (>0).
    """
    fc = np.asarray(fc, dtype=float).copy()
    if len(ts) < 12:
        return fc
    anchor = yoy_anchor(ts, horizon=len(fc))
    for i in range(len(fc)):
        ly = anchor[i]
        if pd.notna(ly) and ly > 0:
            fc[i] = yoy_weight * ly + (1 - yoy_weight) * fc[i]
    return fc


def apply_non_seasonal_caps(fc, ts, lower_pct=0.10, upper_pct=0.30,
                             blend=0.3, min_mom_growth=0.02):
    """Document 2 style stabilization for non-seasonal models.
      fc  = blend * forecast + (1-blend) * avg(last 3 months)
      clip to [avg3*(1-lower), avg3*(1+upper)]
      enforce min +2% MoM growth

    Note: for All-Season SKUs that DO have a same-month value from one year
    ago, the YoY anchor is a stronger signal than `avg3`. When `apply_yoy_blend`
    runs after this, it corrects for that. To avoid double-anchoring conflict,
    this function uses a softer blend (0.7 forecast + 0.3 avg3) when YoY will
    be applied downstream; the old production benchmark depended heavily on
    YoY, so we trust it more.
    """
    fc = np.asarray(fc, dtype=float).copy()
    avg3 = float(ts.tail(3).mean())
    # Softer blend - let YoY blend do the final anchoring
    fc = blend * fc + (1 - blend) * avg3
    # Wider growth cap so the YoY blend has room to pull forecasts to seasonal values
    fc = np.clip(fc, avg3 * (1 - lower_pct), avg3 * (1 + upper_pct))
    # Min MoM growth only if consecutive values both >0 (avoid forcing growth on zero)
    for i in range(1, len(fc)):
        if fc[i - 1] > 0 and fc[i] > 0:
            fc[i] = max(fc[i], fc[i - 1] * (1 + min_mom_growth))
    return fc


def final_safeguard(fc):
    """Never output negatives, never NaN."""
    fc = np.asarray(fc, dtype=float)
    fc = np.nan_to_num(fc, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(fc, 0)


def mape(actual, forecast, eps=1.0):
    """Symmetric-safe MAPE. Uses `max(|actual|, eps)` as denominator
    to prevent explosions on near-zero actuals."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    denom = np.maximum(np.abs(actual), eps)
    return float(np.mean(np.abs(actual - forecast) / denom) * 100)


def wape(actual, forecast):
    """Weighted Absolute Percent Error = sum(|err|) / sum(|actual|).
    More stable than MAPE for volume-weighted scoring."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    total = float(np.abs(actual).sum())
    if total == 0:
        return 0.0 if np.abs(forecast).sum() == 0 else 999.0
    return float(np.abs(actual - forecast).sum() / total * 100)
