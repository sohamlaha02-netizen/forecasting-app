"""
Data cleaning — Document 2 compliant.

Two parallel tracks:
  - NON-SEASONAL (for ARIMA, Linear, Holt, XGBoost, RF):
      rolling 12-month IQR outlier clipping
      rolling 6-month median zero replacement
  - SEASONAL (for SARIMA, Holt-Winters):
      per-month 5-95 percentile outlier clipping
      per-month median zero replacement (up to 24 months lookback)

Missing months → interpolate linearly, then bfill/ffill edges.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------
# Missing-month handling
# ---------------------------------------------------------------
def ensure_monthly_frequency(ts: pd.Series) -> pd.Series:
    """Force a DatetimeIndex to month-start frequency ('MS') and
    interpolate any INTERNAL gaps. Trailing NaNs are dropped (they
    indicate history that has not yet been observed)."""
    if not isinstance(ts.index, pd.DatetimeIndex):
        ts.index = pd.to_datetime(ts.index, dayfirst=True, errors="coerce")
    ts = ts[~ts.index.isna()].sort_index()

    # Drop trailing NaNs (unobserved future months, e.g. after realignment)
    last_valid = ts.last_valid_index()
    if last_valid is not None:
        ts = ts.loc[:last_valid]

    # Also drop leading NaNs (product didn't exist yet)
    first_valid = ts.first_valid_index()
    if first_valid is not None:
        ts = ts.loc[first_valid:]

    ts = ts.asfreq("MS")
    if ts.isna().any():
        ts = ts.interpolate(method="linear").bfill().ffill()
    return ts.astype(float)


def intermittency_ratio(ts: pd.Series) -> float:
    """Share of months with zero demand. >0.3 = intermittent."""
    if len(ts) == 0:
        return 0.0
    return float((ts == 0).mean())


# ---------------------------------------------------------------
# Non-seasonal cleaning (ARIMA, Linear, Holt, XGBoost, RF)
# ---------------------------------------------------------------
def clean_non_seasonal(ts: pd.Series) -> pd.Series:
    """Rolling 12-month IQR outlier clip + rolling 6-month median
    zero replacement. Floor at 0.01."""
    ts = ts.copy().astype(float)

    # 1. Rolling IQR outlier treatment
    window = 12
    cleaned = ts.copy()
    for i in range(len(ts)):
        hist = ts.iloc[max(0, i - window):i]
        if len(hist) >= 6:
            q1, q3 = hist.quantile(0.25), hist.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            cleaned.iloc[i] = np.clip(ts.iloc[i], lower, upper)
    ts = cleaned

    # 2. Rolling 6-month median zero replacement
    for i in range(len(ts)):
        if ts.iloc[i] == 0:
            hist = ts.iloc[max(0, i - 6):i]
            med = hist[hist > 0].median()
            if pd.notna(med):
                ts.iloc[i] = med

    # 3. Floor (prevent log-domain issues)
    ts[ts <= 0] = 0.01
    return ts


# ---------------------------------------------------------------
# Seasonal cleaning (SARIMA, Holt-Winters)
# ---------------------------------------------------------------
def clean_seasonal(ts: pd.Series) -> pd.Series:
    """Per-month 5-95 pct outlier clip + season-aware zero replacement.
    Floor at 0.01. Preserves monthly frequency."""
    ts = ts.copy().astype(float)
    original_index = ts.index

    # 1. Per-calendar-month 5-95 percentile clip
    df = ts.to_frame(name="y")
    df["month"] = df.index.month

    def clip_group(g):
        q05, q95 = g["y"].quantile(0.05), g["y"].quantile(0.95)
        g["y"] = np.clip(g["y"], q05, q95)
        return g

    df = df.groupby("month", group_keys=False).apply(clip_group).sort_index()
    ts = df["y"]
    ts.index = original_index
    ts = ts.asfreq("MS")

    # 2. Season-aware zero replacement (same month, past 24 values)
    for i in range(len(ts)):
        if ts.iloc[i] == 0:
            m = ts.index[i].month
            hist = ts[(ts.index.month == m) & (ts.index < ts.index[i])].tail(24)
            med = hist[hist > 0].median()
            if pd.notna(med):
                ts.iloc[i] = med

    ts[ts <= 0] = 0.01
    return ts


# ---------------------------------------------------------------
# Feature engineering helpers (for XGBoost / RF)
# ---------------------------------------------------------------
def build_ml_features(ts: pd.Series) -> pd.DataFrame:
    """Lag + rolling + trend features for ML models.

    Returns a frame with columns:
      y, t, month_sin, month_cos,
      lag1, lag2, lag3, lag6, lag12,
      roll3_mean, roll6_mean, roll12_mean, trend_6
    """
    df = pd.DataFrame({"y": ts.values}, index=ts.index)
    df["t"] = np.arange(len(df))
    m = df.index.month
    df["month_sin"] = np.sin(2 * np.pi * m / 12)
    df["month_cos"] = np.cos(2 * np.pi * m / 12)
    for lag in (1, 2, 3, 6, 12):
        df[f"lag{lag}"] = df["y"].shift(lag)
    df["roll3_mean"] = df["y"].shift(1).rolling(3, min_periods=1).mean()
    df["roll6_mean"] = df["y"].shift(1).rolling(6, min_periods=1).mean()
    df["roll12_mean"] = df["y"].shift(1).rolling(12, min_periods=1).mean()
    df["trend_6"] = df["y"].shift(1).rolling(6, min_periods=2).mean() - \
        df["y"].shift(7).rolling(6, min_periods=2).mean()
    return df
