"""
Sales-value post-processing.

If the metadata frame has an `average_rate` column (numeric price per
unit), this module adds `Sales_Value_MN` columns alongside the existing
`Forecast_MN` columns. When the column is absent, `attach_sales_value`
is a no-op and returns the input unchanged.

This is purely additive — no forecast unit values are modified.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


RATE_COLUMN_CANDIDATES = ("average_rate", "Average_Rate", "Avg_Rate",
                          "AverageRate", "avg_rate")


def _find_rate_column(df: pd.DataFrame) -> str | None:
    for c in RATE_COLUMN_CANDIDATES:
        if c in df.columns:
            return c
    # Case-insensitive match as a final attempt
    lower_map = {str(c).lower(): c for c in df.columns}
    for cand in RATE_COLUMN_CANDIDATES:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def attach_sales_value(
    final_df: pd.DataFrame,
    df_meta: pd.DataFrame | None = None,
    horizon: int = 3,
    forecast_cols: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Append Sales_Value_MN columns to `final_df` using `average_rate`.

    Parameters
    ----------
    final_df : DataFrame
        Output of `process_all_skus(_with_fallback)`. Must contain
        Forecast_M1 ... Forecast_M{horizon} OR Forecast_YYYY_MM columns.
    df_meta : DataFrame, optional
        If the rate column is not in `final_df`, look it up here
        (aligned by row position).
    horizon : int
        Number of forecast months.
    forecast_cols : iterable of str, optional
        Override the auto-detected forecast columns.

    Returns
    -------
    DataFrame
        The input with Sales_Value_* columns appended. If no rate
        column is found, the input is returned unchanged (no-op).
    """
    out = final_df.copy()

    rate_col = _find_rate_column(out)
    rate_source = out if rate_col else None
    if rate_col is None and df_meta is not None:
        rate_col = _find_rate_column(df_meta)
        rate_source = df_meta if rate_col else None

    if rate_col is None:
        return out  # No-op — column not present

    rates = pd.to_numeric(rate_source[rate_col], errors="coerce").fillna(0.0)
    # Align by position when coming from df_meta
    if rate_source is not out:
        rates = pd.Series(rates.values[: len(out)], index=out.index)

    # Auto-detect forecast columns
    if forecast_cols is None:
        mn_cols = [f"Forecast_M{h+1}" for h in range(horizon)
                   if f"Forecast_M{h+1}" in out.columns]
        cal_cols = [c for c in out.columns if c.startswith("Forecast_") and
                    c[len("Forecast_"):] and c[len("Forecast_"):][0].isdigit()]
        # Prefer calendar-labeled if present (main.py renames), else Forecast_MN
        forecast_cols = cal_cols if cal_cols else mn_cols

    for col in forecast_cols:
        fc_vals = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
        sv_col = col.replace("Forecast_", "Sales_Value_", 1) \
            if col.startswith("Forecast_") else f"Sales_Value_{col}"
        out[sv_col] = (fc_vals.values * rates.values).round(2)

    return out
