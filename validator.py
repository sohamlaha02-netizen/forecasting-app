"""
Shift-aware validation.

Problem encountered with this dataset: the input file's column labels
can be offset by N months relative to a validation file (e.g. TEST_DATA
labels monthly columns 2023-03..2026-02, but the actual data for ~97%
of rows corresponds to Nov 2022..Oct 2025 on the validation file).

This module detects the per-row shift by finding the offset that
minimizes disagreement on overlapping months, then validates the
forecast against the correctly-aligned actuals.
"""

from __future__ import annotations

import datetime as dt
from typing import Iterable

import numpy as np
import pandas as pd


def _datetime_cols(df: pd.DataFrame) -> list:
    return sorted([c for c in df.columns if isinstance(c, (pd.Timestamp, dt.datetime))])


def detect_row_shift(
    test_row_values: np.ndarray,
    test_dates: Iterable[pd.Timestamp],
    book_row_values: np.ndarray,
    book_dates: Iterable[pd.Timestamp],
    max_shift: int = 12,
) -> tuple[int, float]:
    """Find the integer month-shift that best aligns `test_row` with `book_row`.

    A positive shift means TEST's label is `shift` months AHEAD of the
    true calendar date (i.e. TEST[2026-02] really holds 2026-02-minus-shift).

    Returns (shift, normalized_error). Zero shift = labels agree.
    """
    test_dates = list(test_dates)
    book_dates = list(book_dates)
    if len(test_dates) == 0 or len(book_dates) == 0:
        return 0, np.inf

    # Build a date -> index map for Book2
    book_idx = {d: i for i, d in enumerate(book_dates)}

    best_shift, best_err = 0, np.inf
    # Normalization: ignore rows whose values are all zero/NaN
    t_vals = pd.to_numeric(test_row_values, errors="coerce")
    b_vals = pd.to_numeric(book_row_values, errors="coerce")
    scale = float(np.nanmean(np.abs(t_vals))) if np.any(~np.isnan(t_vals)) else 1.0
    if scale == 0 or np.isnan(scale):
        return 0, np.inf

    for shift in range(-max_shift, max_shift + 1):
        errs, n = 0.0, 0
        for i, td in enumerate(test_dates):
            # True date for TEST[i] is td - shift months
            true_date = pd.Timestamp(td) - pd.DateOffset(months=shift)
            j = book_idx.get(true_date)
            if j is None:
                continue
            tv, bv = t_vals[i], b_vals[j]
            if pd.isna(tv) or pd.isna(bv):
                continue
            errs += abs(tv - bv)
            n += 1
        if n >= 6:  # require enough overlap to be meaningful
            norm_err = errs / (n * scale)
            if norm_err < best_err:
                best_err = norm_err
                best_shift = shift

    return best_shift, best_err


def detect_shifts_for_all_rows(
    df_history: pd.DataFrame,
    df_meta: pd.DataFrame,
    validation_df: pd.DataFrame,
    key_cols: list[str],
    val_key_map: dict,
) -> pd.Series:
    """For each row in df_history, detect the shift relative to its
    matching row in validation_df.

    Returns a Series indexed like df_history whose values are the
    detected month-shift (positive => TEST labels are AHEAD of truth).
    Rows without a match in validation_df get NaN.
    """
    val_renamed = validation_df.rename(columns=val_key_map).copy()
    for c in key_cols:
        val_renamed[c] = val_renamed[c].astype(str).str.strip()
    for c in key_cols:
        df_meta[c] = df_meta[c].astype(str).str.strip()

    test_dates = _datetime_cols(df_history)
    book_dates = _datetime_cols(val_renamed)

    # Build a mapping: metadata-key -> validation row index
    val_index = {}
    for i in range(len(val_renamed)):
        key = tuple(val_renamed.iloc[i][c] for c in key_cols)
        val_index[key] = i

    shifts = []
    for i in range(len(df_meta)):
        key = tuple(df_meta.iloc[i][c] for c in key_cols)
        if key not in val_index:
            shifts.append(np.nan)
            continue
        j = val_index[key]
        t_vals = df_history.iloc[i][test_dates].values.astype(float)
        b_vals = val_renamed.iloc[j][book_dates].values.astype(float)
        shift, _ = detect_row_shift(t_vals, test_dates, b_vals, book_dates)
        shifts.append(shift)
    return pd.Series(shifts, index=df_meta.index, name="row_shift")


def validate_forecasts(
    forecasts_df: pd.DataFrame,
    df_history: pd.DataFrame,
    df_meta: pd.DataFrame,
    validation_df: pd.DataFrame,
    key_cols: list[str] = ("Code", "Brand", "Depot", "Channel"),
    val_key_map: dict | None = None,
    forecast_col_prefix: str = "Forecast_M",
    horizon: int = 3,
    auto_detect_shift: bool = True,
) -> dict:
    """Align forecasts to validation actuals — handling row-level shift —
    and report per-seasonality accuracy.

    The engine's `Forecast_M1` is defined as "one month after the last
    month of observed history for this row". If the row's labels are
    shifted by `s` months (positive = labels ahead of truth), then
    `Forecast_M1` actually targets (last_label_date - s + 1 month).
    """
    key_cols = list(key_cols)
    # FIX BUG 2: "Design Code" added so HCD validation files are recognised.
    # data_loader renames "Design Code" -> "Code" in the forecast output;
    # the validation file must be renamed the same way before the merge.
    val_key_map = val_key_map or {
        "Apr Unique": "Code", "Unique Code": "Code", "Design Code": "Code",
        "Brand Name": "Brand", "Brand": "Brand",
        "Depot Code": "Depot", "Depot": "Depot",
        "Channel Name": "Channel", "Sales Channel": "Channel",
    }
    val_renamed = validation_df.rename(columns=val_key_map).copy()
    for c in key_cols:
        val_renamed[c] = val_renamed[c].astype(str).str.strip()
        forecasts_df[c] = forecasts_df[c].astype(str).str.strip()
        df_meta[c] = df_meta[c].astype(str).str.strip()

    # Detect shifts
    if auto_detect_shift:
        shifts = detect_shifts_for_all_rows(df_history, df_meta, validation_df, key_cols, val_key_map)
    else:
        shifts = pd.Series([0] * len(df_meta), index=df_meta.index)

    # Build validation lookup: key -> row
    val_index = {}
    for i in range(len(val_renamed)):
        key = tuple(val_renamed.iloc[i][c] for c in key_cols)
        val_index[key] = i

    test_dates = _datetime_cols(df_history)
    last_test_date = test_dates[-1] if test_dates else None
    if last_test_date is None:
        return {"error": "No date columns in history"}

    # Collect validation pairs per horizon
    per_horizon = [[] for _ in range(horizon)]  # list of (actual, forecast, seasonality)

    for i in range(len(forecasts_df)):
        key = tuple(forecasts_df.iloc[i][c] for c in key_cols)
        if key not in val_index:
            continue
        j = val_index[key]
        shift = int(shifts.iloc[i]) if pd.notna(shifts.iloc[i]) else 0

        for h in range(horizon):
            label_target = last_test_date + pd.DateOffset(months=h + 1)
            true_target = label_target - pd.DateOffset(months=shift)
            if true_target not in val_renamed.columns:
                continue
            actual = val_renamed.iloc[j][true_target]
            if pd.isna(actual):
                continue
            fc_col = f"{forecast_col_prefix}{h+1}"
            if fc_col not in forecasts_df.columns:
                continue
            fc = forecasts_df.iloc[i][fc_col]
            seasonality = df_meta.iloc[i]["Seasonality"] if "Seasonality" in df_meta.columns else "ALL_SEASON"
            per_horizon[h].append((float(actual), float(fc), seasonality))

    # Compute aggregate per horizon
    def _agg(triples):
        if not triples:
            return None
        a = np.array([t[0] for t in triples])
        f = np.array([t[1] for t in triples])
        mask = a > 0
        if mask.sum() == 0:
            return None
        total_a = a[mask].sum()
        total_err = np.abs(a[mask] - f[mask]).sum()
        return {
            "n": int(mask.sum()),
            "total_actual": float(total_a),
            "total_forecast": float(f[mask].sum()),
            "total_abs_err": float(total_err),
            "accuracy_pct": float((1 - total_err / total_a) * 100),
        }

    results = {
        "shifts_detected": {
            "total_rows": int(len(shifts)),
            "zero_shift": int((shifts == 0).sum()),
            "nonzero_shift": int((shifts != 0).sum()),
            "shift_distribution": shifts.value_counts().to_dict(),
        },
        "horizons": {},
    }
    for h in range(horizon):
        results["horizons"][f"M{h+1}"] = {
            "overall": _agg(per_horizon[h]),
            "by_seasonality": {
                s: _agg([t for t in per_horizon[h] if t[2] == s])
                for s in set(t[2] for t in per_horizon[h])
            },
        }
    return results


def print_validation_report(results: dict):
    """Pretty-print the dict returned by `validate_forecasts`."""
    s = results.get("shifts_detected", {})
    print("\n=== Data shift detection ===")
    print(f"  Total rows matched with validation file: {s.get('total_rows')}")
    print(f"  Rows with zero shift (labels correct):   {s.get('zero_shift')}")
    print(f"  Rows with non-zero shift:                {s.get('nonzero_shift')}")
    if s.get("shift_distribution"):
        print(f"  Shift distribution: {dict(sorted(s['shift_distribution'].items(), key=lambda x: -x[1])[:5])}")

    print("\n=== Validation accuracy ===")
    for horizon, res in results.get("horizons", {}).items():
        overall = res.get("overall")
        if overall is None:
            print(f"  {horizon}: no matched rows")
            continue
        print(f"\n  {horizon}: n={overall['n']:,}  accuracy={overall['accuracy_pct']:.2f}%  "
              f"actual_sum={overall['total_actual']:,.0f}  forecast_sum={overall['total_forecast']:,.0f}")
        for s_name, s_res in (res.get("by_seasonality") or {}).items():
            if s_res:
                print(f"      {s_name:<12} n={s_res['n']:>5}  acc={s_res['accuracy_pct']:>7.2f}%  "
                      f"actual={s_res['total_actual']:>12,.0f}")
