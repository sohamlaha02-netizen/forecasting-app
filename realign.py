"""
Data realignment.

When an input file has column labels offset from the true calendar
(diagnosed by `detect_shifts_for_all_rows`), realignment corrects the
labels per-row BEFORE forecasting. This way the engine's forecasts
target the true future months — not whatever happens to follow the
mislabelled last column.

Two strategies are supported:

1) `realign_rowwise` — each row gets its own shifted set of labels.
   Needed when different rows have different shifts. The forecast
   horizon from each row starts at its true last-observation month + 1.
   Returns a dict mapping row_idx -> pd.DatetimeIndex.

2) `realign_global` — if ≥ 95% of rows share the same shift, re-index
   df_history uniformly. This is simpler and faster downstream.

The engine itself doesn't need to know about realignment — it only sees
a Series with a DatetimeIndex. Realignment is done at the loader/
pre-engine stage; the engine then forecasts the correct months.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .validator import detect_shifts_for_all_rows


def realign_history(
    df_history: pd.DataFrame,
    df_meta: pd.DataFrame,
    validation_df: pd.DataFrame,
    key_cols: list[str] = ("Code", "Brand", "Depot", "Channel"),
    val_key_map: dict | None = None,
    mode: str = "auto",
    uniformity_threshold: float = 0.999,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.Series, str]:
    """Realign monthly columns against a trusted reference file.

    Parameters
    ----------
    mode : {'auto', 'global', 'rowwise', 'off'}
        - 'auto'    — pick 'global' if shifts are uniform enough, else
                      'rowwise'. Recommended.
        - 'global'  — apply a single shift to every row (fastest).
        - 'rowwise' — apply each row's detected shift independently.
        - 'off'     — do nothing; return input unchanged.
    uniformity_threshold : float
        If ≥ this fraction of rows share the same shift, use 'global'.

    Returns
    -------
    df_realigned : pd.DataFrame
        History with true-calendar column labels. Row order preserved.
    shifts : pd.Series
        The detected shift per row (positive = labels were ahead of truth).
    mode_used : str
        Which strategy was actually applied ('global' / 'rowwise' / 'off').
    """
    key_cols = list(key_cols)
    # FIX BUG 2: "Design Code" added for HCD files (same fix as validator.py).
    val_key_map = val_key_map or {
        "Apr Unique": "Code", "Unique Code": "Code", "Design Code": "Code",
        "Brand Name": "Brand", "Brand": "Brand",
        "Depot Code": "Depot", "Depot": "Depot",
        "Channel Name": "Channel", "Sales Channel": "Channel",
    }

    if mode == "off":
        return df_history.copy(), pd.Series([0] * len(df_meta), index=df_meta.index), "off"

    shifts = detect_shifts_for_all_rows(df_history, df_meta, validation_df,
                                        key_cols, val_key_map)
    non_null = shifts.dropna()

    if len(non_null) == 0:
        if verbose:
            print("  [realign] No rows matched validation file; returning input unchanged.")
        return df_history.copy(), shifts.fillna(0).astype(int), "off"

    mode_counts = non_null.value_counts()
    top_shift = int(mode_counts.index[0])
    top_share = mode_counts.iloc[0] / len(non_null)

    if verbose:
        print(f"  [realign] {len(non_null)}/{len(df_meta)} rows matched reference")
        print(f"  [realign] Shift distribution: "
              f"{dict(sorted(mode_counts.items(), key=lambda x: -x[1])[:5])}")
        print(f"  [realign] Dominant shift: {top_shift} months "
              f"({top_share*100:.1f}% of matched rows)")

    if mode == "auto":
        # Use 'global' ONLY if essentially all matched rows share the same shift.
        # If some rows are already correct (shift=0) and others aren't, we must
        # use row-wise — applying a global shift would break the correct rows.
        mode = "global" if top_share >= uniformity_threshold else "rowwise"
    if verbose:
        print(f"  [realign] Applied strategy: {mode}")

    if mode == "global":
        return _realign_global(df_history, top_shift, verbose), shifts.fillna(0).astype(int), "global"
    else:
        return _realign_rowwise(df_history, shifts, verbose), shifts.fillna(0).astype(int), "rowwise"


def _realign_global(df_history: pd.DataFrame, shift: int, verbose: bool) -> pd.DataFrame:
    """Apply the same month-shift to every column. Because all rows share
    the same shift, we can just rename columns."""
    if shift == 0:
        return df_history.copy()
    new_cols = {c: (pd.Timestamp(c) - pd.DateOffset(months=shift)) for c in df_history.columns
                if isinstance(c, (pd.Timestamp,)) or hasattr(c, "year")}
    out = df_history.rename(columns=new_cols)
    # Sort columns chronologically
    out = out[sorted(out.columns)]
    if verbose:
        old_last = max(df_history.columns)
        new_last = max(out.columns)
        print(f"  [realign] Columns shifted: last month {old_last.strftime('%Y-%m')} "
              f"→ {new_last.strftime('%Y-%m')}")
    return out


def _realign_rowwise(df_history: pd.DataFrame, shifts: pd.Series,
                     verbose: bool) -> pd.DataFrame:
    """When shifts vary per row, each row's values live on a different
    true calendar. We can't fit them all into a single set of columns
    without padding — rows with different shifts cover different months.

    Strategy: build a canonical calendar that is the UNION of every row's
    true months. For each row, place its values into the canonical
    columns at their true calendar positions; cells for months that row
    doesn't cover stay NaN.

    Downstream the engine uses `row_as_series` which drops NaN; so each
    row effectively gets its correct history with its correct labels.
    """
    shifts_int = shifts.fillna(0).astype(int)

    # Build the union of all true calendar months across all rows
    orig_cols = sorted([c for c in df_history.columns if isinstance(c, pd.Timestamp)])
    true_month_set = set()
    for i, row_idx in enumerate(df_history.index):
        s = int(shifts_int.iloc[i])
        for c in orig_cols:
            true_month_set.add(pd.Timestamp(c) - pd.DateOffset(months=s))
    canonical_cols = pd.DatetimeIndex(sorted(true_month_set))

    out = pd.DataFrame(
        np.nan,
        index=df_history.index,
        columns=canonical_cols,
        dtype=float,
    )

    # Place each row's values at their TRUE dates
    for i, row_idx in enumerate(df_history.index):
        s = int(shifts_int.iloc[i])
        for c in orig_cols:
            true_date = pd.Timestamp(c) - pd.DateOffset(months=s)
            val = df_history.at[row_idx, c]
            out.at[row_idx, true_date] = val

    if verbose:
        n_unique = len(shifts_int.unique())
        coverage = out.notna().sum(axis=1)
        print(f"  [realign] Row-wise realignment across {n_unique} distinct shift values")
        print(f"  [realign] Canonical calendar: "
              f"{canonical_cols[0].strftime('%Y-%m')} .. "
              f"{canonical_cols[-1].strftime('%Y-%m')} "
              f"({len(canonical_cols)} months)")
        print(f"  [realign] Per-row coverage: min={coverage.min()}, "
              f"median={int(coverage.median())}, max={coverage.max()} months")

    return out
