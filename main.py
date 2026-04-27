"""
Command-line runner for the demand forecasting system.

Usage:
  python main.py --input data/TEST_DATA.xlsx --output forecast_results.csv
  python main.py --input data/TEST_DATA.xlsx --validate data/Book2.xlsx
  python main.py --input data/TEST_DATA.xlsx --sample 100    # quick test
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from utils.data_loader import load_master_data
from utils.validator import detect_shifts_for_all_rows
from utils.realign import realign_history
from forecasting_engine import process_all_skus


def _fmt_eta(seconds: int) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    return f"{m}m {s}s"


def _cli_progress(i: int, total: int, eta: int):
    if i % 25 == 0 or i == total:
        pct = i / total * 100
        print(f"  [{i}/{total}] {pct:5.1f}% | ETA {_fmt_eta(eta)}", flush=True)


def _rename_forecast_columns(df: pd.DataFrame, last_hist_date: pd.Timestamp,
                              final_horizon: int) -> pd.DataFrame:
    """Rename Forecast_M1, M2, M3 to actual month names (e.g. Forecast_2026_03)."""
    for h in range(final_horizon):
        future_month = last_hist_date + pd.DateOffset(months=h + 1)
        label = future_month.strftime("%Y_%m")
        df = df.rename(columns={f"Forecast_M{h+1}": f"Forecast_{label}"})
    return df


def _realign_if_needed(df_meta, df_history, ref_path, apply_fix=False):
    """Detect per-row column shifts against a reference file.
    Reports summary only (realignment is advisory — the engine forecasts
    relative to whatever 'last month' is in the input)."""
    import datetime as dt
    try:
        ref_df = pd.read_excel(ref_path, sheet_name="FC Comb v2", header=1)
    except Exception:
        try:
            ref_df = pd.read_excel(ref_path, sheet_name=0, header=0)
        except Exception as e:
            print(f"  Could not read reference: {e}")
            return df_meta, df_history

    key_map = {"Apr Unique": "Code", "Unique Code": "Code", "Design Code": "Code",
               "Brand": "Brand",
               "Depot Code": "Depot", "Channel Name": "Channel"}
    shifts = detect_shifts_for_all_rows(
        df_history, df_meta.copy(), ref_df,
        key_cols=["Code", "Brand", "Depot", "Channel"],
        val_key_map=key_map,
    )
    non_null = shifts.dropna()
    if len(non_null) == 0:
        print(f"  Alignment diagnosis: no matching rows in reference.")
        return df_meta, df_history

    shift_dist = non_null.value_counts().to_dict()
    zero_shift = int((non_null == 0).sum())
    non_zero = int((non_null != 0).sum())
    print(f"  Alignment diagnosis:")
    print(f"    Matched in reference: {len(non_null):,}/{len(df_meta):,}")
    print(f"    Rows with shift = 0:  {zero_shift:,}")
    print(f"    Rows with shift ≠ 0:  {non_zero:,}")
    print(f"    Shift distribution:   "
          f"{dict(sorted(shift_dist.items(), key=lambda x: -x[1])[:5])}")

    if non_zero == 0:
        print(f"    → No misalignment detected.")
    elif not apply_fix:
        print(f"    → {non_zero:,} rows are misaligned against the reference.")
        print(f"    → Engine will still forecast correctly relative to each row's "
              f"own 'last month'. Validation results will account for shifts.")
    return df_meta, df_history


def run(input_path: str, output_path: str, validate_path: str | None = None,
        sample: int | None = None, sheet_name: str | int | None = 0,
        header_row: int = 1, realign: bool = False,
        reference_path: str | None = None,
        with_fallback: bool = True,
        growth_all_season: float = 0.10,
        growth_seasonal: float = 0.15):

    print(f"Loading {input_path} ...")
    t0 = time.time()
    df_meta, df_history = load_master_data(input_path, sheet_name=sheet_name,
                                            header_row=header_row)
    print(f"  Loaded {len(df_meta):,} SKUs x {len(df_history.columns)} months "
          f"in {time.time()-t0:.1f}s")
    print(f"  Date range: {df_history.columns.min().date()} .. "
          f"{df_history.columns.max().date()}")
    print(f"  Seasonality breakdown:")
    for s, n in df_meta["Seasonality"].value_counts().items():
        print(f"    {s}: {n:,}")

    # Optional column realignment (fixes mislabelled input by comparing to reference)
    if realign:
        ref_path = reference_path or validate_path
        if ref_path is None:
            print("  WARNING: --realign requested but no --reference or "
                  "--validate file given; skipping realignment.")
        else:
            print(f"\nRealigning column labels against {ref_path} ...")
            ref_df = pd.read_excel(ref_path, sheet_name="FC Comb v2", header=1)
            df_history_new, shifts, mode_used = realign_history(
                df_history, df_meta, ref_df,
                key_cols=["Code", "Brand", "Depot", "Channel"],
                mode="auto", verbose=True,
            )
            if mode_used != "off":
                df_history = df_history_new
                print(f"  New date range: "
                      f"{df_history.columns.min().strftime('%Y-%m')} .. "
                      f"{df_history.columns.max().strftime('%Y-%m')}")

    print(f"\nRunning forecast engine ...")
    t0 = time.time()
    if with_fallback:
        from forecasting_engine_extended import process_all_skus_with_fallback
        print(f"  Fallback enabled: growth_all_season={growth_all_season:.2%}, "
              f"growth_seasonal={growth_seasonal:.2%}")
        final_df = process_all_skus_with_fallback(
            df_meta, df_history,
            n_train=24, final_horizon=3,
            progress_callback=_cli_progress,
            max_rows=sample,
            growth_all_season=growth_all_season,
            growth_seasonal=growth_seasonal,
        )
    else:
        final_df = process_all_skus(
            df_meta, df_history,
            n_train=24, final_horizon=3,
            progress_callback=_cli_progress,
            max_rows=sample,
        )
    print(f"  Complete in {time.time()-t0:.1f}s")

    last_date = df_history.columns.max()
    final_df = _rename_forecast_columns(final_df, last_date, final_horizon=3)

    # Sales value (Enhancement 3) — no-op when `average_rate` not present
    try:
        from utils.sales_value import attach_sales_value
        before_cols = set(final_df.columns)
        final_df = attach_sales_value(final_df, df_meta=df_meta, horizon=3)
        added = [c for c in final_df.columns if c not in before_cols and c.startswith("Sales_Value_")]
        if added:
            print(f"  Sales value columns added: {', '.join(added)}")
    except Exception as e:
        print(f"  Sales value step skipped: {type(e).__name__}: {e}")

    # Best model breakdown
    print(f"\nBest model selection breakdown:")
    for m, n in final_df["Best_Model"].value_counts().items():
        print(f"  {m}: {n:,}")

    # Validate if requested
    if validate_path:
        _validate_against(final_df, df_meta, df_history, validate_path, last_date,
                          already_realigned=realign)

    # Save
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(out, index=False)
    print(f"\nSaved → {out.resolve()}")
    return final_df


def _validate_against(final_df: pd.DataFrame, df_meta: pd.DataFrame,
                      df_history: pd.DataFrame, validate_path: str,
                      last_hist_date: pd.Timestamp, already_realigned: bool = False):
    """Validate forecasts against a Book2-style actuals file.

    If `already_realigned` is True, the input data was already column-corrected
    via --realign, so no per-row shift detection is needed (forecasts map
    directly onto validation columns by calendar month).

    Otherwise uses the shift-aware validator in utils/validator.py to
    auto-detect per-row column-shifts between input and validation file."""
    from utils.validator import validate_forecasts, print_validation_report

    print(f"\nValidation against {validate_path} ...")
    try:
        val = pd.read_excel(validate_path, sheet_name="FC Comb v2", header=1)
    except Exception as e:
        print(f"  Could not load validation file: {e}")
        return

    # The validator expects forecasts with Forecast_M1/M2/M3 columns.
    # We've already renamed them to calendar-month form; rename back
    # temporarily for the validator call.
    rename_back = {}
    for h in range(3):
        fm = last_hist_date + pd.DateOffset(months=h + 1)
        col = f"Forecast_{fm.strftime('%Y_%m')}"
        if col in final_df.columns:
            rename_back[col] = f"Forecast_M{h+1}"
    fdf_for_val = final_df.rename(columns=rename_back)

    try:
        results = validate_forecasts(
            fdf_for_val, df_history, df_meta, val,
            key_cols=["Code", "Brand", "Depot", "Channel"],
            forecast_col_prefix="Forecast_M",
            horizon=3,
            auto_detect_shift=not already_realigned,
        )
        print_validation_report(results)
    except Exception as e:
        print(f"  Validation failed: {type(e).__name__}: {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to master data xlsx/csv")
    p.add_argument("--output", default="forecast_results.csv")
    p.add_argument("--validate", default=None,
                   help="Optional path to Book2-style xlsx with actuals")
    p.add_argument("--sample", type=int, default=None,
                   help="Process only the first N rows (for quick testing)")
    p.add_argument("--sheet", default=0)
    p.add_argument("--header-row", type=int, default=1)
    p.add_argument("--realign", action="store_true",
                   help="Detect and fix per-row month-column shifts using "
                        "a reference file (--reference or --validate).")
    p.add_argument("--reference", default=None,
                   help="Reference file for alignment check (defaults to --validate)")

    # Enhancement 1 + 2: short-history fallback with configurable growth
    fb = p.add_mutually_exclusive_group()
    fb.add_argument("--with-fallback", dest="with_fallback", action="store_true",
                    help="Enable rule-based fallback for rows with <30 months (DEFAULT).")
    fb.add_argument("--no-fallback", dest="with_fallback", action="store_false",
                    help="Disable fallback; short-history rows go through the main engine's Naive path.")
    p.set_defaults(with_fallback=True)
    p.add_argument("--growth-all-season", type=float, default=0.10,
                   help="Growth factor for non-seasonal fallback (default 0.10 = +10%%)")
    p.add_argument("--growth-seasonal", type=float, default=0.15,
                   help="Growth factor for seasonal fallback (default 0.15 = +15%%)")

    args = p.parse_args()
    run(args.input, args.output, args.validate, args.sample,
        sheet_name=args.sheet, header_row=args.header_row,
        realign=args.realign, reference_path=args.reference,
        with_fallback=args.with_fallback,
        growth_all_season=args.growth_all_season,
        growth_seasonal=args.growth_seasonal)


if __name__ == "__main__":
    sys.exit(main() or 0)
