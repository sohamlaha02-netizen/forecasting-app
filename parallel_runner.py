"""
Parallel wrapper for the forecasting engine.

Splits SKUs across worker processes; preserves row order in the result.
"""

from __future__ import annotations

import multiprocessing as mp
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _worker(args):
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from forecasting_engine import process_all_skus

    chunk_id, chunk_meta, chunk_hist, n_train, final_horizon = args
    result = process_all_skus(
        chunk_meta.reset_index(drop=True),
        chunk_hist.reset_index(drop=True),
        n_train=n_train,
        final_horizon=final_horizon,
        progress_callback=None,
    )
    return chunk_id, result


def process_parallel(df_meta: pd.DataFrame, df_history: pd.DataFrame,
                     n_train: int = 24, final_horizon: int = 3,
                     n_workers: int | None = None,
                     chunk_size: int | None = None,
                     progress_callback=None) -> pd.DataFrame:
    if n_workers is None:
        n_workers = max(1, mp.cpu_count() - 1)

    n_total = len(df_meta)
    if chunk_size is None:
        chunk_size = max(1, n_total // (n_workers * 4))

    tasks = []
    cid = 0
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        tasks.append((cid, df_meta.iloc[start:end].copy(),
                      df_history.iloc[start:end].copy(),
                      n_train, final_horizon))
        cid += 1

    t0 = time.time()
    results_by_id = {}
    with mp.Pool(n_workers) as pool:
        done = 0
        for chunk_id, chunk_result in pool.imap_unordered(_worker, tasks):
            results_by_id[chunk_id] = chunk_result
            done += len(chunk_result)
            if progress_callback:
                elapsed = time.time() - t0
                eta = int((n_total - done) * (elapsed / max(done, 1)))
                progress_callback(done, n_total, eta)

    return pd.concat([results_by_id[k] for k in sorted(results_by_id)],
                     ignore_index=True)
