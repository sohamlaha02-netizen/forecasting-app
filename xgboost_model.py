"""XGBoost regressor with lag, rolling, and seasonality features.
Non-seasonal SKUs only — All-Season models."""

import warnings

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from preprocessing import ensure_monthly_frequency, clean_non_seasonal, build_ml_features
from utils.postprocess import apply_non_seasonal_caps, apply_yoy_blend, final_safeguard

from .base import safe_last_value_forecast, has_enough_data

warnings.filterwarnings("ignore")


def _recursive_forecast(model, feat_row_template: dict, ts: pd.Series,
                        feature_order: list, horizon: int) -> np.ndarray:
    """Feed predictions back as lag1 for next-step prediction."""
    history = list(ts.values)
    last_t = len(ts) - 1
    last_month = ts.index[-1].month
    fc = []
    for i in range(1, horizon + 1):
        t_new = last_t + i
        m_new = ((last_month - 1 + i) % 12) + 1
        feat = {
            "t": t_new,
            "month_sin": np.sin(2 * np.pi * m_new / 12),
            "month_cos": np.cos(2 * np.pi * m_new / 12),
            "lag1": history[-1],
            "lag2": history[-2] if len(history) >= 2 else history[-1],
            "lag3": history[-3] if len(history) >= 3 else history[-1],
            "lag6": history[-6] if len(history) >= 6 else history[-1],
            "lag12": history[-12] if len(history) >= 12 else history[-1],
            "roll3_mean": float(np.mean(history[-3:])),
            "roll6_mean": float(np.mean(history[-6:])),
            "roll12_mean": float(np.mean(history[-12:])) if len(history) >= 12
                             else float(np.mean(history)),
            "trend_6": float(np.mean(history[-6:]) - np.mean(history[-12:-6]))
                        if len(history) >= 12 else 0.0,
        }
        X = np.array([[feat[k] for k in feature_order]])
        pred = float(model.predict(X)[0])
        pred = max(pred, 0.0)
        fc.append(pred)
        history.append(pred)
    return np.array(fc, dtype=float)


def forecast(ts_raw: pd.Series, horizon: int = 3, seasonality: str = "ALL_SEASON") -> np.ndarray:
    ts = ensure_monthly_frequency(ts_raw.copy())
    if not has_enough_data(ts, 18):  # needs lag12 + enough training rows
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    ts = clean_non_seasonal(ts)

    try:
        feats = build_ml_features(ts).dropna()
        if len(feats) < 6:
            return final_safeguard(safe_last_value_forecast(ts, horizon))

        feature_cols = [c for c in feats.columns if c != "y"]
        X_train = feats[feature_cols].values
        y_train = feats["y"].values

        model = XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            verbosity=0,
            n_jobs=1,
        )
        model.fit(X_train, y_train)

        fc = _recursive_forecast(model, {}, ts, feature_cols, horizon)
    except Exception:
        return final_safeguard(safe_last_value_forecast(ts, horizon))

    fc = apply_non_seasonal_caps(fc, ts)
    fc = apply_yoy_blend(fc, ts, yoy_weight=0.90)
    return final_safeguard(fc)
