"""Score tree and climatology baselines on the same complete test events.

The saved neural-network predictions are reused. Tree models are refit with the
locked split and the depth already chosen on the validation years. This does not
train a new network and does not change the primary matched contrast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from models import (
    _event_window_metrics,
    _fit_xgb,
    _indices,
    _predict_xgb,
    _prepare_frame,
    _scale_matrices,
    _seasonal_predict,
    _store_from_frame,
    _tree_matrix,
)
from utils import PROCESSED, TABLES, load_config, setup_logging, write_json


def _frame_from_index(store, indices, yhat) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": [station for station, _pos in indices],
            "date": [pd.Timestamp(store[station]["date"][pos]) for station, pos in indices],
            "y_mean": [float(store[station]["y_mean"][pos]) for station, pos in indices],
            "yhat": np.asarray(yhat, dtype=float),
        }
    )


def _common_events(predictions: dict[str, pd.DataFrame], events: pd.DataFrame, daily: pd.DataFrame) -> dict:
    scored = {}
    for name, pred in predictions.items():
        metrics = _event_window_metrics(pred, events, daily)
        scored[name] = metrics
    return scored


def run_scores() -> dict:
    logger = setup_logging("event_baselines")
    cfg = load_config()
    frame = _prepare_frame(cfg)
    train_years = tuple(cfg["models"]["train_years"])
    val_years = tuple(cfg["models"]["val_years"])
    test_years = tuple(cfg["models"]["test_years"])
    stations = set(frame.loc[frame["DO_mean"].notna(), "station_id"].astype(str))
    base = frame[frame["station_id"].isin(stations)].copy()
    train_mask = base["year"].between(train_years[0], train_years[1]) & base["DO_mean"].notna() & base["Csat"].notna()
    scaled, _stats = _scale_matrices(base.loc[train_mask], base)
    store = _store_from_frame(scaled)
    folds = {1, 2, 3, 4, 5}
    train_idx = _indices(store, train_years, folds)
    val_idx = _indices(store, val_years, folds)
    test_idx = _indices(store, test_years, folds)
    logger.info("Rows train %s val %s test %s", len(train_idx), len(val_idx), len(test_idx))
    _y, seasonal, solubility, _stations = _seasonal_predict(train_idx, test_idx, store, by_site=True)
    x_train, y_train, *_ = _tree_matrix(store, train_idx)
    x_val, y_val, *_ = _tree_matrix(store, val_idx)
    x_test, y_test, *_ = _tree_matrix(store, test_idx)
    best_depth, best_val, best_model = None, np.inf, None
    for depth in (3, 4, 6):
        model, val_mae = _fit_xgb(x_train, y_train, x_val, y_val, depth, int(cfg["seed"]))
        logger.info("XGBoost depth %s validation MAE %.4f", depth, val_mae)
        if val_mae < best_val:
            best_depth, best_val, best_model = depth, val_mae, model
    xgb_pred = _predict_xgb(best_model, xgb.DMatrix(x_test))
    forest = RandomForestRegressor(n_estimators=200, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=int(cfg["seed"]))
    forest.fit(x_train, y_train)
    rf_pred = forest.predict(x_test)
    predictions = {
        "site_doy_median": _frame_from_index(store, test_idx, seasonal),
        "solubility_climatology": _frame_from_index(store, test_idx, solubility),
        "xgboost": _frame_from_index(store, test_idx, xgb_pred),
        "random_forest": _frame_from_index(store, test_idx, rf_pred),
    }
    saved = pd.read_parquet(PROCESSED / "temporal_predictions.parquet")
    saved["station_id"] = saved["station_id"].astype(str)
    saved["date"] = pd.to_datetime(saved["date"])
    predictions["eos_net"] = saved[["station_id", "date", "y_mean", "yhat"]].copy()
    events = pd.read_parquet(PROCESSED / "events.parquet")
    events["station_id"] = events["station_id"].astype(str)
    events = events[pd.to_datetime(events["t0"]).dt.year.between(test_years[0], test_years[1])]
    daily = pd.read_parquet(PROCESSED / "model_daily.parquet", columns=["station_id", "date", "DO_ref"])
    daily["station_id"] = daily["station_id"].astype(str)
    daily["date"] = pd.to_datetime(daily["date"])
    comparison = _common_events(predictions, events, daily)
    comparison["xgboost_depth"] = int(best_depth)
    comparison["xgboost_val_mae"] = float(best_val)
    comparison["note"] = "Event-window scores use each model's own complete 7-day predictions in 2022-2025. Daily MAE is not recomputed here."
    write_json(TABLES / "event_baseline_comparison.json", comparison)
    logger.info("Event baseline comparison written")
    return comparison


if __name__ == "__main__":
    run_scores()
