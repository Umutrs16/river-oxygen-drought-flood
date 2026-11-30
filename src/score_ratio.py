"""XGBoost control that predicts the saturation ratio and converts it back to concentration.

The comparison is the existing dissolved-oxygen XGBoost on the same 2022–2025
events. This script does not train a neural network and does not change the
matched oxygen contrast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

from models import (
    _event_window_metrics,
    _fit_xgb,
    _indices,
    _predict_xgb,
    _prepare_frame,
    _scale_matrices,
    _store_from_frame,
    _tree_matrix,
)
from score_event_baselines import _frame_from_index
from utils import PROCESSED, TABLES, load_config, read_json, setup_logging, write_json


def main() -> None:
    logger = setup_logging("ratio_xgb")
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
    x_train, y_train, *_rest, csat_train = _tree_matrix(store, train_idx)
    x_val, y_val, *_rest, csat_val = _tree_matrix(store, val_idx)
    x_test, y_test, *_rest, csat_test = _tree_matrix(store, test_idx)

    def ratio_target(x, y, csat):
        keep = np.isfinite(csat) & (csat > 0) & np.isfinite(y)
        return x[keep, :-1], y[keep] / csat[keep], keep

    x_train, y_train, _keep_train = ratio_target(x_train, y_train, csat_train)
    x_val, y_val, _keep_val = ratio_target(x_val, y_val, csat_val)
    x_test_ratio, _y_ratio, keep_test = ratio_target(x_test, y_test, csat_test)
    best_depth, best_val, best_model = None, np.inf, None
    for depth in (3, 4, 6):
        model, val_mae = _fit_xgb(x_train, y_train, x_val, y_val, depth, int(cfg["seed"]) + 17)
        logger.info("Ratio XGBoost depth %s validation MAE %.4f", depth, val_mae)
        if val_mae < best_val:
            best_depth, best_val, best_model = depth, val_mae, model
    ratio_hat = np.full(len(test_idx), np.nan)
    ratio_hat[keep_test] = _predict_xgb(best_model, xgb.DMatrix(x_test_ratio))
    concentration = ratio_hat * csat_test
    daily_mae = float(mean_absolute_error(y_test[keep_test], concentration[keep_test]))
    events = pd.read_parquet(PROCESSED / "events.parquet")
    events["station_id"] = events["station_id"].astype(str)
    events = events[pd.to_datetime(events["t0"]).dt.year.between(test_years[0], test_years[1])]
    daily = pd.read_parquet(PROCESSED / "model_daily.parquet", columns=["station_id", "date", "DO_ref"])
    daily["station_id"] = daily["station_id"].astype(str)
    daily["date"] = pd.to_datetime(daily["date"])
    metrics = _event_window_metrics(_frame_from_index(store, test_idx, concentration), events, daily)
    metrics["daily_mae"] = daily_mae
    metrics["depth"] = int(best_depth)
    metrics["validation_ratio_mae"] = float(best_val)
    path = TABLES / "event_baseline_comparison.json"
    payload = read_json(path) if path.exists() else {}
    payload["saturation_ratio_xgboost"] = metrics
    write_json(path, payload)
    logger.info("Ratio control B7 MAE %s daily MAE %s", metrics.get("b7_mae"), daily_mae)


if __name__ == "__main__":
    main()
