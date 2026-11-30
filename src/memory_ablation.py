"""One XGBoost refit with antecedent-memory columns removed.

Uses the depth already chosen on the validation years. It does not train a
network and does not change the matched oxygen contrast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from models import _event_window_metrics, _fit_xgb, _indices, _predict_xgb, _prepare_frame, _scale_matrices, _store_from_frame, _tree_matrix
from utils import PROCESSED, TABLES, load_config, setup_logging, write_json


MEMORY_COLUMNS = (6, 7, 10, 11, 13, 14)


def _events_table(pred: pd.DataFrame, events: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    lookup = pred.set_index(["station_id", "date"])
    ref = daily.set_index(["station_id", "date"])["DO_ref"]
    rows = []
    use = events[events["event_type"].isin(["DtF", "control"])].copy()
    use["t0"] = pd.to_datetime(use["t0"])
    for row in use.itertuples(index=False):
        obs, hat = [], []
        ok = True
        for lag in range(7):
            key = (str(row.station_id), pd.Timestamp(row.t0) + pd.Timedelta(days=lag))
            if key not in lookup.index or key not in ref.index or pd.isna(ref.loc[key]):
                ok = False
                break
            rec = lookup.loc[key]
            if isinstance(rec, pd.DataFrame):
                rec = rec.iloc[0]
            if not np.isfinite(rec["y_mean"]) or not np.isfinite(rec["yhat"]):
                ok = False
                break
            obs.append(float(rec["y_mean"]))
            hat.append(float(rec["yhat"]))
        if not ok:
            continue
        rows.append({"station_id": str(row.station_id), "event_id": str(row.event_id), "min_abs": abs(min(obs) - min(hat))})
    return pd.DataFrame(rows)


def main() -> None:
    logger = setup_logging("memory_ablation")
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
    x_train, y_train, *_ = _tree_matrix(store, train_idx)
    x_val, y_val, *_ = _tree_matrix(store, val_idx)
    x_test, y_test, stations_test, *_ = _tree_matrix(store, test_idx)
    depth = 6
    full_model, full_val = _fit_xgb(x_train, y_train, x_val, y_val, depth, int(cfg["seed"]))
    reduced_train = x_train.copy()
    reduced_val = x_val.copy()
    reduced_test = x_test.copy()
    for column in MEMORY_COLUMNS:
        reduced_train[:, column] = 0
        reduced_val[:, column] = 0
        reduced_test[:, column] = 0
    reduced_model, reduced_val = _fit_xgb(reduced_train, y_train, reduced_val, y_val, depth, int(cfg["seed"]))
    full_hat = _predict_xgb(full_model, xgb.DMatrix(x_test))
    reduced_hat = _predict_xgb(reduced_model, xgb.DMatrix(reduced_test))
    dates = [pd.Timestamp(store[station]["date"][pos]) for station, pos in test_idx]
    full_frame = pd.DataFrame({"station_id": stations_test, "date": dates, "y_mean": y_test, "yhat": full_hat})
    reduced_frame = full_frame.copy()
    reduced_frame["yhat"] = reduced_hat
    events = pd.read_parquet(PROCESSED / "events.parquet")
    events = events[pd.to_datetime(events["t0"]).dt.year.between(test_years[0], test_years[1])]
    daily = pd.read_parquet(PROCESSED / "model_daily.parquet", columns=["station_id", "date", "DO_ref"])
    daily["station_id"] = daily["station_id"].astype(str)
    daily["date"] = pd.to_datetime(daily["date"])
    full_events = _events_table(full_frame, events, daily)
    reduced_events = _events_table(reduced_frame, events, daily)
    saved = pd.read_parquet(PROCESSED / "temporal_predictions.parquet")
    saved["station_id"] = saved["station_id"].astype(str)
    saved["date"] = pd.to_datetime(saved["date"])
    eos_events = _events_table(saved.rename(columns={"yhat": "yhat"})[["station_id", "date", "y_mean", "yhat"]], events, daily)
    merged = full_events.merge(eos_events, on=["station_id", "event_id"], suffixes=("_xgb", "_eos"))
    merged["gap"] = merged["min_abs_eos"] - merged["min_abs_xgb"]
    sites = merged["station_id"].drop_duplicates().to_numpy()
    sums = merged.groupby("station_id")["gap"].sum()
    counts = merged.groupby("station_id")["gap"].count()
    rng = np.random.default_rng(int(cfg["seed"]) + 17)
    draws = np.empty(int(cfg["bootstrap"]["n_site"]))
    for i in range(len(draws)):
        chosen = rng.choice(sites, size=len(sites), replace=True)
        draws[i] = float(sums.loc[chosen].sum() / counts.loc[chosen].sum())
    payload = {
        "depth": depth,
        "full_validation_mae": float(full_val),
        "reduced_validation_mae": float(reduced_val),
        "full_test_mae": float(np.mean(np.abs(full_hat - y_test))),
        "reduced_test_mae": float(np.mean(np.abs(reduced_hat - y_test))),
        "full_event": _event_window_metrics(full_frame, events, daily),
        "reduced_event": _event_window_metrics(reduced_frame, events, daily),
        "removed_columns": "low-flow fraction, days since low flow, and 7- and 30-day discharge means, in both the dynamic and event blocks",
        "minimum_error_eos_minus_xgboost": {
            "estimate": float(merged["gap"].mean()),
            "ci_low": float(np.quantile(draws, 0.025)),
            "ci_high": float(np.quantile(draws, 0.975)),
            "n_events": int(len(merged)),
            "n_sites": int(len(sites)),
        },
    }
    write_json(TABLES / "memory_ablation.json", payload)
    logger.info("Memory ablation written %s", payload["minimum_error_eos_minus_xgboost"])


if __name__ == "__main__":
    main()
