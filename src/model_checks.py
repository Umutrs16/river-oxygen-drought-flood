"""Checks on the retrospective oxygen models. No network is trained.

1. XGBoost is refit with the antecedent-memory inputs removed from the
   training, validation, and test matrices, at the depth chosen on the
   validation years. This is a refit, not masking after training.
2. Event-window errors of the event-aware network and XGBoost are paired on
   the same complete test events, with a station-cluster interval.
3. Probability baselines for a daily mean below 5 mg/L are scored on the test
   rows saved for the event-aware network: a station and season frequency
   from the training years and an XGBoost classifier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss

from models import _event_window_metrics, _fit_xgb, _indices, _predict_xgb, _prepare_frame, _scale_matrices, _store_from_frame, _tree_matrix
from utils import PROCESSED, TABLES, load_config, setup_logging, write_json

MEMORY_COLUMNS = (6, 7, 10, 11, 13, 14)
LOW_DO = 5.0
SEASON_HALF_WIDTH = 15
MIN_CLIMATOLOGY_DAYS = 10
THRESHOLD = 0.5


def _events_table(pred: pd.DataFrame, events: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    lookup = pred.set_index(["station_id", "date"])
    ref = daily.set_index(["station_id", "date"])["DO_ref"]
    rows = []
    use = events[events["event_type"].isin(["DtF", "control"])].copy()
    use["t0"] = pd.to_datetime(use["t0"])
    for row in use.itertuples(index=False):
        obs, hat, refs = [], [], []
        for lag in range(7):
            key = (str(row.station_id), pd.Timestamp(row.t0) + pd.Timedelta(days=lag))
            if key not in lookup.index or key not in ref.index or pd.isna(ref.loc[key]):
                break
            rec = lookup.loc[key]
            if isinstance(rec, pd.DataFrame):
                rec = rec.iloc[0]
            if not np.isfinite(rec["y_mean"]) or not np.isfinite(rec["yhat"]):
                break
            value = ref.loc[key]
            obs.append(float(rec["y_mean"]))
            hat.append(float(rec["yhat"]))
            refs.append(float(value.iloc[0] if isinstance(value, pd.Series) else value))
        if len(obs) < 7:
            continue
        b7_obs = float(np.maximum(0, np.asarray(refs) - np.asarray(obs)).sum())
        b7_hat = float(np.maximum(0, np.asarray(refs) - np.asarray(hat)).sum())
        rows.append({
            "station_id": str(row.station_id),
            "event_id": str(row.event_id),
            "event_type": row.event_type,
            "b7_abs": abs(b7_obs - b7_hat),
            "min_abs": abs(min(obs) - min(hat)),
        })
    return pd.DataFrame(rows)


def _paired(merged: pd.DataFrame, column: str, n_boot: int, seed: int) -> dict:
    diff = merged[f"{column}_eos"] - merged[f"{column}_xgb"]
    frame = pd.DataFrame({"station_id": merged["station_id"], "diff": diff})
    sums = frame.groupby("station_id")["diff"].sum()
    counts = frame.groupby("station_id")["diff"].count()
    sites = sums.index.to_numpy()
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        chosen = rng.choice(sites, size=len(sites), replace=True)
        draws[i] = float(sums.loc[chosen].sum() / counts.loc[chosen].sum())
    return {
        "estimate": float(diff.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_events": int(len(frame)),
        "n_stations": int(len(sites)),
        "interval": "station-cluster bootstrap",
    }


def _climatology(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Share of training days below 5 mg/L within 15 calendar days, by station."""
    days = np.arange(1, 367)
    distance = np.abs(days[:, None] - days[None, :])
    near = np.minimum(distance, 366 - distance) <= SEASON_HALF_WIDTH

    def table(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        low = np.bincount(frame["doy"], weights=frame["low"], minlength=367)[1:]
        total = np.bincount(frame["doy"], minlength=367)[1:].astype(float)
        return near @ low, near @ total

    pooled_low, pooled_total = table(train)
    pooled = np.divide(pooled_low, pooled_total, out=np.zeros_like(pooled_low), where=pooled_total > 0)
    out = np.empty(len(test))
    tables = {station: table(group) for station, group in train.groupby("station_id")}
    for i, (station, doy) in enumerate(zip(test["station_id"], test["doy"], strict=True)):
        low, total = tables.get(station, (None, None))
        if low is not None and total[doy - 1] >= MIN_CLIMATOLOGY_DAYS:
            out[i] = low[doy - 1] / total[doy - 1]
        else:
            out[i] = pooled[doy - 1]
    return out


def _fit_classifier(x_train, y_train, x_val, y_val, depth: int, seed: int):
    booster = xgb.train(
        {
            "max_depth": int(depth),
            "eta": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "seed": int(seed),
        },
        xgb.DMatrix(x_train, label=y_train),
        num_boost_round=400,
        evals=[(xgb.DMatrix(x_val, label=y_val), "val")],
        early_stopping_rounds=30,
        verbose_eval=False,
    )
    return booster


def _probability_metrics(labels: np.ndarray, probability: np.ndarray, reference_brier: float | None) -> dict:
    probability = np.clip(probability, 0, 1)
    flagged = probability >= THRESHOLD
    positives = labels == 1
    bins = np.minimum((probability * 10).astype(int), 9)
    ece = 0.0
    for b in range(10):
        part = bins == b
        if part.any():
            ece += part.mean() * abs(probability[part].mean() - labels[part].mean())
    brier = float(brier_score_loss(labels, probability))
    return {
        "pr_auc": float(average_precision_score(labels, probability)),
        "brier": brier,
        "brier_skill_vs_climatology": None if reference_brier is None else float(1 - brier / reference_brier),
        "recall_at_0_5": float((flagged & positives).sum() / positives.sum()),
        "precision_at_0_5": float((flagged & positives).sum() / flagged.sum()) if flagged.any() else None,
        "mean_probability": float(probability.mean()),
        "expected_calibration_error": float(ece),
    }


def _reliability(labels: np.ndarray, probabilities: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, probability in probabilities.items():
        probability = np.clip(probability, 0, 1)
        bins = np.minimum((probability * 10).astype(int), 9)
        for b in range(10):
            part = bins == b
            if part.sum() >= 20:
                rows.append({
                    "model": name,
                    "bin": b,
                    "mean_probability": float(probability[part].mean()),
                    "observed_frequency": float(labels[part].mean()),
                    "n": int(part.sum()),
                })
    return pd.DataFrame(rows)


def main() -> None:
    logger = setup_logging("model_checks")
    cfg = load_config()
    seed = int(cfg["seed"])
    n_boot = int(cfg["bootstrap"]["n_site"])
    frame = _prepare_frame(cfg)
    train_years = tuple(cfg["models"]["train_years"])
    val_years = tuple(cfg["models"]["val_years"])
    test_years = tuple(cfg["models"]["test_years"])
    stations = set(frame.loc[frame["DO_mean"].notna(), "station_id"].astype(str))
    base = frame[frame["station_id"].isin(stations)].copy()
    train_mask = base["year"].between(train_years[0], train_years[1]) & base["DO_mean"].notna() & base["Csat"].notna()
    scaled, _ = _scale_matrices(base.loc[train_mask], base)
    store = _store_from_frame(scaled)
    folds = {1, 2, 3, 4, 5}
    train_idx = _indices(store, train_years, folds)
    val_idx = _indices(store, val_years, folds)
    test_idx = _indices(store, test_years, folds)
    x_train, y_train, stations_train, *_ = _tree_matrix(store, train_idx)
    x_val, y_val, *_ = _tree_matrix(store, val_idx)
    x_test, y_test, stations_test, *_ = _tree_matrix(store, test_idx)
    depth = 6

    logger.info("Memory refit")
    full_model, full_val = _fit_xgb(x_train, y_train, x_val, y_val, depth, seed)
    reduced = [x_train.copy(), x_val.copy(), x_test.copy()]
    for matrix in reduced:
        matrix[:, list(MEMORY_COLUMNS)] = 0
    reduced_model, reduced_val = _fit_xgb(reduced[0], y_train, reduced[1], y_val, depth, seed)
    full_hat = _predict_xgb(full_model, xgb.DMatrix(x_test))
    reduced_hat = _predict_xgb(reduced_model, xgb.DMatrix(reduced[2]))
    dates = [pd.Timestamp(store[station]["date"][pos]) for station, pos in test_idx]
    full_frame = pd.DataFrame({"station_id": stations_test, "date": dates, "y_mean": y_test, "yhat": full_hat})
    reduced_frame = full_frame.assign(yhat=reduced_hat)

    events = pd.read_parquet(PROCESSED / "events.parquet")
    events = events[pd.to_datetime(events["t0"]).dt.year.between(test_years[0], test_years[1])]
    daily = pd.read_parquet(PROCESSED / "model_daily.parquet", columns=["station_id", "date", "DO_ref"])
    daily["station_id"] = daily["station_id"].astype(str)
    daily["date"] = pd.to_datetime(daily["date"])
    saved = pd.read_parquet(PROCESSED / "temporal_predictions.parquet")
    saved["station_id"] = saved["station_id"].astype(str)
    saved["date"] = pd.to_datetime(saved["date"])

    logger.info("Paired event errors")
    xgb_events = _events_table(full_frame, events, daily)
    eos_events = _events_table(saved[["station_id", "date", "y_mean", "yhat"]], events, daily)
    merged = xgb_events.merge(eos_events, on=["station_id", "event_id", "event_type"], suffixes=("_xgb", "_eos"))
    paired = {
        "b7_all": _paired(merged, "b7_abs", n_boot, seed + 19),
        "b7_dtf": _paired(merged[merged["event_type"].eq("DtF")], "b7_abs", n_boot, seed + 21),
        "minimum": _paired(merged, "min_abs", n_boot, seed + 17),
    }

    logger.info("Probability baselines")
    labels_train = (y_train < LOW_DO).astype(int)
    labels_val = (y_val < LOW_DO).astype(int)
    classifier = _fit_classifier(x_train, labels_train, x_val, labels_val, depth, seed)
    xgb_probability = _predict_xgb(classifier, xgb.DMatrix(x_test))
    tree_rows = pd.DataFrame({"station_id": stations_test, "date": dates, "p_xgb": xgb_probability})
    train_dates = pd.to_datetime([store[station]["date"][pos] for station, pos in train_idx])
    train_rows = pd.DataFrame({"station_id": stations_train, "doy": np.asarray(train_dates.dayofyear), "low": labels_train})
    scored = saved[["station_id", "date", "y_mean", "risk"]].merge(tree_rows, on=["station_id", "date"], how="inner")
    scored["doy"] = np.clip(scored["date"].dt.dayofyear, 1, 366)
    scored["p_clim"] = _climatology(train_rows, scored)
    labels = (scored["y_mean"].to_numpy() < LOW_DO).astype(int)
    clim_brier = float(brier_score_loss(labels, scored["p_clim"].clip(0, 1)))
    probabilities = {
        "climatology": scored["p_clim"].to_numpy(),
        "xgboost_classifier": scored["p_xgb"].to_numpy(),
        "eos_net": scored["risk"].to_numpy(),
    }
    classification = {
        "n_rows": int(len(scored)),
        "n_stations": int(scored["station_id"].nunique()),
        "test_prevalence": float(labels.mean()),
        "train_prevalence": float(labels_train.mean()),
        "threshold": THRESHOLD,
        "climatology_rule": f"share of training-year days below 5 mg/L within {SEASON_HALF_WIDTH} calendar days at the station; pooled across stations where fewer than {MIN_CLIMATOLOGY_DAYS} training days were available",
        "models": {
            name: _probability_metrics(labels, probability, None if name == "climatology" else clim_brier)
            for name, probability in probabilities.items()
        },
    }
    _reliability(labels, probabilities).to_csv(TABLES / "probability_reliability.csv", index=False)

    payload = {
        "ablation": {
            "method": "XGBoost refit with the memory inputs removed from training, validation, and test matrices",
            "removed_columns": "low-flow fraction, days since low flow, and 7- and 30-day discharge means, in both the dynamic and event blocks",
            "depth": depth,
            "full_validation_mae": float(full_val),
            "reduced_validation_mae": float(reduced_val),
            "full_test_mae": float(np.mean(np.abs(full_hat - y_test))),
            "reduced_test_mae": float(np.mean(np.abs(reduced_hat - y_test))),
            "full_event": _event_window_metrics(full_frame, events, daily),
            "reduced_event": _event_window_metrics(reduced_frame, events, daily),
        },
        "paired_event_errors": paired,
        "classification": classification,
    }
    write_json(TABLES / "model_checks.json", payload)
    logger.info("Model checks written: %s", {k: round(v["estimate"], 4) for k, v in paired.items()})


if __name__ == "__main__":
    main()
