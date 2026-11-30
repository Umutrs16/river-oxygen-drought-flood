"""Baselines and the event-aware oxygen model.

The retrospective model may use same-day discharge and water temperature.
It does not use future weather, future discharge, or dissolved oxygen as an input.
Scalers, early stopping, and the small XGBoost depth grid are fit on training
or validation rows only.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, Dataset
import xgboost as xgb

from events import _doy_365
from utils import MODELS, PROCESSED, TABLES, load_config, setup_logging, write_json

DYN_COLS = ["q_log", "prcp", "tmean", "srad_mj", "vp", "swe", "low_frac", "since_frac", "is_high", "climate_missing"]
EVENT_COLS = ["low_frac", "since_frac", "is_high", "q_mean_7", "q_mean_30", "prcp_sum_7"]
STATIC_COLS = ["log_area", "crop_frac", "imperv_frac", "pasture_frac", "developed_frac", "lat", "lon", "land_missing"]


class MaskedWindowDataset(Dataset):
    """Zero a discharge slice on a copied window so overlapping samples stay independent."""

    def __init__(self, store: dict, indices: list[tuple[str, int]], column_slice: slice):
        self.base = WindowDataset(store, indices)
        self.column_slice = column_slice

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, item: int):
        row = self.base[item]
        dynamic = row["dyn"].clone()
        dynamic[self.column_slice, 0] = 0
        row["dyn"] = dynamic
        return row


class WindowDataset(Dataset):
    def __init__(self, store: dict, indices: list[tuple[str, int]]):
        self.store = store
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        station, pos = self.indices[item]
        pack = self.store[station]
        dyn = pack["dyn"][pos - 89 : pos + 1]
        row = {
            "dyn": torch.from_numpy(dyn),
            "event": torch.from_numpy(pack["event"][pos]),
            "static": torch.from_numpy(pack["static"][pos]),
            "csat": torch.tensor(pack["csat"][pos], dtype=torch.float32),
            "y_mean": torch.tensor(pack["y_mean"][pos], dtype=torch.float32),
            "y_min": torch.tensor(pack["y_min"][pos], dtype=torch.float32),
            "event_flag": torch.tensor(pack["event_flag"][pos], dtype=torch.float32),
        }
        return row


class EOSNet(nn.Module):
    def __init__(self, hidden: int, dropout: float, use_long=True, use_event=True, use_static=True, use_csat=True):
        super().__init__()
        self.use_long = use_long
        self.use_event = use_event
        self.use_static = use_static
        self.use_csat = use_csat
        self.short = nn.GRU(len(DYN_COLS), hidden, batch_first=True)
        self.long = nn.GRU(len(DYN_COLS), hidden, batch_first=True) if use_long else None
        self.event = nn.Sequential(nn.Linear(len(EVENT_COLS), 16), nn.ReLU()) if use_event else None
        self.static = nn.Sequential(nn.Linear(len(STATIC_COLS), 16), nn.ReLU()) if use_static else None
        fused = hidden + (hidden if use_long else 0) + (16 if use_event else 0) + (16 if use_static else 0)
        self.mix = nn.Linear(fused, fused)
        self.gate = nn.Linear(fused, fused)
        self.drop = nn.Dropout(dropout)
        self.head_r = nn.Linear(fused, 1)
        self.head_min = nn.Linear(fused, 1)
        self.head_risk = nn.Linear(fused, 1)
        nn.init.constant_(self.head_r.bias, 0.5413 if use_csat else 8.0)
        nn.init.constant_(self.head_min.bias, 1.0)

    def forward(self, batch):
        short_out, _ = self.short(batch["dyn"][:, -14:, :])
        parts = [short_out[:, -1, :]]
        if self.long is not None:
            long_out, _ = self.long(batch["dyn"])
            parts.append(long_out[:, -1, :])
        if self.event is not None:
            parts.append(self.event(batch["event"]))
        if self.static is not None:
            parts.append(self.static(batch["static"]))
        hidden = torch.cat(parts, dim=1)
        hidden = self.drop(torch.sigmoid(self.gate(hidden)) * torch.relu(self.mix(hidden)))
        ratio = torch.nn.functional.softplus(self.head_r(hidden)).squeeze(1)
        prediction = batch["csat"] * ratio if self.use_csat else ratio
        minimum = prediction * torch.sigmoid(self.head_min(hidden).squeeze(1))
        risk = torch.sigmoid(self.head_risk(hidden).squeeze(1))
        return prediction, minimum, risk


class PlainLSTM(nn.Module):
    def __init__(self, hidden: int, dropout: float, use_csat=True):
        super().__init__()
        self.use_csat = use_csat
        self.lstm = nn.LSTM(len(DYN_COLS), hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head_r = nn.Linear(hidden, 1)
        self.head_min = nn.Linear(hidden, 1)
        self.head_risk = nn.Linear(hidden, 1)
        nn.init.constant_(self.head_r.bias, 0.5413 if use_csat else 8.0)
        nn.init.constant_(self.head_min.bias, 1.0)

    def forward(self, batch):
        output, _ = self.lstm(batch["dyn"])
        hidden = self.drop(output[:, -1, :])
        ratio = torch.nn.functional.softplus(self.head_r(hidden)).squeeze(1)
        prediction = batch["csat"] * ratio if self.use_csat else ratio
        minimum = prediction * torch.sigmoid(self.head_min(hidden).squeeze(1))
        risk = torch.sigmoid(self.head_risk(hidden).squeeze(1))
        return prediction, minimum, risk


def _huber(pred, target, mask, delta=1.0):
    err = pred - target
    absolute = err.abs()
    loss = torch.where(absolute <= delta, 0.5 * err.square(), delta * (absolute - 0.5 * delta))
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def batch_loss(pred, minimum, risk, batch, lambdas, pos_weight):
    observed = torch.isfinite(batch["y_mean"])
    target = torch.where(observed, batch["y_mean"], torch.zeros_like(batch["y_mean"]))
    loss = _huber(pred, target, observed.float())
    min_obs = torch.isfinite(batch["y_min"])
    if float(min_obs.sum()) > 0:
        min_target = torch.where(min_obs, batch["y_min"], torch.zeros_like(batch["y_min"]))
        loss = loss + lambdas["min"] * _huber(minimum, min_target, min_obs.float())
    event = observed & batch["event_flag"].bool()
    if lambdas["event"] > 0 and float(event.sum()) > 0:
        loss = loss + lambdas["event"] * _huber(pred, target, event.float())
    if lambdas["bce"] > 0 and float(observed.sum()) > 0:
        labels = (target < 5).float()
        bce = torch.nn.functional.binary_cross_entropy(risk.clamp(1e-6, 1 - 1e-6), labels, reduction="none")
        weights = torch.where(labels > 0.5, torch.full_like(labels, pos_weight), torch.ones_like(labels))
        loss = loss + lambdas["bce"] * (bce * weights * observed.float()).sum() / observed.float().sum()
    return loss


def _prepare_frame(cfg: dict) -> pd.DataFrame:
    daily = pd.read_parquet(PROCESSED / "model_daily.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    daily["station_id"] = daily["station_id"].astype(str)
    daily = daily[daily["drain_km2"].notna() & (daily["drain_km2"] > 0)].copy()
    daily["q_mm"] = daily["Q_m3s"] * 86.4 / daily["drain_km2"]
    daily["q_log"] = np.log1p(daily["q_mm"].clip(lower=0))
    climate_path = PROCESSED / "basin_day_climate.parquet"
    if climate_path.exists():
        climate = pd.read_parquet(climate_path)
        climate["date"] = pd.to_datetime(climate["date"])
        climate["station_id"] = climate["station_id"].astype(str)
        keep = [col for col in ["station_id", "date", "prcp", "tmean", "srad_mj", "vp", "swe"] if col in climate.columns]
        daily = daily.merge(climate[keep], on=["station_id", "date"], how="left")
    for col in ["prcp", "tmean", "srad_mj", "vp", "swe"]:
        if col not in daily:
            daily[col] = np.nan
    daily["low_frac"] = daily["low_len"].astype(float) / 30.0
    daily["since_frac"] = np.minimum(daily["days_since_low"].astype(float), 90.0) / 90.0
    daily["is_high"] = daily["is_high"].astype(float)
    daily["climate_missing"] = daily[["prcp", "tmean", "srad_mj", "vp", "swe"]].isna().any(axis=1).astype(float)
    daily = daily.sort_values(["station_id", "date"])
    pieces = []
    for _, group in daily.groupby("station_id", sort=False):
        group = group.copy()
        high = group["is_high"].eq(1)
        starts = high & ~high.shift(fill_value=False)
        group["event_flag"] = starts.astype(float).rolling(7, min_periods=1).max().fillna(0).to_numpy()
        group["q_mean_7"] = group["q_log"].rolling(7, min_periods=1).mean()
        group["q_mean_30"] = group["q_log"].rolling(30, min_periods=1).mean()
        group["prcp_sum_7"] = group["prcp"].rolling(7, min_periods=1).sum()
        pieces.append(group)
    daily = pd.concat(pieces, ignore_index=True)
    daily["year"] = daily["date"].dt.year
    land_path = PROCESSED / "basin_year.parquet"
    if land_path.exists():
        land = pd.read_parquet(land_path)
        land["station_id"] = land["station_id"].astype(str)
        daily = daily.merge(
            land[["station_id", "year", "crop_frac", "imperv_frac", "pasture_frac", "developed_frac"]],
            on=["station_id", "year"],
            how="left",
        )
    for col in ["crop_frac", "imperv_frac", "pasture_frac", "developed_frac"]:
        if col not in daily:
            daily[col] = np.nan
    daily["land_missing"] = daily["crop_frac"].isna().astype(float)
    for col in ["crop_frac", "imperv_frac", "pasture_frac", "developed_frac"]:
        daily[col] = daily[col].fillna(0.0)
    daily["log_area"] = np.log(daily["drain_km2"].astype(float))
    daily["lat"] = daily["lat"].astype(float)
    daily["lon"] = daily["lon"].astype(float)
    daily["doy"] = _doy_365(pd.DatetimeIndex(daily["date"]))
    huc_map = {}
    for fold, hucs in cfg["models"]["huc2_folds"].items():
        for huc in hucs:
            huc_map[str(huc)] = int(fold)
    daily["fold"] = daily["huc02"].astype(str).str.zfill(2).map(huc_map)
    return daily


def _scale_matrices(train_rows: pd.DataFrame, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats = {}
    out = frame.copy()
    for col in DYN_COLS + EVENT_COLS + STATIC_COLS:
        values = train_rows[col].astype(float)
        mean = float(np.nanmean(values)) if np.isfinite(values).any() else 0.0
        std = float(np.nanstd(values)) if np.isfinite(values).any() else 1.0
        if not np.isfinite(std) or std < 1e-6:
            std = 1.0
        stats[col] = {"mean": mean, "std": std}
        out[col] = (out[col].astype(float) - mean) / std
        out[col] = out[col].fillna(0.0)
    return out, stats


def _store_from_frame(frame: pd.DataFrame) -> dict[str, dict]:
    store = {}
    for station, group in frame.groupby("station_id", sort=False):
        group = group.sort_values("date")
        if len(group) < 90:
            continue
        store[str(station)] = {
            "date": group["date"].to_numpy(),
            "dyn": group[DYN_COLS].to_numpy(np.float32),
            "event": group[EVENT_COLS].to_numpy(np.float32),
            "static": group[STATIC_COLS].to_numpy(np.float32),
            "csat": group["Csat"].to_numpy(np.float32),
            "y_mean": group["DO_mean"].to_numpy(np.float32),
            "y_min": group["DO_min"].to_numpy(np.float32),
            "event_flag": group["event_flag"].to_numpy(np.float32),
            "year": group["year"].to_numpy(),
            "fold": group["fold"].to_numpy(),
            "doy": group["doy"].to_numpy(),
            "station": str(station),
        }
    return store


def _indices(store: dict, years: tuple[int, int], folds: set[int] | None, require_label=True) -> list[tuple[str, int]]:
    chosen = []
    for station, pack in store.items():
        for pos in range(89, len(pack["date"])):
            year = int(pack["year"][pos])
            if year < years[0] or year > years[1]:
                continue
            fold = pack["fold"][pos]
            if folds is not None and (not np.isfinite(fold) or int(fold) not in folds):
                continue
            if require_label and not np.isfinite(pack["y_mean"][pos]):
                continue
            if not np.isfinite(pack["csat"][pos]) or pack["csat"][pos] <= 0:
                continue
            if not np.isfinite(pack["dyn"][pos, 0]):
                continue
            chosen.append((station, pos))
    return chosen


def _run_epoch(model, loader, optimizer, device, lambdas, pos_weight, train: bool):
    model.train(train)
    total, count, abs_err = 0.0, 0, 0.0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        if train:
            optimizer.zero_grad(set_to_none=True)
        pred, minimum, risk = model(batch)
        loss = batch_loss(pred, minimum, risk, batch, lambdas, pos_weight)
        if not torch.isfinite(loss):
            continue
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        observed = torch.isfinite(batch["y_mean"])
        total += float(loss.detach()) * len(pred)
        count += len(pred)
        abs_err += float(torch.abs(pred[observed] - batch["y_mean"][observed]).detach().sum())
    mae = abs_err / max(count, 1)
    return mae


def _predict(model, loader, device) -> dict[str, np.ndarray]:
    model.eval()
    output = {key: [] for key in ["pred", "minimum", "risk", "y", "ymin"]}
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            pred, minimum, risk = model(batch)
            output["pred"].append(pred.cpu().numpy())
            output["minimum"].append(minimum.cpu().numpy())
            output["risk"].append(risk.cpu().numpy())
            output["y"].append(batch["y_mean"].cpu().numpy())
            output["ymin"].append(batch["y_min"].cpu().numpy())
    return {key: np.concatenate(value) if value else np.array([]) for key, value in output.items()}


def _metric_block(y, pred, stations) -> dict:
    err = pred - y
    overall = {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, pred)) if len(y) else np.nan,
        "rmse": float(np.sqrt(mean_squared_error(y, pred))) if len(y) else np.nan,
        "bias": float(np.mean(err)) if len(y) else np.nan,
    }
    frame = pd.DataFrame({"station_id": stations, "ae": np.abs(err)})
    overall["macro_mae"] = float(frame.groupby("station_id")["ae"].mean().mean()) if len(frame) else np.nan
    return overall


def _fit_torch(model, store, train_idx, val_idx, cfg, lambdas, pos_weight, seed: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = model.to(device)
    train_loader = DataLoader(WindowDataset(store, train_idx), batch_size=int(cfg["models"]["batch_size"]), shuffle=True)
    val_loader = DataLoader(WindowDataset(store, val_idx), batch_size=int(cfg["models"]["batch_size"]), shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["models"]["lr"]), weight_decay=float(cfg["models"]["weight_decay"]))
    best_state, best_mae, patience = None, np.inf, 0
    logger = logging.getLogger("models")
    for epoch in range(int(cfg["models"]["max_epochs"])):
        _run_epoch(model, train_loader, optimizer, device, lambdas, pos_weight, True)
        val_mae = _run_epoch(model, val_loader, optimizer, device, lambdas, pos_weight, False)
        logger.info("epoch %s validation MAE %.4f", epoch, val_mae)
        if val_mae < best_mae - 1e-4:
            best_mae = val_mae
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= int(cfg["models"]["patience"]):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_mae, device


def _tree_matrix(store, indices):
    rows, y, stations, years, doy, csat = [], [], [], [], [], []
    for station, pos in indices:
        pack = store[station]
        dyn = pack["dyn"][pos]
        event = pack["event"][pos]
        static = pack["static"][pos]
        rows.append(np.concatenate([dyn, event, static, [pack["csat"][pos]]]))
        y.append(pack["y_mean"][pos])
        stations.append(station)
        years.append(int(pack["year"][pos]))
        doy.append(int(pack["doy"][pos]))
        csat.append(pack["csat"][pos])
    return np.vstack(rows), np.asarray(y), np.asarray(stations), np.asarray(years), np.asarray(doy), np.asarray(csat)


def _seasonal_predict(train_idx, test_idx, store, by_site=True):
    samples = []
    for station, pos in train_idx:
        pack = store[station]
        samples.append((station if by_site else "ALL", int(pack["doy"][pos]), float(pack["y_mean"][pos]), float(pack["y_mean"][pos] / pack["csat"][pos])))
    table = pd.DataFrame(samples, columns=["station_id", "doy", "do", "ratio"])
    do_map = table.groupby(["station_id", "doy"])["do"].median()
    ratio_map = table.groupby(["station_id", "doy"])["ratio"].median()
    global_do = table.groupby("doy")["do"].median()
    global_ratio = table.groupby("doy")["ratio"].median()
    seasonal, solubility = [], []
    stations, y = [], []
    for station, pos in test_idx:
        pack = store[station]
        key = (station if by_site else "ALL", int(pack["doy"][pos]))
        do_hat = do_map.get(key, np.nan) if by_site else do_map.get(("ALL", int(pack["doy"][pos])), np.nan)
        if not np.isfinite(do_hat):
            do_hat = float(global_do.get(int(pack["doy"][pos]), table["do"].median()))
        ratio = ratio_map.get(key, np.nan) if by_site else global_ratio.get(int(pack["doy"][pos]), np.nan)
        if not np.isfinite(ratio):
            ratio = float(global_ratio.get(int(pack["doy"][pos]), table["ratio"].median()))
        seasonal.append(float(do_hat))
        solubility.append(float(pack["csat"][pos] * ratio))
        stations.append(station)
        y.append(float(pack["y_mean"][pos]))
    return np.asarray(y), np.asarray(seasonal), np.asarray(solubility), np.asarray(stations)


def _event_window_metrics(pred: pd.DataFrame, events: pd.DataFrame, daily: pd.DataFrame) -> dict:
    if pred.empty or events.empty:
        return {}
    lookup = pred.set_index(["station_id", "date"])
    ref = daily.set_index(["station_id", "date"])["DO_ref"]
    rows = []
    use = events[events["event_type"].isin(["DtF", "control"])].copy()
    use["t0"] = pd.to_datetime(use["t0"])
    for row in use.itertuples(index=False):
        obs, hat, refs = [], [], []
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
            ref_value = ref.loc[key]
            refs.append(float(ref_value.iloc[0] if isinstance(ref_value, pd.Series) else ref_value))
        if not ok:
            continue
        b7_obs = float(np.maximum(0, np.asarray(refs) - np.asarray(obs)).sum())
        b7_hat = float(np.maximum(0, np.asarray(refs) - np.asarray(hat)).sum())
        rows.append({"event_type": row.event_type, "b7_obs": b7_obs, "b7_hat": b7_hat, "abs_err": abs(b7_obs - b7_hat), "min_abs": abs(min(obs) - min(hat))})
    if not rows:
        return {}
    table = pd.DataFrame(rows)
    out = {"n_events": int(len(table)), "b7_mae": float(table["abs_err"].mean()), "min_do_mae": float(table["min_abs"].mean())}
    for kind, group in table.groupby("event_type"):
        out[f"b7_mae_{kind}"] = float(group["abs_err"].mean())
        out[f"n_{kind}"] = int(len(group))
    return out


def _risk_metrics(y, pred, probability) -> dict:
    labels = (y < 5).astype(int)
    out = {"prevalence_below_5": float(labels.mean()) if len(labels) else np.nan}
    if labels.sum() == 0 or labels.sum() == len(labels):
        return out
    out["pr_auc_from_negative_do"] = float(average_precision_score(labels, -pred))
    if probability is not None and np.isfinite(probability).all():
        out["pr_auc_from_probability"] = float(average_precision_score(labels, probability))
        out["brier"] = float(brier_score_loss(labels, np.clip(probability, 0, 1)))
    return out


def _append_result(rows, name, split, y, pred, stations, probability=None, extra=None):
    record = {"model": name, "split": split, **_metric_block(y, pred, stations)}
    record.update(_risk_metrics(y, pred, probability))
    if extra:
        record.update(extra)
    rows.append(record)


def _pos_weight(store, indices) -> float:
    values = [store[s]["y_mean"][i] for s, i in indices]
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    prevalence = float(np.mean(values < 5)) if len(values) else 0.0
    if prevalence <= 0.01 or prevalence >= 0.4:
        return prevalence, 0.0
    return prevalence, float((1 - prevalence) / prevalence)


def _fit_xgb(x_train, y_train, x_val, y_val, depth: int, seed: int):
    """400 trees with early stopping at 30 rounds. This XGBoost build accepts that argument on xgb.train only."""
    dtrain = xgb.DMatrix(x_train, label=y_train)
    dval = xgb.DMatrix(x_val, label=y_val)
    booster = xgb.train(
        {
            "max_depth": int(depth),
            "eta": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "seed": int(seed),
        },
        dtrain,
        num_boost_round=400,
        evals=[(dval, "val")],
        early_stopping_rounds=30,
        verbose_eval=False,
    )
    pred_val = _predict_xgb(booster, dval)
    return booster, float(mean_absolute_error(y_val, pred_val))


def _predict_xgb(booster, matrix):
    best = getattr(booster, "best_iteration", None)
    if best is None:
        return booster.predict(matrix)
    return booster.predict(matrix, iteration_range=(0, int(best) + 1))


def run_models():
    logger = setup_logging("models")
    cfg = load_config()
    frame = _prepare_frame(cfg)
    train_years = tuple(cfg["models"]["train_years"])
    val_years = tuple(cfg["models"]["val_years"])
    test_years = tuple(cfg["models"]["test_years"])
    temporal_stations = set(frame.loc[frame["DO_mean"].notna(), "station_id"].astype(str))
    base = frame[frame["station_id"].isin(temporal_stations)].copy()
    train_mask = base["year"].between(train_years[0], train_years[1]) & base["DO_mean"].notna() & base["Csat"].notna()
    scaled, _stats = _scale_matrices(base.loc[train_mask], base)
    store = _store_from_frame(scaled)
    all_folds = {1, 2, 3, 4, 5}
    train_idx = _indices(store, train_years, all_folds)
    val_idx = _indices(store, val_years, all_folds)
    test_idx = _indices(store, test_years, all_folds)
    logger.info("Temporal rows train %s val %s test %s", len(train_idx), len(val_idx), len(test_idx))
    prevalence, pos_weight = _pos_weight(store, train_idx)
    lambdas = {
        "min": float(cfg["models"]["lambda_min"]),
        "event": float(cfg["models"]["lambda_event"]),
        "bce": float(cfg["models"]["lambda_bce"]) if pos_weight else 0.0,
    }
    if pos_weight == 0.0:
        pos_weight = 1.0
    rows = []
    y_s, seasonal, solubility, stations_s = _seasonal_predict(train_idx, test_idx, store, by_site=True)
    _append_result(rows, "site_doy_median", "temporal_test", y_s, seasonal, stations_s)
    _append_result(rows, "solubility_climatology", "temporal_test", y_s, solubility, stations_s)
    x_train, y_train, _, _, _, _ = _tree_matrix(store, train_idx)
    x_val, y_val, _, _, _, _ = _tree_matrix(store, val_idx)
    x_test, y_test, st_test, _, _, _ = _tree_matrix(store, test_idx)
    best_depth, best_val, best_model = None, np.inf, None
    for depth in (3, 4, 6):
        model, val_mae = _fit_xgb(x_train, y_train, x_val, y_val, depth, int(cfg["seed"]))
        if val_mae < best_val:
            best_depth, best_val, best_model = depth, val_mae, model
    xgb_pred = _predict_xgb(best_model, xgb.DMatrix(x_test))
    _append_result(rows, "xgboost", "temporal_test", y_test, xgb_pred, st_test, extra={"chosen_max_depth": best_depth, "val_mae": best_val})
    forest = RandomForestRegressor(n_estimators=200, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=int(cfg["seed"]))
    forest.fit(x_train, y_train)
    _append_result(rows, "random_forest", "temporal_test", y_test, forest.predict(x_test), st_test)
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Training neural models on %s; low-oxygen prevalence %.3f", device_name, prevalence)
    prediction_frames = []
    for seed in cfg["models"]["seeds"]:
        for name, builder in (
            ("eos_net", lambda: EOSNet(int(cfg["models"]["hidden"]), float(cfg["models"]["dropout"]))),
            ("lstm", lambda: PlainLSTM(int(cfg["models"]["hidden"]), float(cfg["models"]["dropout"]))),
        ):
            model, val_mae, device = _fit_torch(builder(), store, train_idx, val_idx, cfg, lambdas, pos_weight, int(seed))
            loader = DataLoader(WindowDataset(store, test_idx), batch_size=int(cfg["models"]["batch_size"]))
            pred = _predict(model, loader, device)
            _append_result(rows, name, "temporal_test", pred["y"], pred["pred"], st_test, pred["risk"], {"seed": int(seed), "val_mae": val_mae})
            if name == "eos_net" and int(seed) == int(cfg["models"]["seeds"][0]):
                torch.save(model.state_dict(), MODELS / "eos_net_seed_primary.pt")
                dates = [store[s]["date"][i] for s, i in test_idx]
                prediction_frames.append(
                    pd.DataFrame(
                        {
                            "station_id": st_test,
                            "date": dates,
                            "y_mean": pred["y"],
                            "yhat": pred["pred"],
                            "y_min": pred["ymin"],
                            "yhat_min": pred["minimum"],
                            "risk": pred["risk"],
                            "model": name,
                            "seed": int(seed),
                        }
                    )
                )
                # Input masking on a fixed subsample of the test set.
                rng = np.random.default_rng(cfg["seed"])
                take = np.arange(len(test_idx)) if len(test_idx) <= 4000 else rng.choice(len(test_idx), 4000, replace=False)
                subset = [test_idx[int(i)] for i in np.atleast_1d(take)]
                base_loader = DataLoader(WindowDataset(store, subset), batch_size=int(cfg["models"]["batch_size"]))
                base_pred = _predict(model, base_loader, device)
                base_mae = float(np.mean(np.abs(base_pred["pred"] - base_pred["y"])))
                for label, sl in (("mask_last_7_discharge", slice(-7, None)), ("mask_last_30_discharge", slice(-30, None)), ("mask_90_discharge", slice(0, 90))):
                    masked = _predict(
                        model,
                        DataLoader(MaskedWindowDataset(store, subset, sl), batch_size=int(cfg["models"]["batch_size"])),
                        device,
                    )
                    masked_mae = float(np.mean(np.abs(masked["pred"] - masked["y"])))
                    rows.append({"model": "eos_net_mask", "split": label, "mae": masked_mae, "baseline_mae": base_mae, "mae_increase": masked_mae - base_mae})
    ablations = {
        "no_event": dict(use_event=False),
        "no_long": dict(use_long=False),
        "no_static": dict(use_static=False),
        "no_csat": dict(use_csat=False),
        "no_event_weight": dict(),
    }
    for name, flags in ablations.items():
        local_lambda = dict(lambdas)
        if name == "no_event_weight":
            local_lambda["event"] = 0.0
        model, val_mae, device = _fit_torch(
            EOSNet(int(cfg["models"]["hidden"]), float(cfg["models"]["dropout"]), **flags),
            store,
            train_idx,
            val_idx,
            cfg,
            local_lambda,
            pos_weight,
            int(cfg["models"]["spatial_seed"]),
        )
        pred = _predict(model, DataLoader(WindowDataset(store, test_idx), batch_size=int(cfg["models"]["batch_size"])), device)
        _append_result(rows, f"ablation_{name}", "temporal_test", pred["y"], pred["pred"], st_test, pred["risk"], {"val_mae": val_mae})
        logger.info("Ablation %s MAE %.3f", name, rows[-1]["mae"])
    # Spatial holdout. Each test region is absent from training and validation.
    spatial_rows = []
    for fold in range(1, 6):
        train_folds = all_folds - {fold}
        sp_train = _indices(store, train_years, train_folds)
        sp_val = _indices(store, val_years, train_folds)
        sp_test_early = _indices(store, train_years, {fold})
        sp_test_late = _indices(store, test_years, {fold})
        if len(sp_train) < 1000 or len(sp_test_late) < 100:
            logger.info("Skipping fold %s for lack of rows", fold)
            continue
        y_early, seasonal_early, solubility_early, st_early = _seasonal_predict(sp_train, sp_test_early, store, by_site=False)
        y_late, seasonal_late, solubility_late, st_late = _seasonal_predict(sp_train, sp_test_late, store, by_site=False)
        _append_result(spatial_rows, "global_doy_median", f"spatial_fold_{fold}_2010_2019", y_early, seasonal_early, st_early)
        _append_result(spatial_rows, "solubility_climatology", f"spatial_fold_{fold}_2022_2025", y_late, solubility_late, st_late)
        xtr, ytr, *_ = _tree_matrix(store, sp_train)
        xva, yva, *_ = _tree_matrix(store, sp_val)
        xte, yte, ste, *_ = _tree_matrix(store, sp_test_late)
        model, _val_mae = _fit_xgb(xtr, ytr, xva, yva, int(best_depth or 4), int(cfg["seed"]))
        _append_result(spatial_rows, "xgboost", f"spatial_fold_{fold}_2022_2025", yte, _predict_xgb(model, xgb.DMatrix(xte)), ste)
        net, _val, device = _fit_torch(
            EOSNet(int(cfg["models"]["hidden"]), float(cfg["models"]["dropout"])),
            store, sp_train, sp_val, cfg, lambdas, pos_weight, int(cfg["models"]["spatial_seed"]),
        )
        for label, idx, st in (("2010_2019", sp_test_early, st_early), ("2022_2025", sp_test_late, st_late)):
            pred = _predict(net, DataLoader(WindowDataset(store, idx), batch_size=int(cfg["models"]["batch_size"])), device)
            _append_result(spatial_rows, "eos_net", f"spatial_fold_{fold}_{label}", pred["y"], pred["pred"], st, pred["risk"])
        logger.info("Finished spatial fold %s", fold)
    metrics = pd.DataFrame(rows + spatial_rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(TABLES / "model_metrics.csv", index=False)
    if prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True)
        predictions.to_parquet(PROCESSED / "temporal_predictions.parquet", index=False)
        events = pd.read_parquet(PROCESSED / "events.parquet")
        daily = pd.read_parquet(PROCESSED / "model_daily.parquet")
        daily["date"] = pd.to_datetime(daily["date"])
        daily["station_id"] = daily["station_id"].astype(str)
        event_metrics = _event_window_metrics(predictions, events, daily)
        write_json(TABLES / "event_prediction_metrics.json", event_metrics)
    else:
        event_metrics = {}
    summary = {
        "device": device_name,
        "climate_joined": bool((PROCESSED / "basin_day_climate.parquet").exists()),
        "landcover_joined": bool((PROCESSED / "basin_year.parquet").exists()),
        "low_oxygen_prevalence_train": prevalence,
        "bce_used": lambdas["bce"] > 0,
        "xgboost_depth": best_depth,
        "temporal": rows,
        "event_metrics": event_metrics,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
    }
    write_json(TABLES / "model_summary.json", summary)
    logger.info("Model table written")
    return summary


if __name__ == "__main__":
    run_models()
