"""Specification and window checks that do not replace the locked contrast.

The historical cropland interaction is kept. A model with land-cover main
effects, a fixed-year cropland fraction, flood-increment windows, and
four-digit hydrologic-unit intervals are saved beside it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import requests

from finish_revision import _cluster_interval, _key, _read_iv_do
from round2 import _pair_frame, _soil_anomaly
from stats_analysis import _design, bootstrap_within, within_coefficients
from usgs_download import _overlap_years, canon_site
from utils import PROCESSED, RAW, TABLES, load_config, setup_logging, write_json


def _base_columns() -> list[str]:
    return ["W", "q_peak_pct", "flood_days", "tw_event", "sin_doy", "cos_doy", "year_c"]


def _pack(model: dict, names: list[str]) -> dict:
    out = {"n": model.get("n"), "n_sites": model.get("n_sites"), "terms": {}}
    for name in names:
        ci = (model.get("ci") or {}).get(name) or [None, None]
        out["terms"][name] = {
            "coefficient": (model.get("coefficients") or {}).get(name),
            "ci_low": ci[0],
            "ci_high": ci[1],
        }
    return out


def _land_frame(events: pd.DataFrame) -> pd.DataFrame:
    land = pd.read_parquet(PROCESSED / "basin_year.parquet")
    land["station_id"] = _key(land["station_id"])
    land["year"] = land["year"].astype(int)
    work = events[events["event_type"].isin(["DtF", "control"])].copy()
    work["station_id"] = _key(work["station_id"])
    work["year"] = work["year"].astype(int)
    work = work.merge(land[["station_id", "year", "crop_frac", "imperv_frac"]], on=["station_id", "year"], how="left")
    fixed = land[land["year"].eq(2011)][["station_id", "crop_frac", "imperv_frac"]].drop_duplicates("station_id")
    fixed = fixed.rename(columns={"crop_frac": "crop_2011", "imperv_frac": "imperv_2011"})
    work = work.merge(fixed, on="station_id", how="left")
    frame = _design(work)
    frame["W_crop_frac"] = frame["W"] * frame["crop_frac"]
    frame["W_imperv_frac"] = frame["W"] * frame["imperv_frac"]
    frame["W_crop_2011"] = frame["W"] * frame["crop_2011"]
    frame["W_imperv_2011"] = frame["W"] * frame["imperv_2011"]
    return frame


def land_cover_specification(events: pd.DataFrame, cfg: dict) -> dict:
    frame = _land_frame(events)
    base = _base_columns()
    n_boot = int(cfg["bootstrap"]["n_site"])
    seed = int(cfg["seed"])
    historical = bootstrap_within(frame, "B7", [*base, "W_crop_frac", "W_imperv_frac"], n_boot, seed + 201)
    hierarchical = bootstrap_within(
        frame,
        "B7",
        [*base, "crop_frac", "imperv_frac", "W_crop_frac", "W_imperv_frac"],
        n_boot,
        seed + 211,
    )
    fixed = bootstrap_within(frame, "B7", [*base, "W_crop_2011", "W_imperv_2011"], n_boot, seed + 223)
    curve = _contrast_curve(frame, "crop_frac", "W_crop_frac", n_boot, seed + 229)
    return {
        "historical_interaction": _pack(historical, ["W_crop_frac", "W_imperv_frac"]),
        "with_main_effects": _pack(hierarchical, ["crop_frac", "imperv_frac", "W_crop_frac", "W_imperv_frac"]),
        "fixed_2011_fraction": _pack(fixed, ["W_crop_2011", "W_imperv_2011"]),
        "fixed_year_note": "The 2011 fraction is constant within a station, so its main effect is absorbed by the station term. The interaction remains.",
        "curve": curve,
    }


def _contrast_curve(frame: pd.DataFrame, fraction: str, product: str, n_boot: int, seed: int) -> dict:
    columns = [*_base_columns(), fraction, "imperv_frac", product, "W_imperv_frac"]
    point, data = within_coefficients(frame, "B7", columns)
    if product not in point:
        return {"estimated": False}
    sites = data["station_id"].drop_duplicates().to_numpy()
    grouped = {site: data[data["station_id"].eq(site)] for site in sites}
    rng = np.random.default_rng(seed)
    grid = np.linspace(float(data[fraction].quantile(0.05)), float(data[fraction].quantile(0.95)), 25)
    draws = []
    for _ in range(n_boot):
        chosen = rng.choice(sites, size=len(sites), replace=True)
        parts = []
        for j, site in enumerate(chosen):
            part = grouped[site].copy()
            part["station_id"] = f"{site}__{j}"
            parts.append(part)
        coef, _ = within_coefficients(pd.concat(parts, ignore_index=True), "B7", columns)
        if product not in coef or "W" not in coef:
            continue
        draws.append(coef["W"] + coef[product] * grid)
    if len(draws) < 50:
        return {"estimated": False}
    draws = np.vstack(draws)
    point_line = point["W"] + point[product] * grid
    table = pd.DataFrame(
        {
            "crop_frac": grid,
            "contrast": point_line,
            "ci_low": np.quantile(draws, 0.025, axis=0),
            "ci_high": np.quantile(draws, 0.975, axis=0),
        }
    )
    table.to_csv(TABLES / "crop_contrast_curve.csv", index=False)
    counts = data.groupby("station_id")[fraction].mean()
    pd.DataFrame({"station_id": counts.index, "crop_frac": counts.to_numpy()}).to_csv(TABLES / "crop_station_fraction.csv", index=False)
    return {"estimated": True, "n": int(len(data)), "n_sites": int(len(sites)), "grid_min": float(grid.min()), "grid_max": float(grid.max())}


def _window_table(long: pd.DataFrame) -> pd.DataFrame:
    wide = long.pivot_table(index=["pair", "station_id", "lag"], columns="role", values="anomaly", aggfunc="first")
    wide = wide.dropna(subset=["DtF", "control"]).reset_index()
    wide["diff"] = wide["DtF"] - wide["control"]
    return wide


def _window_increment(wide: pd.DataFrame, pre: list[int], flood: list[int], cfg: dict, seed: int, pairs: pd.DataFrame | None = None) -> dict:
    def mean_for(lags: list[int], name: str) -> pd.DataFrame:
        part = wide[wide["lag"].isin(lags)]
        counts = part.groupby("pair")["lag"].nunique()
        keep = counts[counts.eq(len(lags))].index
        part = part[part["pair"].isin(keep)]
        return part.groupby(["pair", "station_id"], as_index=False)["diff"].mean().rename(columns={"diff": name})

    merged = mean_for(pre, "pre").merge(mean_for(flood, "flood"), on=["pair", "station_id"], how="inner")
    if pairs is not None and "complex_event" in pairs.columns:
        flags = pairs[["complex_event"]].copy()
        flags["pair"] = np.arange(len(pairs))
        merged = merged.merge(flags, on="pair", how="left")
    merged["increment"] = merged["flood"] - merged["pre"]
    out = {
        "pre": _cluster_interval(merged, "pre", int(cfg["bootstrap"]["n_site"]), seed),
        "flood": _cluster_interval(merged, "flood", int(cfg["bootstrap"]["n_site"]), seed + 1),
        "increment": _cluster_interval(merged, "increment", int(cfg["bootstrap"]["n_site"]), seed + 2),
    }
    if "complex_event" in merged.columns:
        simple = merged[merged["complex_event"].eq(False)]
        if simple["station_id"].nunique() >= 8:
            out["increment_without_complex"] = _cluster_interval(simple, "increment", int(cfg["bootstrap"]["n_site"]), seed + 3)
    return out


def flood_windows(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    long = _pair_frame(events, pairs)
    wide = _window_table(long)
    designs = {
        "E1_pre3_flood7": ([-3, -2, -1], list(range(7))),
        "E2_pre7_flood7": (list(range(-7, 0)), list(range(7))),
        "E3_pre_early_flood7": ([-7, -6, -5, -4], list(range(7))),
        "E4_pre3_flood3": ([-3, -2, -1], [0, 1, 2]),
        "E5_pre3_flood14": ([-3, -2, -1], list(range(14))),
    }
    results = {}
    for i, (name, (pre, flood)) in enumerate(designs.items()):
        results[name] = _window_increment(wide, pre, flood, cfg, int(cfg["seed"]) + 300 + 10 * i, pairs)
    needed = list(range(-7, 14))
    counts = wide[wide["lag"].isin(needed)].groupby("pair")["lag"].nunique()
    common_ids = counts[counts.eq(len(needed))].index
    common = wide[wide["pair"].isin(common_ids)]
    common_results = {}
    for i, (name, (pre, flood)) in enumerate(designs.items()):
        block = _window_increment(common, pre, flood, cfg, int(cfg["seed"]) + 400 + 10 * i, pairs)
        common_results[name] = block["increment"]
    huc = _huc4_map()
    e1 = results["E1_pre3_flood7"]
    # Rebuild the E1 pair table for the block interval.
    e1_pairs = _window_increment_frame(wide, [-3, -2, -1], list(range(7)))
    e1_pairs = e1_pairs.merge(huc, on="station_id", how="left")
    results["E1_huc4"] = _block_mean(e1_pairs.dropna(subset=["huc4"]), "increment", "huc4", int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 451)
    return {"by_window": results, "common_sample_increment": common_results, "common_n_pairs": int(len(common_ids))}


def _window_increment_frame(wide: pd.DataFrame, pre: list[int], flood: list[int]) -> pd.DataFrame:
    def mean_for(lags: list[int], name: str) -> pd.DataFrame:
        part = wide[wide["lag"].isin(lags)]
        counts = part.groupby("pair")["lag"].nunique()
        keep = counts[counts.eq(len(lags))].index
        part = part[part["pair"].isin(keep)]
        return part.groupby(["pair", "station_id"], as_index=False)["diff"].mean().rename(columns={"diff": name})

    merged = mean_for(pre, "pre").merge(mean_for(flood, "flood"), on=["pair", "station_id"], how="inner")
    merged["increment"] = merged["flood"] - merged["pre"]
    return merged


def _huc4_map() -> pd.DataFrame:
    catalog = pd.read_csv(TABLES / "station_catalog.csv", dtype={"station_id": str})
    catalog["station_id"] = _key(catalog["station_id"])
    catalog["huc4"] = catalog["huc_cd"].astype(str).str.replace(r"\.0$", "", regex=True).str[:4]
    return catalog[["station_id", "huc4"]].drop_duplicates("station_id")


def _block_mean(frame: pd.DataFrame, value: str, block: str, n_boot: int, seed: int) -> dict:
    use = frame.dropna(subset=[value, block])
    if use[block].nunique() < 8:
        return {"estimated": False, "n_blocks": int(use[block].nunique())}
    blocks = use.groupby(block)[value].agg(["sum", "count"])
    ids = blocks.index.to_numpy()
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        chosen = rng.choice(ids, size=len(ids), replace=True)
        draws[i] = float(blocks.loc[chosen, "sum"].sum() / blocks.loc[chosen, "count"].sum())
    return {
        "estimated": True,
        "estimate": float(use[value].mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_blocks": int(len(ids)),
        "n_pairs": int(len(use)),
        "n_sites": int(use["station_id"].nunique()) if "station_id" in use.columns else None,
    }


def _block_coefficient(frame: pd.DataFrame, y: str, xcols: list[str], block: str, focus: str, n_boot: int, seed: int) -> dict:
    point, data = within_coefficients(frame, y, xcols)
    if focus not in point or block not in data.columns:
        return {"estimated": False}
    data = data.dropna(subset=[block])
    blocks = data[block].drop_duplicates().to_numpy()
    if len(blocks) < 8:
        return {"estimated": False, "n_blocks": int(len(blocks))}
    grouped = {code: data[data[block].eq(code)] for code in blocks}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        chosen = rng.choice(blocks, size=len(blocks), replace=True)
        parts = []
        for j, code in enumerate(chosen):
            part = grouped[code].copy()
            part["station_id"] = part["station_id"].astype(str) + f"__{j}"
            parts.append(part)
        coef, _ = within_coefficients(pd.concat(parts, ignore_index=True), y, xcols)
        draws[i] = coef.get(focus, np.nan)
    finite = draws[np.isfinite(draws)]
    return {
        "estimated": True,
        "estimate": float(point[focus]),
        "ci_low": float(np.quantile(finite, 0.025)) if len(finite) else None,
        "ci_high": float(np.quantile(finite, 0.975)) if len(finite) else None,
        "n_blocks": int(len(blocks)),
        "n": int(len(data)),
        "n_sites": int(frame["station_id"].nunique()),
    }


def spatial_secondary(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    huc = _huc4_map()
    n_boot = int(cfg["bootstrap"]["n_site"])
    seed = int(cfg["seed"])
    iv_path = TABLES / "iv_pair_metrics.csv"
    hourly = {"estimated": False}
    if iv_path.exists():
        iv = pd.read_csv(iv_path, dtype={"station_id": str})
        iv["station_id"] = _key(iv["station_id"])
        iv = iv.merge(huc, on="station_id", how="left")
        hourly = _block_mean(iv, "min_diff", "huc4", n_boot, seed + 461)
    land = _land_frame(events)
    land = land.merge(huc, on="station_id", how="left")
    crop = _block_coefficient(
        land,
        "B7",
        [*_base_columns(), "W_crop_frac", "W_imperv_frac"],
        "huc4",
        "W_crop_frac",
        n_boot,
        seed + 467,
    )
    use = pairs.dropna(subset=["diff_B7", "gap_days", "dtf_q_peak_pct", "control_q_peak_pct"]).copy()
    use["station_id"] = _key(use["station_id"])
    use["gap_c"] = use["gap_days"] - use["gap_days"].mean()
    use["peak_diff"] = use["dtf_q_peak_pct"] - use["control_q_peak_pct"]
    use = use.merge(huc, on="station_id", how="left")
    gap = _pair_block_ols(use, "diff_B7", ["gap_c", "peak_diff"], "huc4", "gap_c", n_boot, seed + 479)
    return {"hourly_minimum_huc4": hourly, "cropland_huc4": crop, "gap_huc4": gap}


def _pair_block_ols(frame: pd.DataFrame, y: str, xcols: list[str], block: str, focus: str, n_boot: int, seed: int) -> dict:
    use = frame.dropna(subset=[y, *xcols, block]).copy()
    if use[block].nunique() < 8:
        return {"estimated": False}
    x = np.column_stack([np.ones(len(use)), use[xcols].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(x, use[y].to_numpy(dtype=float), rcond=None)
    names = ["intercept", *xcols]
    point = dict(zip(names, [float(v) for v in beta], strict=True))
    grouped = {code: group for code, group in use.groupby(block)}
    ids = np.array(list(grouped))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        sample = pd.concat([grouped[code] for code in rng.choice(ids, size=len(ids), replace=True)], ignore_index=True)
        sample_x = np.column_stack([np.ones(len(sample)), sample[xcols].to_numpy(dtype=float)])
        sample_beta, *_ = np.linalg.lstsq(sample_x, sample[y].to_numpy(dtype=float), rcond=None)
        draws[i] = float(sample_beta[names.index(focus)])
    return {
        "estimated": True,
        "estimate": point[focus],
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_blocks": int(len(ids)),
        "n_pairs": int(len(use)),
    }


def _vif(frame: pd.DataFrame, columns: list[str]) -> dict:
    values = frame[columns].to_numpy(dtype=float)
    values = (values - values.mean(axis=0)) / np.where(values.std(axis=0) < 1e-8, 1, values.std(axis=0))
    out = {}
    for i, name in enumerate(columns):
        y = values[:, i]
        x = np.column_stack([np.ones(len(values)), np.delete(values, i, axis=1)])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        fitted = x @ beta
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        ss_res = float(np.sum((y - fitted) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        out[name] = None if not np.isfinite(r2) or r2 >= 1 else float(1 / (1 - r2))
    return out


def memory_regression(pairs: pd.DataFrame, cfg: dict) -> dict:
    use = pairs.dropna(subset=["diff_B7", "gap_days", "drought_days", "deficit_mm", "dtf_q_peak_pct", "control_q_peak_pct"]).copy()
    use["station_id"] = use["station_id"].astype(str)
    use["gap_c"] = use["gap_days"] - use["gap_days"].mean()
    use["drought_c"] = use["drought_days"] - use["drought_days"].mean()
    use["deficit_c"] = np.log1p(use["deficit_mm"].clip(lower=0))
    use["deficit_c"] = use["deficit_c"] - use["deficit_c"].mean()
    use["peak_diff"] = use["dtf_q_peak_pct"] - use["control_q_peak_pct"]
    columns = ["gap_c", "drought_c", "deficit_c", "peak_diff"]
    x = np.column_stack([np.ones(len(use)), use[columns].to_numpy(dtype=float)])
    y = use["diff_B7"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    names = ["intercept", *columns]
    sites = use["station_id"].drop_duplicates().to_numpy()
    grouped = {site: use[use["station_id"].eq(site)] for site in sites}
    rng = np.random.default_rng(int(cfg["seed"]) + 491)
    draws = {name: np.empty(int(cfg["bootstrap"]["n_site"])) for name in names}
    for i in range(int(cfg["bootstrap"]["n_site"])):
        sample = pd.concat([grouped[site] for site in rng.choice(sites, size=len(sites), replace=True)], ignore_index=True)
        sample_x = np.column_stack([np.ones(len(sample)), sample[columns].to_numpy(dtype=float)])
        sample_beta, *_ = np.linalg.lstsq(sample_x, sample["diff_B7"].to_numpy(dtype=float), rcond=None)
        for name, value in zip(names, sample_beta, strict=True):
            draws[name][i] = float(value)
    terms = {}
    for i, name in enumerate(names):
        if name == "intercept":
            continue
        terms[name] = {
            "coefficient": float(beta[i]),
            "ci_low": float(np.quantile(draws[name], 0.025)),
            "ci_high": float(np.quantile(draws[name], 0.975)),
        }
    return {"n_pairs": int(len(use)), "n_sites": int(len(sites)), "terms": terms, "vif": _vif(use, columns)}


def _offset_series(path, start) -> pd.Series:
    series = _read_iv_do(path)
    if series.empty or start is None:
        return pd.Series(dtype=float)
    series = series.copy()
    series["hour"] = series["datetime"].dt.floor("h")
    hourly = series.groupby("hour")["do"].mean()
    start = pd.Timestamp(start)
    stop = start + pd.Timedelta(days=7)
    window = hourly[(hourly.index >= start) & (hourly.index < stop)]
    if window.empty:
        return pd.Series(dtype=float)
    offset = ((window.index - start).total_seconds() // 3600).astype(int)
    aligned = pd.Series(window.to_numpy(), index=offset)
    return aligned[~aligned.index.duplicated(keep="first")]


def _duration_metrics(values: pd.Series) -> dict:
    if values.empty:
        return {"min": np.nan, "p05": np.nan, "hours_below": np.nan, "max_run": np.nan, "n_hours": 0}
    ordered = values.sort_index()
    below = ordered.to_numpy() < 5
    best = current = 0
    previous = None
    for stamp, flag in zip(ordered.index, below, strict=True):
        if previous is not None and int(stamp) - int(previous) > 1:
            current = 0
        current = current + 1 if flag else 0
        best = max(best, current)
        previous = stamp
    return {
        "min": float(ordered.min()),
        "p05": float(ordered.quantile(0.05)),
        "hours_below": int(below.sum()),
        "max_run": int(best),
        "n_hours": int(len(ordered)),
    }


def duration_masks(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    info = events[["event_id", "t0"]].drop_duplicates("event_id").copy()
    info["t0"] = pd.to_datetime(info["t0"])
    lookup = dict(zip(info["event_id"].astype(str), info["t0"], strict=False))
    cache = {}
    window_dir = RAW / "usgs" / "iv_window"
    rows = []
    left = pairs[["station_id", "dtf_id", "control_id"]].copy()
    left["station_id"] = left["station_id"].astype(str)
    for rec in left.itertuples(index=False):
        dtf_id, control_id = str(rec.dtf_id), str(rec.control_id)
        for event_id in (dtf_id, control_id):
            if event_id in cache:
                continue
            path = window_dir / f"{event_id.split('_')[0]}_{event_id}.rdb.gz"
            cache[event_id] = _offset_series(path, lookup.get(event_id)) if path.exists() else pd.Series(dtype=float)
        dtf, control = cache[dtf_id], cache[control_id]
        if dtf.empty or control.empty:
            continue
        common = dtf.index.intersection(control.index)
        both_80 = int(len(dtf) >= 0.8 * 168 and len(control) >= 0.8 * 168)
        dtf_m, control_m = _duration_metrics(dtf), _duration_metrics(control)
        dtf_c, control_c = _duration_metrics(dtf.loc[common]), _duration_metrics(control.loc[common])
        rows.append(
            {
                "station_id": rec.station_id,
                "both_80": both_80,
                "common_hours": int(len(common)),
                "p05_diff": dtf_m["p05"] - control_m["p05"],
                "hours_diff": dtf_m["hours_below"] - control_m["hours_below"],
                "run_diff": dtf_m["max_run"] - control_m["max_run"],
                "p05_80": dtf_m["p05"] - control_m["p05"] if both_80 else np.nan,
                "hours_80": dtf_m["hours_below"] - control_m["hours_below"] if both_80 else np.nan,
                "run_80": dtf_m["max_run"] - control_m["max_run"] if both_80 else np.nan,
                "p05_common": dtf_c["p05"] - control_c["p05"] if len(common) >= 24 else np.nan,
                "hours_common": dtf_c["hours_below"] - control_c["hours_below"] if len(common) >= 24 else np.nan,
                "run_common": dtf_c["max_run"] - control_c["max_run"] if len(common) >= 24 else np.nan,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"estimated": False}
    frame.to_csv(TABLES / "iv_duration_masks.csv", index=False)
    out = {
        "estimated": True,
        "rule": "A missing hour ends a consecutive run. Hours are offsets from the flood anchor in the timestamp stored by NWIS. A daylight-saving gap therefore breaks a run, and a repeated clock hour is kept once.",
        "n_pairs": int(len(frame)),
        "n_sites": int(frame["station_id"].nunique()),
    }
    n_boot = int(cfg["bootstrap"]["n_site"])
    for i, column in enumerate(("p05_diff", "hours_diff", "run_diff", "p05_80", "hours_80", "run_80", "p05_common", "hours_common", "run_common")):
        part = frame.dropna(subset=[column])
        if part["station_id"].nunique() < 8:
            out[column] = {"n_pairs": int(len(part)), "n_sites": int(part["station_id"].nunique())}
            continue
        out[column] = _cluster_interval(part, column, n_boot, int(cfg["seed"]) + 500 + i)
    return out


def joint_soil(events: pd.DataFrame, cfg: dict) -> dict:
    joined = _soil_anomaly(events)
    if joined.empty:
        return {"estimated": False}
    land = pd.read_parquet(PROCESSED / "basin_year.parquet")
    land["station_id"] = _key(land["station_id"])
    land["year"] = land["year"].astype(int)
    joined["station_id"] = _key(joined["station_id"])
    joined["year"] = joined["year"].astype(int)
    joined = joined.merge(land[["station_id", "year", "crop_frac"]], on=["station_id", "year"], how="left")
    frame = _design(joined)
    frame["W_crop_frac"] = frame["W"] * frame["crop_frac"]
    frame["W_soil"] = frame["W"] * frame["ante"]
    frame["crop_soil"] = frame["crop_frac"] * frame["ante"]
    frame["W_crop_soil"] = frame["W"] * frame["crop_soil"]
    columns = [*_base_columns(), "crop_frac", "ante", "W_crop_frac", "W_soil", "crop_soil", "W_crop_soil"]
    seed = int(cfg["seed"]) + 541
    model = bootstrap_within(frame, "B7", columns, int(cfg["bootstrap"]["n_site"]), seed)
    return {**_pack(model, ["crop_frac", "ante", "W_crop_frac", "W_soil", "crop_soil", "W_crop_soil"]), "seed": seed}


def inclusive_catalog() -> dict:
    path = TABLES / "station_catalog.csv"
    catalog = pd.read_csv(path, dtype={"station_id": str})
    catalog["catalog_joint_overlap_days_inclusive"] = pd.to_numeric(catalog["catalog_joint_overlap_days"], errors="coerce") + 1
    catalog.to_csv(path, index=False)
    values = catalog["catalog_joint_overlap_days_inclusive"].dropna()
    return {"n": int(len(catalog)), "shortest_inclusive_days": None if values.empty else int(values.min())}


def _screen_state(state: str, cfg: dict) -> dict:
    try:
        response = requests.get(
            "https://waterservices.usgs.gov/nwis/site/",
            params={
                "format": "rdb",
                "stateCd": state,
                "siteType": "ST",
                "siteStatus": "all",
                "seriesCatalogOutput": "true",
                "outputDataTypeCd": "dv",
                "parameterCd": "00060,00300,00010",
            },
            headers={"User-Agent": "hydro-whiplash-research (academic reproducibility; public NWIS)"},
            timeout=90,
        )
    except requests.RequestException as exc:
        return {"state": state, "status": "error", "detail": str(exc)[:180]}
    if response.status_code != 200:
        return {"state": state, "status": int(response.status_code)}
    lines = [line for line in response.text.splitlines() if line.strip() and not line.startswith("#")]
    if len(lines) < 3:
        return {"state": state, "status": 200, "n_rows": 0}
    header = lines[0].split("\t")
    frame = pd.read_csv(pd.io.common.StringIO("\n".join(lines[2:])), sep="\t", names=header, dtype=str)
    frame["site_no"] = frame["site_no"].map(canon_site) if "site_no" in frame.columns else frame.get("site_no")
    frame["parm_cd"] = frame["parm_cd"].astype(str).str.zfill(5)
    frame["stat_cd"] = frame["stat_cd"].astype(str).str.zfill(5)
    frame["begin_date"] = pd.to_datetime(frame["begin_date"], errors="coerce")
    frame["end_date"] = pd.to_datetime(frame["end_date"], errors="coerce")
    frame["count_nu"] = pd.to_numeric(frame["count_nu"], errors="coerce").fillna(0)
    daily = frame[frame["data_type_cd"].astype(str).str.strip().eq("dv")]
    pieces = []
    for parm, label in (("00060", "q"), ("00300", "do"), ("00010", "tw")):
        part = daily[(daily["parm_cd"] == parm) & (daily["stat_cd"] == "00003")].copy()
        part = part.sort_values(["count_nu", "begin_date"], ascending=[False, True]).drop_duplicates("site_no")
        pieces.append(part.set_index("site_no")[["begin_date", "end_date"]].rename(columns={"begin_date": f"{label}_begin", "end_date": f"{label}_end"}))
    merged = pieces[0].join(pieces[1], how="outer").join(pieces[2], how="outer")
    screen = cfg["screening"]
    ok = merged["q_begin"].notna() & merged["do_begin"].notna()
    ok &= merged["q_begin"] <= pd.Timestamp(screen["min_q_begin"])
    ok &= merged["q_end"] >= pd.Timestamp(screen["min_q_end"])
    do_years = [_overlap_years(b, e, "2010-01-01", "2025-12-31") for b, e in zip(merged["do_begin"], merged["do_end"], strict=False)]
    tw_years = [_overlap_years(b, e, "2010-01-01", "2025-12-31") for b, e in zip(merged["tw_begin"], merged["tw_end"], strict=False)]
    ok &= pd.Series(do_years, index=merged.index) >= float(screen["min_overlap_years"])
    ok &= pd.Series(tw_years, index=merged.index) >= float(screen["min_overlap_years"])
    return {
        "state": state,
        "status": 200,
        "n_sites_in_catalog_response": int(merged.index.nunique()),
        "n_passing_catalog_screen": int(ok.sum()),
        "passing_sites": [str(site) for site in merged.index[ok.fillna(False)][:30]],
        "note": "This is the catalog period-of-record screen only. The ten-water-year discharge baseline was not recomputed, and no site was added to the locked sample.",
    }


def main() -> None:
    logger = setup_logging("round3")
    cfg = load_config()
    events = pd.read_parquet(PROCESSED / "events.parquet")
    pairs = pd.read_parquet(PROCESSED / "matched_pairs.parquet")
    logger.info("Land-cover specification")
    land = land_cover_specification(events, cfg)
    logger.info("Flood windows")
    windows = flood_windows(events, pairs, cfg)
    logger.info("Spatial secondary")
    spatial = spatial_secondary(events, pairs, cfg)
    logger.info("Memory regression")
    memory = memory_regression(pairs, cfg)
    logger.info("Duration masks")
    duration = duration_masks(events, pairs, cfg)
    logger.info("Hierarchical soil interaction")
    soil = joint_soil(events, cfg)
    logger.info("Inclusive catalog span")
    catalog = inclusive_catalog()
    payload = {
        "land_cover": land,
        "windows": windows,
        "spatial": spatial,
        "memory": memory,
        "duration": duration,
        "soil_hierarchy": soil,
        "catalog": catalog,
    }
    write_json(TABLES / "round3.json", payload)
    logger.info("State catalog audit")
    payload["states"] = {"RI": _screen_state("RI", cfg), "VT": _screen_state("VT", cfg), "added_to_locked_sample": False}
    write_json(TABLES / "round3.json", payload)
    logger.info("Round 3 written")


if __name__ == "__main__":
    main()
