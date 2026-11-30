"""Final estimates, written to results/tables/final_results.json and .csv.

Each estimand that is reported in more than one place is computed here once,
with a fixed seed. The locked matched contrast, its spatial-block intervals,
and the sensitivity grid are copied from the stage that produced them; nothing
here re-matches events or changes a threshold.

Per-pair hourly metrics are rebuilt from the raw instantaneous files when
data/raw/usgs/iv_window exists; otherwise they are read from
results/tables/hourly_pair_metrics.csv, so every estimate can be reproduced
from the published derived tables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from finish_revision import _cluster_interval, _key, _read_iv_do
from round3 import _base_columns, _block_mean, _duration_metrics, _huc4_map, _land_frame, _vif, flood_windows, joint_soil
from stats_analysis import within_coefficients
from utils import PROCESSED, RAW, TABLES, load_config, read_json, setup_logging, write_json

HOURS_IN_WINDOW = 168
COMMON_MIN_HOURS = 24
HOURLY_PAIRS = TABLES / "hourly_pair_metrics.csv"
WINDOW_SOURCES = ("event window", "calendar year")
FIXED_EFFECT_FORMULA = (
    "B7 ~ W + peak percentile + flood duration + event water temperature + sin(doy) + cos(doy) + year"
)
# Must match the offsets in stats_analysis.py (fixed effects) and gages_modulation.py (crop_by_gap).
UPSTREAM_SEED_OFFSETS = {"fixed_effect_W": 11, "gap_by_crop": 43}


def _quantiles(values: np.ndarray) -> tuple[float | None, float | None]:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return None, None
    return float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))


def _boot_p(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return None
    return float(min(1.0, 2 * min(np.mean(finite <= 0), np.mean(finite >= 0))))


def _within_draws(frame: pd.DataFrame, y: str, cols: list[str], cluster: str, n_boot: int, seed: int):
    """Station fixed-effect coefficients with cluster-bootstrap draws.

    A resampled cluster gets new station labels, so a repeated cluster is
    demeaned as a separate station.
    """
    point, data = within_coefficients(frame.dropna(subset=[cluster]), y, cols)
    if not point:
        return {}, np.empty((0, len(cols))), data
    units = data[cluster].drop_duplicates().to_numpy()
    grouped = {unit: data[data[cluster].eq(unit)] for unit in units}
    rng = np.random.default_rng(seed)
    draws = np.full((n_boot, len(cols)), np.nan)
    for i in range(n_boot):
        parts = []
        for j, unit in enumerate(rng.choice(units, size=len(units), replace=True)):
            part = grouped[unit].copy()
            part["station_id"] = part["station_id"].astype(str) + f"__{j}"
            parts.append(part)
        coef, _ = within_coefficients(pd.concat(parts, ignore_index=True), y, cols)
        draws[i] = [coef.get(col, np.nan) for col in cols]
    return point, draws, data


def _terms(point: dict, draws: np.ndarray, cols: list[str], keep: set[str]) -> dict:
    out = {}
    for k, col in enumerate(cols):
        if col not in keep or col not in point:
            continue
        low, high = _quantiles(draws[:, k])
        out[col] = {"estimate": float(point[col]), "ci_low": low, "ci_high": high, "p": _boot_p(draws[:, k])}
    return out


def _within_model(frame, cols, keep, n_boot, seed, cluster="station_id", formula=""):
    point, draws, data = _within_draws(frame, "B7", cols, cluster, n_boot, seed)
    model = {
        "formula": formula,
        "interval": "station-cluster bootstrap" if cluster == "station_id" else f"{cluster} block bootstrap",
        "terms": _terms(point, draws, cols, keep),
        "n_events": int(len(data)),
        "n_dtf": int(data["W"].sum()),
        "n_stations": int(data["station_id"].nunique()),
        "n_blocks": int(data[cluster].nunique()),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
    return model, point, draws, data


def land_models(events: pd.DataFrame, cfg: dict) -> dict:
    n_boot = int(cfg["bootstrap"]["n_site"])
    seed = int(cfg["seed"])
    frame = _land_frame(events).merge(_huc4_map(), on="station_id", how="left")
    base = _base_columns()
    keep = {"W", "crop_frac", "imperv_frac", "W_crop_frac", "W_imperv_frac", "W_crop_2011", "W_imperv_2011"}
    specs = {
        "hierarchical": (
            [*base, "crop_frac", "imperv_frac", "W_crop_frac", "W_imperv_frac"],
            FIXED_EFFECT_FORMULA + " + crop + impervious + W x crop + W x impervious; station fixed effects",
        ),
        "historical": (
            [*base, "W_crop_frac", "W_imperv_frac"],
            FIXED_EFFECT_FORMULA + " + W x crop + W x impervious; station fixed effects; no fraction main effects",
        ),
        "fixed_2011": (
            [*base, "W_crop_2011", "W_imperv_2011"],
            FIXED_EFFECT_FORMULA + " + W x crop(2011) + W x impervious(2011); station fixed effects",
        ),
    }
    out = {}
    stash = {}
    for name, (cols, formula) in specs.items():
        model, point, draws, data = _within_model(frame, cols, keep, n_boot, seed + 700, formula=formula)
        out[name] = model
        stash[name] = (cols, point, draws, data)
    cols, point, draws, data = stash["hierarchical"]
    focus = ["W_crop_frac", "W_imperv_frac"]
    pvals = [out["hierarchical"]["terms"][name]["p"] for name in focus]
    _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
    out["hierarchical"]["fdr_q"] = {name: float(q) for name, q in zip(focus, qvals, strict=True)}

    huc_model, *_ = _within_model(
        frame[frame["huc4"].notna()], cols, keep, n_boot, seed + 710, cluster="huc4",
        formula=specs["hierarchical"][1],
    )
    out["hierarchical_huc4"] = huc_model

    leave = []
    for code in sorted(data["huc02"].dropna().astype(str).unique()):
        held, held_data = within_coefficients(frame[frame["huc02"].astype(str).ne(code)], "B7", cols)
        if "W_crop_frac" in held:
            leave.append({
                "left_out_huc2": code,
                "estimate": float(held["W_crop_frac"]),
                "n_events": int(len(held_data)),
                "n_stations": int(held_data["station_id"].nunique()),
            })
    out["hierarchical_leave_one_huc2"] = leave

    shifts = {}
    for station in data["station_id"].drop_duplicates():
        held, _ = within_coefficients(frame[frame["station_id"].ne(station)], "B7", cols)
        if "W_crop_frac" in held:
            shifts[station] = float(held["W_crop_frac"])
    full = float(point["W_crop_frac"])
    ranked = sorted(shifts, key=lambda key: abs(shifts[key] - full), reverse=True)[:5]
    dropped_model, *_ = _within_model(
        frame[~frame["station_id"].isin(ranked)], cols, keep, n_boot, seed + 720,
        formula=specs["hierarchical"][1] + "; five most influential stations removed",
    )
    out["hierarchical_influence"] = {
        "leave_one_station_min": float(min(shifts.values())),
        "leave_one_station_max": float(max(shifts.values())),
        "dropped_stations": ranked,
        "without_five": dropped_model,
    }

    station_crop = data.groupby("station_id")["crop_frac"].mean()
    support = (float(station_crop.quantile(0.05)), float(station_crop.quantile(0.95)))
    imperv_mean = float(data["imperv_frac"].mean())
    grid = np.linspace(0.0, float(data["crop_frac"].max()), 81)
    index = {name: cols.index(name) for name in ("W", "W_crop_frac", "W_imperv_frac")}
    curve_draws = (
        draws[:, [index["W"]]]
        + draws[:, [index["W_crop_frac"]]] * grid[None, :]
        + draws[:, [index["W_imperv_frac"]]] * imperv_mean
    )
    curve = pd.DataFrame({
        "crop_frac": grid,
        "contrast": point["W"] + point["W_crop_frac"] * grid + point["W_imperv_frac"] * imperv_mean,
        "ci_low": np.nanquantile(curve_draws, 0.025, axis=0),
        "ci_high": np.nanquantile(curve_draws, 0.975, axis=0),
    })
    curve["inside_station_p05_p95"] = curve["crop_frac"].between(*support)
    curve.to_csv(TABLES / "crop_contrast_curve.csv", index=False)
    station_crop.rename("crop_frac").reset_index().to_csv(TABLES / "crop_station_fraction.csv", index=False)
    out["curve"] = {
        "model": "hierarchical",
        "impervious_fixed_at": imperv_mean,
        "station_crop_p05": support[0],
        "station_crop_p95": support[1],
        "event_crop_max": float(data["crop_frac"].max()),
        "n_grid": int(len(grid)),
        "file": "results/tables/crop_contrast_curve.csv",
    }
    return out


def _event_window(event_id: str, t0: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    station = event_id.split("_")[0]
    window_path = RAW / "usgs" / "iv_window" / f"{station}_{event_id}.rdb.gz"
    if window_path.exists() and window_path.stat().st_size > 80:
        series, source = _read_iv_do(window_path), "event window"
    else:
        year_path = RAW / "usgs" / "iv" / f"{station}_{t0.year}.rdb.gz"
        if not year_path.exists() or year_path.stat().st_size < 80:
            return pd.DataFrame(columns=["datetime", "do"]), "none"
        series, source = _read_iv_do(year_path), "calendar year"
    stop = t0 + pd.Timedelta(days=7)
    return series[(series["datetime"] >= t0) & (series["datetime"] < stop)], source


def _hourly(series: pd.DataFrame, t0: pd.Timestamp) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float)
    hourly = series.assign(hour=series["datetime"].dt.floor("h")).groupby("hour")["do"].mean()
    offsets = ((hourly.index - t0).total_seconds() // 3600).astype(int)
    aligned = pd.Series(hourly.to_numpy(), index=offsets)
    return aligned[~aligned.index.duplicated(keep="first")].sort_index()


def _hourly_pairs(events: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    info = events[["event_id", "t0"]].drop_duplicates("event_id").copy()
    lookup = dict(zip(info["event_id"].astype(str), pd.to_datetime(info["t0"]), strict=False))
    cache: dict[str, tuple] = {}
    rows = []
    for rec in pairs[["station_id", "dtf_id", "control_id"]].itertuples(index=False):
        members = []
        for event_id in (str(rec.dtf_id), str(rec.control_id)):
            if event_id not in cache:
                t0 = pd.Timestamp(lookup[event_id])
                raw, source = _event_window(event_id, t0)
                cache[event_id] = (raw, _hourly(raw, t0), source)
            members.append(cache[event_id])
        (dtf_raw, dtf, dtf_source), (control_raw, control, control_source) = members
        if dtf.empty or control.empty:
            continue
        dtf_m, control_m = _duration_metrics(dtf), _duration_metrics(control)
        both_80 = len(dtf) >= 0.8 * HOURS_IN_WINDOW and len(control) >= 0.8 * HOURS_IN_WINDOW
        common = dtf.index.intersection(control.index)
        row = {
            "station_id": str(rec.station_id),
            "dtf_id": str(rec.dtf_id),
            "control_id": str(rec.control_id),
            "dtf_source": dtf_source,
            "control_source": control_source,
            "dtf_hours": int(len(dtf)),
            "control_hours": int(len(control)),
            "common_hours": int(len(common)),
            "both_80": bool(both_80),
            "raw_min_diff": float(dtf_raw["do"].min() - control_raw["do"].min()),
        }
        for metric, key in (("min", "min"), ("p05", "p05"), ("hours_below", "hours"), ("max_run", "run")):
            row[f"{key}_all"] = dtf_m[metric] - control_m[metric]
            row[f"{key}_80"] = dtf_m[metric] - control_m[metric] if both_80 else np.nan
        if len(common) >= COMMON_MIN_HOURS:
            dtf_c, control_c = _duration_metrics(dtf.loc[common]), _duration_metrics(control.loc[common])
            for metric, key in (("min", "min"), ("p05", "p05"), ("hours_below", "hours"), ("max_run", "run")):
                row[f"{key}_common"] = dtf_c[metric] - control_c[metric]
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["station_key"] = _key(frame["station_id"])
    return frame.merge(_huc4_map().rename(columns={"station_id": "station_key"}), on="station_key", how="left")


def _read_hourly_pairs() -> pd.DataFrame:
    text = ["station_id", "dtf_id", "control_id", "dtf_source", "control_source", "station_key", "huc4"]
    return pd.read_csv(
        HOURLY_PAIRS,
        dtype={**{name: str for name in text}, "both_80": bool},
        float_precision="round_trip",
    )


def hourly_metrics(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    n_boot = int(cfg["bootstrap"]["n_site"])
    seed = int(cfg["seed"])
    if (RAW / "usgs" / "iv_window").is_dir():
        frame = _hourly_pairs(events, pairs)
        frame.to_csv(HOURLY_PAIRS, index=False)
    else:
        frame = _read_hourly_pairs()
    windows = pd.concat(
        [
            frame[["dtf_id", "dtf_source"]].set_axis(["event_id", "source"], axis=1),
            frame[["control_id", "control_source"]].set_axis(["event_id", "source"], axis=1),
        ]
    ).drop_duplicates("event_id")
    sources = {name: int(windows["source"].eq(name).sum()) for name in WINDOW_SOURCES}
    columns = ["raw_min_diff"] + [f"{key}_{mask}" for mask in ("all", "80", "common") for key in ("min", "p05", "hours", "run")]
    out = {
        "rule": (
            "Approved instantaneous values inside days 0-6 of each window. Values sharing a clock hour, including the repeated "
            "hour when daylight saving time ends, are averaged into one hourly value. Hours are offsets from local midnight on "
            "the anchor day, so a run continues across midnight. A missing hour, including the skipped hour when daylight saving "
            "time starts, ends a run."
        ),
        "n_pairs": int(len(frame)),
        "n_stations": int(frame["station_id"].nunique()),
        "windows_by_source": sources,
        "coverage": {
            "dtf_hours_median": float(frame["dtf_hours"].median()),
            "dtf_hours_iqr": [float(frame["dtf_hours"].quantile(0.25)), float(frame["dtf_hours"].quantile(0.75))],
            "control_hours_median": float(frame["control_hours"].median()),
            "control_hours_iqr": [float(frame["control_hours"].quantile(0.25)), float(frame["control_hours"].quantile(0.75))],
            "pairs_both_80": int(frame["both_80"].sum()),
            "pairs_common_24": int(frame["min_common"].notna().sum()),
            "common_hours_median": float(frame.loc[frame["min_common"].notna(), "common_hours"].median()),
        },
        "station": {},
        "huc4": {},
    }
    for i, column in enumerate(columns):
        part = frame.dropna(subset=[column])
        out["station"][column] = _cluster_interval(part, column, n_boot, seed + 730 + i)
    for i, column in enumerate(("raw_min_diff", "min_all")):
        block = _block_mean(frame.dropna(subset=["huc4"]), column, "huc4", n_boot, seed + 760 + i)
        block["n_stations"] = block.pop("n_sites", None)
        out["huc4"][column] = block
    return out


def _pair_ols(use: pd.DataFrame, y: str, cols: list[str], cluster: str, n_boot: int, seed: int) -> dict:
    x = np.column_stack([np.ones(len(use)), use[cols].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(x, use[y].to_numpy(dtype=float), rcond=None)
    units = use[cluster].drop_duplicates().to_numpy()
    grouped = {unit: use[use[cluster].eq(unit)] for unit in units}
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(cols) + 1))
    for i in range(n_boot):
        sample = pd.concat([grouped[unit] for unit in rng.choice(units, size=len(units), replace=True)], ignore_index=True)
        sample_x = np.column_stack([np.ones(len(sample)), sample[cols].to_numpy(dtype=float)])
        draws[i], *_ = np.linalg.lstsq(sample_x, sample[y].to_numpy(dtype=float), rcond=None)
    terms = {}
    for k, name in enumerate(["intercept", *cols]):
        low, high = _quantiles(draws[:, k])
        terms[name] = {"estimate": float(beta[k]), "ci_low": low, "ci_high": high, "p": _boot_p(draws[:, k])}
    return {
        "interval": "station-cluster bootstrap" if cluster == "station_id" else f"{cluster} block bootstrap",
        "terms": terms,
        "n_pairs": int(len(use)),
        "n_stations": int(use["station_id"].nunique()),
        "n_blocks": int(len(units)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def memory_models(pairs: pd.DataFrame, cfg: dict) -> dict:
    n_boot = int(cfg["bootstrap"]["n_site"])
    seed = int(cfg["seed"])
    use = pairs.dropna(subset=["diff_B7", "gap_days", "drought_days", "deficit_mm", "dtf_q_peak_pct", "control_q_peak_pct"]).copy()
    use["station_id"] = use["station_id"].astype(str)
    use["gap_c"] = use["gap_days"] - use["gap_days"].mean()
    use["drought_c"] = use["drought_days"] - use["drought_days"].mean()
    use["deficit_c"] = np.log1p(use["deficit_mm"].clip(lower=0))
    use["deficit_c"] = use["deficit_c"] - use["deficit_c"].mean()
    use["peak_diff"] = use["dtf_q_peak_pct"] - use["control_q_peak_pct"]
    use["station_key"] = _key(use["station_id"])
    use = use.merge(_huc4_map().rename(columns={"station_id": "station_key"}), on="station_key", how="left")
    full = ["gap_c", "drought_c", "deficit_c", "peak_diff"]
    gap_only = ["gap_c", "peak_diff"]
    blocks = use.dropna(subset=["huc4"])
    formula_full = "diff_B7 ~ gap_c + drought_c + log1p(deficit)_c + peak_diff (pair-level OLS; centred predictors)"
    formula_gap = "diff_B7 ~ gap_c + peak_diff (pair-level OLS; centred predictors)"
    return {
        "full": {"formula": formula_full, **_pair_ols(use, "diff_B7", full, "station_id", n_boot, seed + 491)},
        "full_huc4": {"formula": formula_full, **_pair_ols(blocks, "diff_B7", full, "huc4", n_boot, seed + 771)},
        "gap_only": {"formula": formula_gap, **_pair_ols(use, "diff_B7", gap_only, "station_id", n_boot, seed + 772)},
        "gap_only_huc4": {"formula": formula_gap, **_pair_ols(blocks, "diff_B7", gap_only, "huc4", n_boot, seed + 773)},
        "vif": _vif(use, full),
        "centring_means": {
            "gap_days": float(use["gap_days"].mean()),
            "drought_days": float(use["drought_days"].mean()),
            "log1p_deficit_mm": float(np.log1p(use["deficit_mm"].clip(lower=0)).mean()),
        },
    }


def _soil(events: pd.DataFrame, cfg: dict) -> dict:
    packed = joint_soil(events, cfg)
    terms = {
        name: {"estimate": block.get("coefficient"), "ci_low": block.get("ci_low"), "ci_high": block.get("ci_high")}
        for name, block in (packed.get("terms") or {}).items()
    }
    return {
        "formula": FIXED_EFFECT_FORMULA + " + crop + soil + W x crop + W x soil + crop x soil + W x crop x soil; station fixed effects",
        "interval": "station-cluster bootstrap",
        "terms": terms,
        "n_events": packed.get("n"),
        "n_stations": packed.get("n_sites"),
        "seed": packed.get("seed"),
    }


def _contrast_table() -> dict:
    frame = pd.read_csv(TABLES / "effect_contrasts.csv")
    out = {}
    for row in frame.itertuples(index=False):
        out[row.name] = {
            "estimate": float(row.estimate),
            "ci_low": float(row.ci_low),
            "ci_high": float(row.ci_high),
            "n_pairs": int(row.n),
            "n_stations": int(row.n_sites),
            "interval": "station-cluster bootstrap",
        }
    return out


def _copied(stats: dict, rev: dict, round2: dict, finish: dict, base_seed: int) -> dict:
    primary = stats["primary"]
    spatial = round2.get("spatial", {})
    huc2 = spatial.get("huc2_block", {})
    huc4 = spatial.get("huc4_block", {})
    return {
        "primary": {
            "estimate": primary["event_weighted_mean"],
            "ci_low": primary["event_weighted_ci"][0],
            "ci_high": primary["event_weighted_ci"][1],
            "p": primary["event_p"],
            "n_pairs": primary["n_pairs"],
            "n_stations": primary["n_sites"],
            "n_unique_controls": primary["n_unique_controls"],
            "interval": "station-cluster bootstrap",
        },
        "primary_station_equal": {
            "estimate": primary["site_equal_mean"],
            "ci_low": primary["site_equal_ci"][0],
            "ci_high": primary["site_equal_ci"][1],
            "n_pairs": primary["n_pairs"],
            "n_stations": primary["n_sites"],
            "interval": "station-cluster bootstrap",
        },
        "primary_huc2": {**{k: huc2.get(k) for k in ("estimate", "ci_low", "ci_high", "n_blocks")}, "interval": "HUC2 block bootstrap"},
        "primary_huc4": {**{k: huc4.get(k) for k in ("estimate", "ci_low", "ci_high", "n_blocks")}, "interval": "HUC4 block bootstrap"},
        "primary_leave_one_huc2": spatial.get("leave_one_huc2", []),
        "region_equal_mean": spatial.get("region_equal_mean"),
        "weighted": {**round2.get("weighted_match", {}), "label": "observation-completeness weighting"},
        "coverage": rev.get("coverage_sensitivity", []),
        "ipw_unmatched": rev.get("ipw", {}),
        "fixed_effect_W": {
            "estimate": stats["fixed_effects"]["coefficients"]["W"],
            "ci_low": stats["fixed_effects"]["ci"]["W"][0],
            "ci_high": stats["fixed_effects"]["ci"]["W"][1],
            "n_events": stats["fixed_effects"]["n"],
            "n_stations": stats["fixed_effects"]["n_sites"],
            "formula": FIXED_EFFECT_FORMULA + "; station fixed effects",
            "seed": base_seed + UPSTREAM_SEED_OFFSETS["fixed_effect_W"],
        },
        "permutation": stats.get("permutation", {}),
        "placebo": stats.get("placebo", {}),
        "funnel": stats.get("funnel", {}),
        "control_reuse": rev.get("control_reuse", {}),
        "recovery": {
            "excursion_risk_difference": (round2.get("recovery") or {}).get("excursion_risk_difference"),
            "rmst_difference": (round2.get("recovery") or {}).get("rmst_difference"),
            "excursions": {k: (round2.get("recovery") or {}).get(k) for k in ("dtf_excursions", "control_excursions", "dtf_unique_events", "control_unique_events")},
            "rmst_corrected": rev.get("rmst_corrected", {}),
            "two_stage": rev.get("twostage", {}),
        },
        "raw_soil": finish.get("soil", {}),
        "antecedent": (round2.get("antecedent") or {}).get("models", {}),
        "crop_soil_correlation": (round2.get("antecedent") or {}).get("models", {}).get("crop_soil_correlation"),
        "chemistry": (finish.get("chemistry") or {}).get("analytes", []),
        "gages2": finish.get("gages2", {}),
        "spline": {**rev.get("spline", {}), **round2.get("spline_simultaneous", {})},
    }


def _flat(node, path: str, rows: list) -> None:
    if isinstance(node, dict):
        if "estimate" in node and isinstance(node.get("estimate"), (int, float)):
            rows.append({
                "key": path,
                "estimate": node.get("estimate"),
                "ci_low": node.get("ci_low"),
                "ci_high": node.get("ci_high"),
                "p": node.get("p"),
                "n": node.get("n_pairs", node.get("n_events", node.get("n"))),
                "n_stations": node.get("n_stations", node.get("n_sites")),
                "n_blocks": node.get("n_blocks"),
                "interval": node.get("interval"),
            })
        for key, value in node.items():
            if key in {"terms"} and isinstance(value, dict):
                meta = {k: node.get(k) for k in ("n_events", "n_pairs", "n_stations", "n_blocks", "interval")}
                for name, term in value.items():
                    _flat({**meta, **term}, f"{path}/{name}", rows)
            elif isinstance(value, (dict, list)):
                _flat(value, f"{path}/{key}" if path else key, rows)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            _flat(value, f"{path}[{i}]", rows)


def main() -> None:
    logger = setup_logging("final_results")
    cfg = load_config()
    events = pd.read_parquet(PROCESSED / "events.parquet")
    pairs = pd.read_parquet(PROCESSED / "matched_pairs.parquet")
    stats = read_json(TABLES / "stats_summary.json")
    rev = read_json(TABLES / "revision_summary.json")
    round2 = read_json(TABLES / "round2.json")
    finish = read_json(TABLES / "finish_revision.json")
    final = {
        "bootstrap": {"n_boot": int(cfg["bootstrap"]["n_site"]), "base_seed": int(cfg["seed"])},
        "copied": _copied(stats, rev, round2, finish, int(cfg["seed"])),
        "contrasts": _contrast_table(),
    }
    logger.info("Flood windows")
    final["flood_windows"] = flood_windows(events, pairs, cfg)
    logger.info("Hourly metrics")
    final["hourly"] = hourly_metrics(events, pairs, cfg)
    logger.info("Land-cover models")
    final["land"] = land_models(events, cfg)
    logger.info("Memory models")
    final["memory"] = memory_models(pairs, cfg)
    logger.info("Soil hierarchy")
    final["soil"] = _soil(events, cfg)
    gages = read_json(TABLES / "gages_modulation.json").get("crop_by_gap", {})
    final["memory"]["gap_by_crop"] = {
        "formula": "diff_B7 ~ gap_c + crop_c + gap_c x crop_c + peak_diff (pair-level OLS)",
        "interval": "station-cluster bootstrap",
        "terms": {
            name: {"estimate": gages["coefficients"][name], "ci_low": gages["ci"][name][0], "ci_high": gages["ci"][name][1]}
            for name in ("gap_c", "crop_c", "gap_crop", "peak_diff")
        },
        "n_pairs": gages.get("n"),
        "n_stations": gages.get("n_sites"),
        "seed": int(cfg["seed"]) + UPSTREAM_SEED_OFFSETS["gap_by_crop"],
    }
    write_json(TABLES / "final_results.json", final)
    rows: list = []
    _flat(final, "", rows)
    pd.DataFrame(rows).to_csv(TABLES / "final_results.csv", index=False)
    logger.info("Final results written: %d rows", len(rows))


if __name__ == "__main__":
    main()
