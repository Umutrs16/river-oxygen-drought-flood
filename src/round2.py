"""Second-round checks that do not replace the locked matched contrast.

Pair-weighted recovery, the flood-increment contrast, instantaneous-frequency
checks, region-block resampling, and a soil-moisture anomaly interaction are
saved beside the original tables.
"""

from __future__ import annotations

import gzip
import io

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import SplineTransformer

from finish_revision import _cluster_interval, _key, _read_iv_do
from stats_analysis import _design, bootstrap_within, within_coefficients
from usgs_download import canon_site
from utils import PROCESSED, RAW, TABLES, load_config, setup_logging, write_json


def _catalog_table(stations: pd.Series) -> pd.DataFrame:
    catalog = pd.read_parquet(RAW / "usgs" / "series_catalog.parquet")
    catalog["site_no"] = catalog["site_no"].map(canon_site)
    catalog["parm_cd"] = catalog["parm_cd"].astype(str).str.strip().str.zfill(5)
    catalog["stat_cd"] = catalog["stat_cd"].astype(str).str.strip().str.zfill(5)
    catalog["begin_date"] = pd.to_datetime(catalog["begin_date"], errors="coerce")
    catalog["end_date"] = pd.to_datetime(catalog["end_date"], errors="coerce")
    catalog["count_nu"] = pd.to_numeric(catalog["count_nu"], errors="coerce").fillna(0)
    daily = catalog[catalog["data_type_cd"].astype(str).str.strip().eq("dv")]
    window_start, window_end = pd.Timestamp("2010-01-01"), pd.Timestamp("2025-12-31")
    rows = []
    wanted = set(stations.astype(str))
    for parm, label in (("00300", "do"), ("00010", "tw")):
        part = daily[(daily["parm_cd"] == parm) & (daily["stat_cd"] == "00003")].copy()
        part = part.sort_values(["count_nu", "begin_date"], ascending=[False, True]).drop_duplicates("site_no")
        part = part[part["site_no"].isin(wanted)]
        for rec in part.itertuples(index=False):
            begin, end = rec.begin_date, rec.end_date
            left = max(begin, window_start) if pd.notna(begin) else pd.NaT
            right = min(end, window_end) if pd.notna(end) else pd.NaT
            overlap_days = (right - left).days if pd.notna(left) and pd.notna(right) and right >= left else np.nan
            rows.append(
                {
                    "station_id": rec.site_no,
                    f"{label}_catalog_start": None if pd.isna(begin) else str(pd.Timestamp(begin).date()),
                    f"{label}_catalog_end": None if pd.isna(end) else str(pd.Timestamp(end).date()),
                    f"{label}_catalog_overlap_days": None if pd.isna(overlap_days) else int(overlap_days),
                    f"{label}_catalog_overlap_days_inclusive": None if pd.isna(overlap_days) else int(overlap_days) + 1,
                    f"{label}_catalog_count": int(rec.count_nu),
                    "huc_cd": str(rec.huc_cd) if pd.notna(rec.huc_cd) else None,
                }
            )
    frame = pd.DataFrame(rows)
    do = frame.dropna(subset=["do_catalog_start"]) if "do_catalog_start" in frame.columns else frame.iloc[0:0]
    tw = frame.dropna(subset=["tw_catalog_start"]) if "tw_catalog_start" in frame.columns else frame.iloc[0:0]
    keep_do = [c for c in do.columns if c == "station_id" or c.startswith("do_") or c == "huc_cd"]
    keep_tw = [c for c in tw.columns if c == "station_id" or c.startswith("tw_")]
    merged = do[keep_do].merge(tw[keep_tw], on="station_id", how="outer")
    if "do_catalog_overlap_days" in merged.columns and "tw_catalog_overlap_days" in merged.columns:
        merged["catalog_joint_overlap_days"] = merged[["do_catalog_overlap_days", "tw_catalog_overlap_days"]].min(axis=1)
    return merged


def _pair_frame(events: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    daily = pd.read_parquet(PROCESSED / "model_daily.parquet", columns=["station_id", "date", "DO_mean", "DO_ref"])
    daily["station_id"] = daily["station_id"].astype(str)
    daily["date"] = pd.to_datetime(daily["date"])
    info = events[["event_id", "t0", "censor_reason"]].drop_duplicates("event_id").copy()
    info["t0"] = pd.to_datetime(info["t0"])
    left = pairs[["station_id", "dtf_id", "control_id"]].copy()
    left["station_id"] = left["station_id"].astype(str)
    left["pair"] = np.arange(len(left))
    pieces = []
    for role, column in (("DtF", "dtf_id"), ("control", "control_id")):
        block = left[["station_id", "pair", column]].rename(columns={column: "event_id"})
        block["role"] = role
        block = block.merge(info, on="event_id", how="inner")
        pieces.append(block)
    base = pd.concat(pieces, ignore_index=True)
    long_parts = []
    for lag in range(-7, 15):
        part = base.copy()
        part["lag"] = lag
        part["date"] = part["t0"] + pd.to_timedelta(lag, unit="D")
        long_parts.append(part)
    long = pd.concat(long_parts, ignore_index=True).merge(daily, on=["station_id", "date"], how="left")
    long["anomaly"] = long["DO_mean"] - long["DO_ref"]
    return long


def _rmst_area(sample: pd.DataFrame) -> float:
    if sample.empty:
        return np.nan
    survival = 1.0
    area = 0.0
    for day in range(0, 15):
        at_risk = int((sample["time"] >= day).sum())
        recovered = int(((sample["time"] == day) & sample["observed"]).sum())
        if at_risk > 0:
            survival *= 1 - recovered / at_risk
        if day < 14:
            area += survival
    return area


def recovery_weights(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    long = _pair_frame(events, pairs)
    records = []
    for (pair, role), group in long.groupby(["pair", "role"], sort=False):
        group = group.sort_values("lag")
        oxygen = group.set_index("lag")["DO_mean"]
        reference = group.set_index("lag")["DO_ref"]
        days = list(range(7))
        if any(day not in oxygen.index or not np.isfinite(oxygen.get(day)) or not np.isfinite(reference.get(day)) or reference.get(day) == 0 for day in days):
            continue
        ratio = np.array([oxygen.get(day) / reference.get(day) for day in days], dtype=float)
        stressed = bool(np.any(ratio < 0.9))
        observed = False
        elapsed = np.nan
        if stressed:
            deficit = np.array([oxygen.get(day) - reference.get(day) for day in range(7)], dtype=float)
            trough = int(np.nanargmin(deficit))
            found = None
            for day in range(trough, 15):
                if any(k not in oxygen.index for k in (day, day + 1, day + 2)):
                    continue
                sample_o = np.array([oxygen.get(day + k) for k in range(3)], dtype=float)
                sample_r = np.array([reference.get(day + k) for k in range(3)], dtype=float)
                if np.isfinite(sample_o).all() and np.isfinite(sample_r).all() and np.all(sample_o >= 0.9 * sample_r):
                    found = day - trough
                    break
            elapsed = 14 - trough if found is None else found
            observed = found is not None
        first = group.iloc[0]
        records.append(
            {
                "pair": int(pair),
                "role": role,
                "station_id": first["station_id"],
                "event_id": first["event_id"],
                "stressed": stressed,
                "time": elapsed,
                "observed": observed,
                "censor_reason": first["censor_reason"],
            }
        )
    frame = pd.DataFrame(records)
    frame.to_csv(TABLES / "recovery_pair_rows.csv", index=False)
    both = frame.pivot(index="pair", columns="role", values="stressed")
    both = both.dropna().reset_index()
    stations = frame.drop_duplicates("pair")[["pair", "station_id"]]
    both = both.merge(stations, on="pair", how="left")
    both["diff"] = both["DtF"].astype(float) - both["control"].astype(float)
    risk = _cluster_interval(both, "diff", int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 101)
    stressed = frame[frame["stressed"]].copy()
    sites = frame["station_id"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(int(cfg["seed"]) + 103)
    draws = np.empty(int(cfg["bootstrap"]["n_site"]))
    grouped = {site: stressed[stressed["station_id"].eq(site)] for site in sites}
    for i in range(len(draws)):
        chosen = rng.choice(sites, size=len(sites), replace=True)
        sample = pd.concat([grouped[site] for site in chosen if len(grouped[site])], ignore_index=True)
        draws[i] = _rmst_area(sample[sample["role"].eq("DtF")]) - _rmst_area(sample[sample["role"].eq("control")])
    finite = draws[np.isfinite(draws)]
    summary = {
        "weighting": "Each matched pair contributes one drought-to-flood row and one comparison row, so a reused comparison flood is counted once per pair.",
        "n_pair_rows": int(len(frame)),
        "n_complete_pairs": int(len(both)),
        "dtf_windows": int((frame["role"] == "DtF").sum()),
        "control_windows": int((frame["role"] == "control").sum()),
        "dtf_unique_events": int(frame.loc[frame["role"].eq("DtF"), "event_id"].nunique()),
        "control_unique_events": int(frame.loc[frame["role"].eq("control"), "event_id"].nunique()),
        "dtf_excursions": int(((frame["role"] == "DtF") & frame["stressed"]).sum()),
        "control_excursions": int(((frame["role"] == "control") & frame["stressed"]).sum()),
        "dtf_no_excursion_fraction": float((~frame.loc[frame["role"].eq("DtF"), "stressed"]).mean()),
        "control_no_excursion_fraction": float((~frame.loc[frame["role"].eq("control"), "stressed"]).mean()),
        "excursion_risk_difference": risk,
        "rmst_difference": {
            "estimate": float(_rmst_area(stressed[stressed["role"].eq("DtF")]) - _rmst_area(stressed[stressed["role"].eq("control")])),
            "ci_low": float(np.quantile(finite, 0.025)) if len(finite) else None,
            "ci_high": float(np.quantile(finite, 0.975)) if len(finite) else None,
            "n_dtf": int((stressed["role"] == "DtF").sum()),
            "n_control": int((stressed["role"] == "control").sum()),
        },
        "next_event_censor_rows": int((frame["censor_reason"].astype(str) == "next_event").sum()),
        "note": "The earlier 145 comparison excursions used each comparison flood once. That unique-event count is not the matched-pair weight.",
    }
    return summary


def flood_increment(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    long = _pair_frame(events, pairs)
    wide = long.pivot_table(index=["pair", "station_id", "lag"], columns="role", values="anomaly", aggfunc="first")
    wide = wide.dropna(subset=["DtF", "control"]).reset_index()
    wide["diff"] = wide["DtF"] - wide["control"]

    def window_mean(lags: list[int], name: str) -> pd.DataFrame:
        part = wide[wide["lag"].isin(lags)]
        counts = part.groupby("pair")["lag"].nunique()
        keep = counts[counts == len(lags)].index
        part = part[part["pair"].isin(keep)]
        return part.groupby(["pair", "station_id"], as_index=False)["diff"].mean().rename(columns={"diff": name})

    pre = window_mean([-3, -2, -1], "pre")
    flood = window_mean(list(range(7)), "flood")
    merged = pre.merge(flood, on=["pair", "station_id"], how="inner")
    merged["increment"] = merged["flood"] - merged["pre"]
    merged.to_csv(TABLES / "flood_increment_pairs.csv", index=False)
    out = {}
    for i, column in enumerate(("pre", "flood", "increment")):
        out[column] = _cluster_interval(merged, column, int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 110 + i)
    out["definition"] = "pre is the mean anomaly on days -3 to -1; flood is the mean on days 0 to 6; increment subtracts pre from flood. The reported values are drought-to-flood minus the paired comparison flood."
    return out


def _hourly_for_event(path) -> pd.Series:
    series = _read_iv_do(path)
    if series.empty:
        return pd.Series(dtype=float)
    series = series.copy()
    series["hour"] = series["datetime"].dt.floor("h")
    return series.groupby("hour")["do"].mean()


def _max_run(flags: np.ndarray) -> int:
    best = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        best = max(best, current)
    return best


def instantaneous_checks(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    info = events[["event_id", "t0"]].drop_duplicates("event_id").copy()
    info["t0"] = pd.to_datetime(info["t0"])
    info["event_id"] = info["event_id"].astype(str)
    lookup = info.set_index("event_id")["t0"].to_dict()
    hourly = {}
    window_dir = RAW / "usgs" / "iv_window"
    if not window_dir.exists():
        return {"estimated": False}
    for path in window_dir.glob("*.rdb.gz"):
        if path.stat().st_size < 80:
            continue
        stem = path.name[: -len(".rdb.gz")]
        station, _, remainder = stem.partition("_")
        event_id = remainder if remainder.startswith(station) else stem
        series = _hourly_for_event(path)
        start = lookup.get(event_id)
        if start is None or series.empty:
            continue
        stop = pd.Timestamp(start) + pd.Timedelta(days=7)
        window = series[(series.index >= pd.Timestamp(start)) & (series.index < stop)]
        if window.empty:
            continue
        flags = (window.to_numpy() < 5).astype(int)
        offset = ((window.index - pd.Timestamp(start)).total_seconds() // 3600).astype(int)
        aligned = pd.Series(window.to_numpy(), index=offset)
        aligned = aligned[~aligned.index.duplicated(keep="first")]
        hourly[event_id] = {
            "values": aligned,
            "min": float(window.min()),
            "p05": float(window.quantile(0.05)),
            "hours": int(len(window)),
            "hours_below_5": int(flags.sum()),
            "max_run_below_5": int(_max_run(flags.tolist())),
            "coverage": float(len(window) / (7 * 24)),
        }
    left = pairs[["station_id", "dtf_id", "control_id"]].copy()
    left["station_id"] = left["station_id"].astype(str)
    rows = []
    for rec in left.itertuples(index=False):
        dtf = hourly.get(str(rec.dtf_id))
        control = hourly.get(str(rec.control_id))
        if dtf is None or control is None:
            continue
        common = dtf["values"].index.intersection(control["values"].index)
        rows.append(
            {
                "station_id": rec.station_id,
                "min_diff": dtf["min"] - control["min"],
                "p05_diff": dtf["p05"] - control["p05"],
                "hours_below_diff": dtf["hours_below_5"] - control["hours_below_5"],
                "run_diff": dtf["max_run_below_5"] - control["max_run_below_5"],
                "both_80": int(dtf["coverage"] >= 0.8 and control["coverage"] >= 0.8),
                "common_hours": int(len(common)),
                "common_min_diff": float(dtf["values"].loc[common].min() - control["values"].loc[common].min()) if len(common) else np.nan,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"estimated": False}
    frame.to_csv(TABLES / "iv_pair_metrics.csv", index=False)
    out = {"estimated": True, "n_pairs_with_hourly": int(len(frame)), "n_sites": int(frame["station_id"].nunique())}
    for i, column in enumerate(("min_diff", "p05_diff", "hours_below_diff", "run_diff")):
        out[column] = _cluster_interval(frame, column, int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 130 + i)
    covered = frame[frame["both_80"].eq(1)]
    out["both_80"] = (
        _cluster_interval(covered, "min_diff", int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 140)
        if covered["station_id"].nunique() >= 8
        else {"n_pairs": int(len(covered)), "n_sites": int(covered["station_id"].nunique())}
    )
    shared = frame[frame["common_hours"] >= 24].dropna(subset=["common_min_diff"])
    out["common_hours"] = (
        _cluster_interval(shared, "common_min_diff", int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 141)
        if shared["station_id"].nunique() >= 8
        else {"n_pairs": int(len(shared)), "n_sites": int(shared["station_id"].nunique())}
    )
    return out


def spatial_checks(pairs: pd.DataFrame, events: pd.DataFrame, screening: pd.DataFrame, cfg: dict) -> dict:
    use = pairs.copy()
    use["station_id"] = _key(use["station_id"])
    if "huc02" not in use.columns:
        stations = screening.loc[screening["baseline_ok"], ["station_id", "huc02"]].copy()
        stations["station_id"] = _key(stations["station_id"])
        use = use.merge(stations, on="station_id", how="left")
    use["huc02"] = use["huc02"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)
    blocks = use.groupby("huc02")["diff_B7"].agg(["sum", "count"])
    block_ids = blocks.index.to_numpy()
    rng = np.random.default_rng(int(cfg["seed"]) + 151)
    draws = np.empty(int(cfg["bootstrap"]["n_site"]))
    for i in range(len(draws)):
        chosen = rng.choice(block_ids, size=len(block_ids), replace=True)
        draws[i] = float(blocks.loc[chosen, "sum"].sum() / blocks.loc[chosen, "count"].sum())
    leave = []
    for code, subset in use.groupby("huc02"):
        if subset["station_id"].nunique() < 8:
            continue
        reduced = use[use["huc02"] != code]
        leave.append(
            {
                "left_out": str(code),
                "n_pairs_removed": int(len(subset)),
                "estimate": float(reduced["diff_B7"].mean()),
                "n_pairs": int(len(reduced)),
                "n_sites": int(reduced["station_id"].nunique()),
            }
        )
    eligible = []
    for code, subset in use.groupby("huc02"):
        if subset["station_id"].nunique() >= 8:
            eligible.append(float(subset["diff_B7"].mean()))
    huc4_block = {"estimated": False}
    catalog_path = TABLES / "station_catalog.csv"
    if catalog_path.exists():
        catalog = pd.read_csv(catalog_path, dtype={"station_id": str})
        catalog["station_id"] = _key(catalog["station_id"])
        catalog["huc4"] = catalog["huc_cd"].astype(str).str.replace(r"\.0$", "", regex=True).str[:4]
        tagged = use.merge(catalog[["station_id", "huc4"]].drop_duplicates("station_id"), on="station_id", how="left")
        tagged = tagged[tagged["huc4"].notna()]
        blocks4 = tagged.groupby("huc4")["diff_B7"].agg(["sum", "count"])
        if len(blocks4) >= 8:
            ids4 = blocks4.index.to_numpy()
            rng4 = np.random.default_rng(int(cfg["seed"]) + 157)
            draws4 = np.empty(int(cfg["bootstrap"]["n_site"]))
            for i in range(len(draws4)):
                chosen = rng4.choice(ids4, size=len(ids4), replace=True)
                draws4[i] = float(blocks4.loc[chosen, "sum"].sum() / blocks4.loc[chosen, "count"].sum())
            huc4_block = {
                "estimated": True,
                "n_blocks": int(len(ids4)),
                "estimate": float(tagged["diff_B7"].mean()),
                "ci_low": float(np.quantile(draws4, 0.025)),
                "ci_high": float(np.quantile(draws4, 0.975)),
            }
    land = pd.read_parquet(PROCESSED / "basin_year.parquet")
    work = events[events["event_type"].isin(["DtF", "control"])].copy()
    work["station_id"] = _key(work["station_id"])
    work["year"] = work["year"].astype(int)
    land["station_id"] = _key(land["station_id"])
    land["year"] = land["year"].astype(int)
    work = work.merge(land[["station_id", "year", "crop_frac", "imperv_frac"]], on=["station_id", "year"], how="left")
    huc = screening[["station_id", "huc02"]].copy()
    huc["station_id"] = _key(huc["station_id"])
    huc["huc02"] = huc["huc02"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)
    work = work.merge(huc.drop_duplicates("station_id"), on="station_id", how="left")
    frame = _design(work)
    frame["W_crop_frac"] = frame["W"] * frame["crop_frac"]
    frame["W_imperv_frac"] = frame["W"] * frame["imperv_frac"]
    columns = ["W", "q_peak_pct", "flood_days", "tw_event", "sin_doy", "cos_doy", "year_c", "W_crop_frac", "W_imperv_frac"]
    point, data = within_coefficients(frame, "B7", columns)
    data = data.merge(huc.drop_duplicates("station_id"), on="station_id", how="left")
    crop_leave = []
    for code, index in data.groupby("huc02").groups.items():
        reduced = data.drop(index=index)
        coef, _ = within_coefficients(reduced, "B7", columns)
        if "W_crop_frac" in coef:
            crop_leave.append({"left_out": str(code), "coefficient": coef["W_crop_frac"]})
    return {
        "huc2_block": {
            "n_blocks": int(len(block_ids)),
            "estimate": float(use["diff_B7"].mean()),
            "ci_low": float(np.quantile(draws, 0.025)),
            "ci_high": float(np.quantile(draws, 0.975)),
        },
        "huc4_block": huc4_block,
        "leave_one_huc2": leave,
        "region_equal_mean": float(np.mean(eligible)) if eligible else None,
        "n_regions_in_equal_mean": int(len(eligible)),
        "crop_full": point.get("W_crop_frac"),
        "crop_leave_one_huc2": crop_leave,
    }


def _soil_anomaly(events: pd.DataFrame) -> pd.DataFrame:
    soil = pd.read_parquet(PROCESSED / "basin_soil_moisture.parquet")
    soil["station_id"] = _key(soil["station_id"])
    soil["date"] = pd.to_datetime(soil["date"])
    soil["mean"] = pd.to_numeric(soil["mean"], errors="coerce")
    soil = soil.dropna(subset=["mean"]).sort_values(["station_id", "date"])
    soil["doy"] = soil["date"].dt.dayofyear
    climatology = soil.groupby(["station_id", "doy"])["mean"].agg(["mean", "std"]).reset_index()
    soil = soil.merge(climatology, on=["station_id", "doy"], how="left", suffixes=("", "_clim"))
    scale = soil["std"].where(soil["std"] > 1e-6, np.nan)
    soil["anomaly"] = (soil["mean"] - soil["mean_clim"]) / scale
    soil["ante"] = soil.groupby("station_id")["anomaly"].transform(lambda values: values.rolling(30, min_periods=20).mean())
    soil["ante"] = soil.groupby("station_id")["ante"].shift(1)
    work = events[events["event_type"].isin(["DtF", "control"])].copy()
    work["station_id"] = _key(work["station_id"])
    work["t0"] = pd.to_datetime(work["t0"])
    pieces = []
    lookup = {station: group.sort_values("date") for station, group in soil.groupby("station_id")}
    for station, group in work.groupby("station_id"):
        series = lookup.get(station)
        if series is None:
            continue
        ordered = group.sort_values("t0")
        pieces.append(
            pd.merge_asof(
                ordered,
                series[["date", "ante"]],
                left_on="t0",
                right_on="date",
                direction="backward",
                tolerance=pd.Timedelta(days=2),
            )
        )
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def antecedent_models(events: pd.DataFrame, screening: pd.DataFrame, cfg: dict) -> dict:
    joined = _soil_anomaly(events)
    if joined.empty:
        return {"estimated": False}
    if "huc02" not in joined.columns:
        huc = screening[["station_id", "huc02"]].copy()
        huc["station_id"] = _key(huc["station_id"])
        joined = joined.merge(huc.drop_duplicates("station_id"), on="station_id", how="left")
    joined["huc02"] = joined["huc02"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)
    land = pd.read_parquet(PROCESSED / "basin_year.parquet")
    land["station_id"] = _key(land["station_id"])
    land["year"] = land["year"].astype(int)
    joined["year"] = joined["year"].astype(int)
    joined = joined.merge(land[["station_id", "year", "crop_frac"]], on=["station_id", "year"], how="left")
    frame = _design(joined)
    frame["east"] = frame["huc02"].isin(["02", "03", "04", "05"]).astype(float)
    frame["W_soil"] = frame["W"] * frame["ante"]
    frame["W_east"] = frame["W"] * frame["east"]
    frame["W_crop_frac"] = frame["W"] * frame["crop_frac"]
    frame["W_crop_soil"] = frame["W"] * frame["crop_frac"] * frame["ante"]
    base = ["W", "q_peak_pct", "flood_days", "tw_event", "sin_doy", "cos_doy", "year_c"]
    n_boot = int(cfg["bootstrap"]["n_site"])
    models = {}
    for name, extra, seed in (
        ("soil_anomaly", ["W_soil"], 161),
        ("east", ["W_east"], 163),
        ("crop_and_soil", ["W_crop_frac", "W_soil", "W_crop_soil"], 167),
    ):
        models[name] = bootstrap_within(frame, "B7", [*base, *extra], n_boot, int(cfg["seed"]) + seed)
    complete = frame.dropna(subset=["crop_frac", "ante"])
    models["crop_soil_correlation"] = float(complete["crop_frac"].corr(complete["ante"])) if len(complete) > 20 else None
    return {"estimated": True, "models": models, "n_events_with_anomaly": int(frame["ante"].notna().sum())}


def weighted_match(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    use = events[events["event_type"].isin(["DtF", "control"])].dropna(subset=["q_peak_pct", "flood_days", "drain_km2", "month", "B7"]).copy()
    use = use[use["drain_km2"] > 0]
    pool = events[events["event_type"].isin(["DtF", "control"])].dropna(subset=["q_peak_pct", "flood_days", "drain_km2", "month"]).copy()
    pool = pool[pool["drain_km2"] > 0]
    pool["observed"] = pool["B7"].notna().astype(int)
    design = np.column_stack(
        [
            pool["q_peak_pct"].to_numpy(),
            pool["flood_days"].to_numpy(),
            np.log(pool["drain_km2"].to_numpy()),
            np.sin(2 * np.pi * pool["month"].to_numpy() / 12),
            np.cos(2 * np.pi * pool["month"].to_numpy() / 12),
            pool["event_type"].eq("DtF").astype(float).to_numpy(),
        ]
    )
    design = (design - design.mean(axis=0)) / np.where(design.std(axis=0) < 1e-6, 1, design.std(axis=0))
    model = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    model.fit(design, pool["observed"].to_numpy())
    probability = np.clip(model.predict_proba(design)[:, 1], 0.05, 0.95)
    weights = pd.DataFrame({"event_id": pool["event_id"].to_numpy(), "probability": probability})
    left = pairs[["station_id", "dtf_id", "control_id", "diff_B7"]].copy()
    left = left.merge(weights.rename(columns={"event_id": "dtf_id", "probability": "p_dtf"}), on="dtf_id", how="left")
    left = left.merge(weights.rename(columns={"event_id": "control_id", "probability": "p_control"}), on="control_id", how="left")
    left = left.dropna(subset=["p_dtf", "p_control", "diff_B7"])
    left["station_id"] = left["station_id"].astype(str)
    left["weight"] = 0.5 * (pool["observed"].mean() / left["p_dtf"] + pool["observed"].mean() / left["p_control"])
    left["product"] = left["weight"] * left["diff_B7"]
    total = left["weight"].sum()
    point = float(left["product"].sum() / total)
    sums = left.groupby("station_id")["product"].sum()
    weight_sums = left.groupby("station_id")["weight"].sum()
    sites = sums.index.to_numpy()
    rng = np.random.default_rng(int(cfg["seed"]) + 173)
    draws = np.empty(int(cfg["bootstrap"]["n_site"]))
    for i in range(len(draws)):
        chosen = rng.choice(sites, size=len(sites), replace=True)
        draws[i] = float(sums.loc[chosen].sum() / weight_sums.loc[chosen].sum())
    effective = float(total**2 / np.sum(left["weight"] ** 2))
    return {
        "estimate": point,
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_pairs": int(len(left)),
        "n_sites": int(len(sites)),
        "weight_min": float(left["weight"].min()),
        "weight_median": float(left["weight"].median()),
        "weight_max": float(left["weight"].max()),
        "effective_n": effective,
        "probability_inputs": "standardized peak percentile, flood duration, log drainage area, month sine and cosine, and event type; probabilities clipped to 0.05-0.95 and stabilized by the mean observation rate",
        "note": "Probabilities were fit once. The interval resamples stations and does not refit the probability model. This is not the locked unweighted match.",
    }


def simultaneous_spline(pairs: pd.DataFrame, cfg: dict) -> dict:
    path = TABLES / "spline_gap.csv"
    if not path.exists():
        return {"estimated": False}
    use = pairs.dropna(subset=["diff_B7", "gap_days", "drought_days", "dtf_q_peak_pct", "control_q_peak_pct"]).copy()
    use["station_id"] = use["station_id"].astype(str)
    use["peak_diff"] = use["dtf_q_peak_pct"] - use["control_q_peak_pct"]
    features = use[["gap_days", "drought_days", "peak_diff"]].to_numpy(dtype=float)
    y = use["diff_B7"].to_numpy(dtype=float)
    gap = pd.read_csv(path)
    grid = gap["gap_days"].to_numpy(dtype=float)
    drought_median = float(use["drought_days"].median())

    def design(values: np.ndarray, transformer: SplineTransformer | None = None):
        maker = transformer or SplineTransformer(n_knots=4, degree=3, include_bias=False)
        basis = maker.fit_transform(values[:, :2]) if transformer is None else maker.transform(values[:, :2])
        return np.column_stack([basis, values[:, 2]]), maker

    matrix, maker = design(features)
    model = LinearRegression().fit(matrix, y)
    point_values = np.column_stack([grid, np.full(len(grid), drought_median), np.zeros(len(grid))])
    point = model.predict(design(point_values, maker)[0])
    sites = use["station_id"].drop_duplicates().to_numpy()
    grouped = {site: use[use["station_id"].eq(site)] for site in sites}
    rng = np.random.default_rng(int(cfg["seed"]) + 179)
    draws = []
    for _ in range(int(cfg["bootstrap"]["n_site"])):
        sample = pd.concat([grouped[site] for site in rng.choice(sites, size=len(sites), replace=True)], ignore_index=True)
        sample_x = sample[["gap_days", "drought_days", "peak_diff"]].to_numpy(dtype=float)
        sample_matrix, sample_maker = design(sample_x)
        sample_model = LinearRegression().fit(sample_matrix, sample["diff_B7"].to_numpy(dtype=float))
        draws.append(sample_model.predict(design(point_values, sample_maker)[0]))
    draws = np.vstack(draws)
    scale = draws.std(axis=0)
    scale = np.where(scale < 1e-8, np.nan, scale)
    student = np.nanmax(np.abs(draws - point) / scale, axis=1)
    critical = float(np.nanquantile(student, 0.95))
    gap["sim_low"] = point - critical * scale
    gap["sim_high"] = point + critical * scale
    gap.to_csv(path, index=False)
    above = gap[gap["sim_low"] > 0]
    return {
        "estimated": True,
        "critical_multiplier": critical,
        "n_knots": 4,
        "degree": 3,
        "grid_points_above_zero_simultaneous": int(len(above)),
        "simultaneous_interval_above_zero": None if above.empty else [float(above["gap_days"].min()), float(above["gap_days"].max())],
    }


def recheck_states() -> dict:
    found = {}
    for state in ("RI", "VT"):
        try:
            response = requests.get(
                "https://waterservices.usgs.gov/nwis/site/",
                params={"format": "rdb", "stateCd": state, "siteType": "ST", "siteStatus": "all", "hasDataTypeCd": "dv"},
                headers={"User-Agent": "hydro-whiplash-research (academic reproducibility; public NWIS)"},
                timeout=40,
            )
            found[state] = {"status": int(response.status_code), "bytes": len(response.content)}
        except requests.RequestException as exc:
            found[state] = {"status": "error", "detail": str(exc)[:180]}
    found["added_to_locked_sample"] = False
    return found


def main() -> None:
    logger = setup_logging("round2")
    cfg = load_config()
    events = pd.read_parquet(PROCESSED / "events.parquet")
    pairs = pd.read_parquet(PROCESSED / "matched_pairs.parquet")
    screening = pd.read_parquet(PROCESSED / "station_screening.parquet")
    logger.info("Catalog dates")
    catalog = _catalog_table(screening.loc[screening["baseline_ok"], "station_id"])
    catalog.to_csv(TABLES / "station_catalog.csv", index=False)
    logger.info("Pair-weighted recovery")
    recovery = recovery_weights(events, pairs, cfg)
    logger.info("Flood increment")
    increment = flood_increment(events, pairs, cfg)
    logger.info("Spatial blocks")
    spatial = spatial_checks(pairs, events, screening, cfg)
    logger.info("Instantaneous frequency checks")
    instantaneous = instantaneous_checks(events, pairs, cfg)
    logger.info("Soil anomaly and region interactions")
    antecedent = antecedent_models(events, screening, cfg)
    logger.info("Weighted matched sensitivity")
    weighted = weighted_match(events, pairs, cfg)
    logger.info("Simultaneous spline band")
    spline = simultaneous_spline(pairs, cfg)
    logger.info("State recheck")
    states = recheck_states()
    write_json(
        TABLES / "round2.json",
        {
            "recovery": recovery,
            "flood_increment": increment,
            "spatial": spatial,
            "instantaneous": instantaneous,
            "antecedent": antecedent,
            "weighted_match": weighted,
            "spline_simultaneous": spline,
            "state_recheck": states,
        },
    )
    logger.info("Round 2 written")


if __name__ == "__main__":
    main()
