"""Build the discharge-defined event table and attach oxygen outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from events import (
    attach_outcomes,
    baseline_year_count,
    build_seasonal_reference,
    identify_events,
    seasonal_thresholds,
)
from utils import INTERIM, PROCESSED, load_config, setup_logging


def _season_name(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def _causal_state(index: pd.DatetimeIndex, low_runs: list[tuple[pd.Timestamp, pd.Timestamp]]) -> pd.DataFrame:
    low_len = np.zeros(len(index), dtype=np.int16)
    since = np.full(len(index), 999, dtype=np.int16)
    positions = {stamp: i for i, stamp in enumerate(index)}
    for start, end in low_runs:
        if start not in positions or end not in positions:
            continue
        a, b = positions[start], positions[end]
        for i, pos in enumerate(range(a, b + 1)):
            low_len[pos] = i + 1
            since[pos] = 0
        for pos in range(b + 1, len(index)):
            gap = pos - b
            if low_len[pos] > 0:
                break
            if gap < since[pos]:
                since[pos] = gap
    return pd.DataFrame({"low_len": low_len, "days_since_low": since}, index=index)


def build_event_table(cfg: dict | None = None) -> pd.DataFrame:
    logger = setup_logging("events")
    cfg = cfg or load_config()
    daily = pd.read_parquet(INTERIM / "station_day.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    periods = cfg["periods"]
    baseline = cfg["baseline"]
    event_cfg = cfg["events"]
    outcomes = cfg["outcomes"]
    screens = []
    event_frames = []
    feature_frames = []
    for station_id, group in daily.groupby("station_id", sort=True):
        group = group.sort_values("date").drop_duplicates("date").set_index("date")
        q = group["Q_m3s"]
        n_base = baseline_year_count(
            q, periods["baseline_start"], periods["baseline_end"], baseline["min_year_coverage"]
        )
        screen = {
            "station_id": str(station_id),
            "baseline_water_years": n_base,
            "baseline_ok": n_base >= baseline["min_water_years"],
            "drain_km2": group["drain_km2"].iloc[0] if "drain_km2" in group else np.nan,
            "huc02": group["huc02"].iloc[0] if "huc02" in group else "",
            "lat": group["lat"].iloc[0],
            "lon": group["lon"].iloc[0],
            "station_nm": group["station_nm"].iloc[0],
            "do_days_2010_2025": int(group.loc["2010-01-01":"2025-12-31", "DO_mean"].notna().sum())
            if len(group.loc["2010-01-01":"2025-12-31"])
            else 0,
        }
        if not screen["baseline_ok"]:
            screen["n_dtf"] = 0
            screen["n_control"] = 0
            screen["n_buffer"] = 0
            screen["n_b7"] = 0
            screens.append(screen)
            continue
        thresholds = seasonal_thresholds(
            q,
            periods["baseline_start"],
            periods["baseline_end"],
            window=baseline["doy_window"],
            min_points=baseline["min_quantile_points"],
        )
        nonextreme = q.notna() & thresholds["q20"].notna() & thresholds["q95"].notna() & q.gt(thresholds["q20"]) & q.le(thresholds["q95"])
        work = group.copy()
        work["DO_ref"] = build_seasonal_reference(
            work["DO_mean"],
            nonextreme,
            periods["reference_start"],
            periods["reference_end"],
            baseline["doy_window"],
            outcomes["reference_min_days"],
        )
        work["Csat_ref"] = build_seasonal_reference(
            work["Csat"],
            nonextreme,
            periods["reference_start"],
            periods["reference_end"],
            baseline["doy_window"],
            outcomes["reference_min_days"],
        )
        events = identify_events(
            q,
            thresholds,
            baseline_q=q.loc[periods["baseline_start"] : periods["baseline_end"]],
            area_km2=screen["drain_km2"],
            event_start=periods["event_start"],
            event_end=periods["event_end"],
            low_min_days=event_cfg["low_min_days"],
            merge_gap_days=event_cfg["merge_gap_days"],
            antecedent_days=event_cfg["antecedent_days"],
            whiplash_gap_max=event_cfg["whiplash_gap_max"],
            buffer_gap_max=event_cfg["buffer_gap_max"],
            doy_window=baseline["doy_window"],
            station_id=str(station_id),
        )
        if not events.empty:
            events = attach_outcomes(
                events,
                work,
                recovery_max_day=outcomes["recovery_max_day"],
                recovery_streak=outcomes["recovery_streak"],
                recovery_fraction=outcomes["recovery_fraction"],
                hypoxia_mgl=outcomes["hypoxia_mgl"],
                stress_mgl=outcomes["stress_mgl"],
            )
            events["huc02"] = screen["huc02"]
            events["drain_km2"] = screen["drain_km2"]
            events["lat"] = screen["lat"]
            events["lon"] = screen["lon"]
            events["station_nm"] = screen["station_nm"]
            events["warm_season"] = events["month"].isin([5, 6, 7, 8, 9, 10])
            events["season"] = events["month"].map(_season_name)
            event_frames.append(events)
            screen["n_dtf"] = int((events["event_type"] == "DtF").sum())
            screen["n_control"] = int((events["event_type"] == "control").sum())
            screen["n_buffer"] = int((events["event_type"] == "buffer").sum())
            screen["n_b7"] = int(events["B7"].notna().sum())
        else:
            screen["n_dtf"] = 0
            screen["n_control"] = 0
            screen["n_buffer"] = 0
            screen["n_b7"] = 0
        # Qualifying low-flow runs, recomputed with the same rule as identify_events.
        from events import true_runs

        low_flag = q.notna() & thresholds["q20"].notna() & q.le(thresholds["q20"])
        dry = []
        for start, end in true_runs(low_flag.fillna(False), event_cfg["low_min_days"]):
            if bool((q.loc[start:end] < thresholds.loc[start:end, "q20"]).any()):
                dry.append((start, end))
        state = _causal_state(q.index, dry)
        high = q.notna() & thresholds["q95"].notna() & q.gt(thresholds["q95"])
        feat = pd.DataFrame(
            {
                "station_id": str(station_id),
                "date": q.index,
                "Q_m3s": q.to_numpy(),
                "DO_mean": work["DO_mean"].to_numpy(),
                "DO_min": work["DO_min"].to_numpy(),
                "Tw_mean": work["Tw_mean"].to_numpy(),
                "Csat": work["Csat"].to_numpy(),
                "DO_ref": work["DO_ref"].to_numpy(),
                "Csat_ref": work["Csat_ref"].to_numpy(),
                "q20": thresholds["q20"].to_numpy(),
                "q95": thresholds["q95"].to_numpy(),
                "is_high": high.fillna(False).to_numpy(),
                "low_len": state["low_len"].to_numpy(),
                "days_since_low": state["days_since_low"].to_numpy(),
                "drain_km2": screen["drain_km2"],
                "huc02": screen["huc02"],
                "lat": screen["lat"],
                "lon": screen["lon"],
                "alt_m": work["alt_m"].iloc[0],
            }
        )
        keep_feat = (feat["date"] >= "2009-10-01") & (feat["date"] <= "2025-12-31")
        feature_frames.append(feat.loc[keep_feat])
        screens.append(screen)
        if len(screens) % 25 == 0:
            logger.info("Processed %s stations", len(screens))
    screening = pd.DataFrame(screens)
    events = pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    features = pd.concat(feature_frames, ignore_index=True) if feature_frames else pd.DataFrame()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    screening.to_parquet(PROCESSED / "station_screening.parquet", index=False)
    if not events.empty:
        events.to_parquet(PROCESSED / "events.parquet", index=False)
    if not features.empty:
        features.to_parquet(PROCESSED / "model_daily.parquet", index=False)
    logger.info(
        "Stations with baseline %s; DtF %s; control %s",
        int(screening["baseline_ok"].sum()) if len(screening) else 0,
        int((events["event_type"] == "DtF").sum()) if len(events) else 0,
        int((events["event_type"] == "control").sum()) if len(events) else 0,
    )
    return events


if __name__ == "__main__":
    build_event_table()
