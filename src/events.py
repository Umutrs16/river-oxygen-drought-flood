"""Seasonal flow thresholds and drought-to-flood event classification.

Events are identified from discharge only. Dissolved oxygen is attached later
and never decides whether an event is a drought-to-flood transition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from oxygen import flow_deficit_mm


def _doy_365(index: pd.DatetimeIndex) -> np.ndarray:
    """Map every date onto a non-leap climatological day, with 29 February using 28 February."""
    month = index.month.to_numpy()
    day = index.day.to_numpy()
    day = np.where((month == 2) & (day == 29), 28, day)
    stamped = pd.to_datetime({"year": np.full(len(index), 2001), "month": month, "day": day})
    return pd.DatetimeIndex(stamped).dayofyear.to_numpy()


def water_year(index: pd.DatetimeIndex) -> np.ndarray:
    years = index.year.to_numpy()
    months = index.month.to_numpy()
    return np.where(months >= 10, years + 1, years)


def baseline_year_count(q: pd.Series, start: str, end: str, min_coverage: float) -> int:
    idx = pd.date_range(start, end, freq="D")
    series = q.reindex(idx)
    wy = water_year(idx)
    ok = 0
    for year in np.unique(wy):
        mask = wy == year
        covered = float(series.loc[mask].notna().mean())
        if covered >= min_coverage:
            ok += 1
    return ok


def seasonal_thresholds(
    q: pd.Series,
    baseline_start: str,
    baseline_end: str,
    window: int = 15,
    min_points: int = 50,
    probs: tuple[float, ...] = (0.20, 0.40, 0.60, 0.80, 0.95),
) -> pd.DataFrame:
    """Circular day-of-year quantiles from the baseline discharge sample."""
    series = q.sort_index().astype(float)
    full_index = series.index
    base = series.loc[baseline_start:baseline_end].dropna()
    buckets: dict[int, list[float]] = {day: [] for day in range(1, 366)}
    if len(base):
        for day, value in zip(_doy_365(base.index), base.to_numpy(), strict=True):
            buckets[int(day)].append(float(value))
    names = [f"q{int(p * 100):02d}" for p in probs]
    table = {name: np.full(365, np.nan) for name in names}
    for day in range(1, 366):
        sample_parts = []
        for offset in range(-window, window + 1):
            wrapped = (day - 1 + offset) % 365 + 1
            if buckets[wrapped]:
                sample_parts.append(buckets[wrapped])
        if not sample_parts:
            continue
        sample = np.concatenate([np.asarray(part, dtype=float) for part in sample_parts])
        if sample.size < min_points:
            continue
        quantiles = np.quantile(sample, probs)
        for name, value in zip(names, quantiles, strict=True):
            table[name][day - 1] = value
    doy = _doy_365(full_index)
    frame = pd.DataFrame({name: values[doy - 1] for name, values in table.items()}, index=full_index)
    # Degenerate seasonal windows cannot support a low/high classification.
    if {"q20", "q95"}.issubset(frame.columns):
        bad = ~(frame["q20"] < frame["q95"])
        frame.loc[bad, :] = np.nan
    return frame


def true_runs(flag: pd.Series, min_len: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    flag = flag.fillna(False).astype(bool)
    if int(flag.sum()) == 0:
        return []
    group = flag.ne(flag.shift(fill_value=False)).cumsum()
    runs: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for _, segment in flag[flag].groupby(group[flag]):
        if len(segment) >= min_len:
            runs.append((segment.index[0], segment.index[-1]))
    return runs


def merge_high_flow_runs(
    runs: list[tuple[pd.Timestamp, pd.Timestamp]],
    q: pd.Series,
    q80: pd.Series,
    max_gap: int = 2,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if not runs:
        return []
    merged: list[list[pd.Timestamp]] = [[runs[0][0], runs[0][1]]]
    for start, end in runs[1:]:
        prev_end = merged[-1][1]
        gap_days = (start - prev_end).days - 1
        if 1 <= gap_days <= max_gap:
            gap_index = pd.date_range(prev_end + pd.Timedelta(days=1), start - pd.Timedelta(days=1), freq="D")
            gap_q = q.reindex(gap_index)
            gap_thr = q80.reindex(gap_index)
            if bool(gap_q.notna().all() and gap_thr.notna().all() and np.all(gap_q.to_numpy() > gap_thr.to_numpy())):
                merged[-1][1] = end
                continue
        merged.append([start, end])
    return [(start, end) for start, end in merged]


def _peak_percentile(peak: float, doy: int, baseline_q: pd.Series, window: int) -> float:
    if not np.isfinite(peak):
        return np.nan
    base = baseline_q.dropna()
    if base.empty:
        return np.nan
    base_doy = _doy_365(base.index)
    days = {(doy - 1 + offset) % 365 + 1 for offset in range(-window, window + 1)}
    sample = base.to_numpy()[np.isin(base_doy, list(days))]
    if sample.size == 0:
        return np.nan
    return float(np.mean(sample <= peak))


def identify_events(
    q: pd.Series,
    thresholds: pd.DataFrame,
    baseline_q: pd.Series,
    area_km2: float | None,
    event_start: str,
    event_end: str,
    low_min_days: int = 7,
    merge_gap_days: int = 2,
    antecedent_days: int = 90,
    whiplash_gap_max: int = 30,
    buffer_gap_max: int = 90,
    doy_window: int = 15,
    station_id: str = "",
) -> pd.DataFrame:
    """Classify high-flow events as drought-to-flood, buffer, or control floods."""
    frame = pd.concat([q.rename("Q"), thresholds], axis=1).sort_index()
    frame = frame.asfreq("D")
    q_series = frame["Q"]
    q20 = frame["q20"]
    q80 = frame["q80"]
    q95 = frame["q95"]
    low_flag = q_series.notna() & q20.notna() & q_series.le(q20)
    dry_runs = []
    for start, end in true_runs(low_flag, low_min_days):
        segment = q_series.loc[start:end]
        threshold = q20.loc[start:end]
        if bool((segment < threshold).any()):
            dry_runs.append((start, end))
    wet_runs = merge_high_flow_runs(
        true_runs(q_series.notna() & q95.notna() & q_series.gt(q95), 1),
        q_series,
        q80,
        merge_gap_days,
    )
    rows = []
    anchors = []
    for t0, t1 in wet_runs:
        if t0 < pd.Timestamp(event_start) or t0 > pd.Timestamp(event_end):
            continue
        prior_index = pd.date_range(t0 - pd.Timedelta(days=antecedent_days), t0 - pd.Timedelta(days=1), freq="D")
        prior = q_series.reindex(prior_index)
        if len(prior) != antecedent_days or bool(prior.isna().any()):
            clim = int(_doy_365(pd.DatetimeIndex([t0]))[0])
            rows.append(
                {
                    "station_id": station_id,
                    "t0": t0,
                    "t1": t1,
                    "event_type": "excluded",
                    "exclusion_reason": "incomplete_antecedent_q",
                    "eligible": False,
                    "drought_start": pd.NaT,
                    "drought_end": pd.NaT,
                    "gap_days": np.nan,
                    "drought_days": np.nan,
                    "deficit_mm": np.nan,
                    "q_peak": np.nan,
                    "q_peak_pct": np.nan,
                    "rise_m3s_d": np.nan,
                    "flood_days": int((t1 - t0).days) + 1,
                    "doy": clim,
                    "month": int(t0.month),
                    "year": int(t0.year),
                }
            )
            continue
        past = [(a, b) for a, b in dry_runs if b < t0 and b >= t0 - pd.Timedelta(days=buffer_gap_max)]
        recent = [(a, b) for a, b in past if 1 <= (t0 - b).days <= whiplash_gap_max]
        if recent:
            event_type = "DtF"
            dry_start, dry_end = max(recent, key=lambda item: item[1])
            gap_days = int((t0 - dry_end).days)
        elif past:
            event_type = "buffer"
            dry_start, dry_end = max(past, key=lambda item: item[1])
            gap_days = int((t0 - dry_end).days)
        else:
            event_type = "control"
            dry_start, dry_end, gap_days = pd.NaT, pd.NaT, np.nan
        peak_window = q_series.loc[t0:t1]
        peak = float(peak_window.max()) if peak_window.notna().any() else np.nan
        peak_day = peak_window.idxmax() if peak_window.notna().any() else t0
        q_before = q_series.get(t0 - pd.Timedelta(days=1), np.nan)
        days_to_peak = max(int((peak_day - t0).days), 1)
        rise = (peak - q_before) / days_to_peak if np.isfinite(peak) and np.isfinite(q_before) else np.nan
        if event_type == "control":
            drought_days = np.nan
            deficit = np.nan
        else:
            drought_days = int((dry_end - dry_start).days) + 1
            deficit = flow_deficit_mm(q_series.loc[dry_start:dry_end], q20.loc[dry_start:dry_end], area_km2)
        doy = int(_doy_365(pd.DatetimeIndex([t0]))[0])
        rows.append(
            {
                "station_id": station_id,
                "t0": t0,
                "t1": t1,
                "event_type": event_type,
                "exclusion_reason": "",
                "eligible": event_type in {"DtF", "control"},
                "drought_start": dry_start,
                "drought_end": dry_end,
                "gap_days": gap_days,
                "drought_days": drought_days,
                "deficit_mm": deficit,
                "q_peak": peak,
                "q_peak_pct": _peak_percentile(peak, doy, baseline_q, doy_window),
                "rise_m3s_d": rise,
                "flood_days": int((t1 - t0).days) + 1,
                "doy": doy,
                "month": int(t0.month),
                "year": int(t0.year),
            }
        )
        anchors.append(t0)
    events = pd.DataFrame(rows)
    if events.empty:
        return events
    anchor_series = pd.to_datetime(events["t0"])
    complex_flag = []
    for t0, reason in zip(anchor_series, events["exclusion_reason"], strict=True):
        if reason == "incomplete_antecedent_q" or pd.isna(t0):
            complex_flag.append(False)
            continue
        later = anchor_series[(anchor_series > t0) & (anchor_series <= t0 + pd.Timedelta(days=14))]
        complex_flag.append(bool(len(later) > 0))
    events["complex_event"] = complex_flag
    events["event_id"] = [
        f"{station_id}_{pd.Timestamp(t0).strftime('%Y%m%d')}" if pd.notna(t0) else f"{station_id}_na_{i}"
        for i, t0 in enumerate(events["t0"])
    ]
    return events


def build_seasonal_reference(
    values: pd.Series,
    eligible: pd.Series,
    start: str,
    end: str,
    window: int = 15,
    min_days: int = 15,
) -> pd.Series:
    """Circular day-of-year median of `values` on eligible baseline days."""
    mask = (values.index >= pd.Timestamp(start)) & (values.index <= pd.Timestamp(end))
    pool = values.loc[mask & eligible.reindex(values.index, fill_value=False) & values.notna()]
    buckets: dict[int, list[float]] = {day: [] for day in range(1, 366)}
    if len(pool):
        for day, value in zip(_doy_365(pool.index), pool.to_numpy(), strict=True):
            buckets[int(day)].append(float(value))
    medians = np.full(365, np.nan)
    for day in range(1, 366):
        parts = []
        for offset in range(-window, window + 1):
            wrapped = (day - 1 + offset) % 365 + 1
            if buckets[wrapped]:
                parts.extend(buckets[wrapped])
        if len(parts) >= min_days:
            medians[day - 1] = float(np.median(parts))
    doy = _doy_365(values.index)
    return pd.Series(medians[doy - 1], index=values.index, name="reference")


def attach_outcomes(
    events: pd.DataFrame,
    daily: pd.DataFrame,
    recovery_max_day: int = 14,
    recovery_streak: int = 3,
    recovery_fraction: float = 0.90,
    hypoxia_mgl: float = 2.0,
    stress_mgl: float = 5.0,
) -> pd.DataFrame:
    """Attach oxygen-deficit, saturation, hypoxia, and recovery fields."""
    if events.empty:
        return events.copy()
    out = events.copy()
    do = daily["DO_mean"]
    do_min = daily["DO_min"] if "DO_min" in daily else pd.Series(np.nan, index=daily.index)
    do_ref = daily["DO_ref"]
    csat = daily["Csat"] if "Csat" in daily else pd.Series(np.nan, index=daily.index)
    csat_ref = daily["Csat_ref"] if "Csat_ref" in daily else pd.Series(np.nan, index=daily.index)
    tw = daily["Tw_mean"] if "Tw_mean" in daily else pd.Series(np.nan, index=daily.index)
    records = []
    for row in out.itertuples(index=False):
        t0 = pd.Timestamp(row.t0)
        info = {
            "B7": np.nan,
            "S7": np.nan,
            "do_event": np.nan,
            "do_ref_event": np.nan,
            "csat_event": np.nan,
            "csat_ref_event": np.nan,
            "r_event": np.nan,
            "r_ref": np.nan,
            "dC": np.nan,
            "dCsat": np.nan,
            "dR": np.nan,
            "term_solubility": np.nan,
            "term_nonequilibrium": np.nan,
            "min_do_mean": np.nan,
            "min_do_min": np.nan,
            "hypoxia_days": np.nan,
            "stress_days": np.nan,
            "tw_event": np.nan,
            "recovery_day": np.nan,
            "recovery_observed": False,
            "recovery_censored": True,
            "censor_reason": "",
            "followup_day": np.nan,
        }
        if getattr(row, "exclusion_reason", "") == "incomplete_antecedent_q" or pd.isna(t0):
            records.append(info)
            continue
        idx7 = pd.date_range(t0, periods=7, freq="D")
        w_do = do.reindex(idx7)
        w_ref = do_ref.reindex(idx7)
        valid = w_do.notna() & w_ref.notna()
        if bool(valid.all()):
            info["B7"] = float(np.maximum(0.0, (w_ref - w_do)).sum())
            info["S7"] = float((w_do - w_ref).sum())
            info["do_event"] = float(w_do.mean())
            info["do_ref_event"] = float(w_ref.mean())
            info["min_do_mean"] = float(w_do.min())
            info["stress_days"] = int((w_do < stress_mgl).sum())
            w_min = do_min.reindex(idx7)
            if bool(w_min.notna().all()):
                info["min_do_min"] = float(w_min.min())
                info["hypoxia_days"] = int((w_min < hypoxia_mgl).sum())
            w_cs = csat.reindex(idx7)
            w_csr = csat_ref.reindex(idx7)
            if bool(w_cs.notna().all() and w_csr.notna().all() and np.all(w_cs.to_numpy() > 0) and np.all(w_csr.to_numpy() > 0)):
                c_event = float(w_do.mean())
                c_ref = float(w_ref.mean())
                cs_event = float(w_cs.mean())
                cs_ref = float(w_csr.mean())
                r_event = c_event / cs_event
                r_ref = c_ref / cs_ref
                d_c = c_event - c_ref
                d_cs = cs_event - cs_ref
                d_r = r_event - r_ref
                r_bar = 0.5 * (r_event + r_ref)
                cs_bar = 0.5 * (cs_event + cs_ref)
                info.update(
                    {
                        "csat_event": cs_event,
                        "csat_ref_event": cs_ref,
                        "r_event": r_event,
                        "r_ref": r_ref,
                        "dC": d_c,
                        "dCsat": d_cs,
                        "dR": d_r,
                        "term_solubility": r_bar * d_cs,
                        "term_nonequilibrium": cs_bar * d_r,
                    }
                )
        w_tw = tw.reindex(idx7)
        if bool(w_tw.notna().any()):
            info["tw_event"] = float(w_tw.mean())
        info.update(_recovery(do, do_ref, t0, recovery_max_day, recovery_streak, recovery_fraction))
        if bool(getattr(row, "complex_event", False)):
            later = pd.to_datetime(out.loc[out["station_id"].eq(getattr(row, "station_id", "")), "t0"])
            nxt = later[(later > t0) & (later <= t0 + pd.Timedelta(days=recovery_max_day))]
            if len(nxt):
                censor_at = int((nxt.min() - t0).days)
                if info["recovery_observed"] and info["recovery_day"] >= censor_at:
                    info["recovery_observed"] = False
                    info["recovery_day"] = np.nan
                info["recovery_censored"] = not info["recovery_observed"]
                info["censor_reason"] = "" if info["recovery_observed"] else "next_event"
                info["followup_day"] = censor_at
        records.append(info)
    extra = pd.DataFrame(records)
    return pd.concat([out.reset_index(drop=True), extra], axis=1)


def _recovery(do, do_ref, t0, max_day, streak, fraction) -> dict:
    last = max_day + streak - 1
    for day in range(0, max_day + 1):
        ok = True
        for step in range(streak):
            stamp = t0 + pd.Timedelta(days=day + step)
            if stamp not in do.index or pd.isna(do.loc[stamp]) or pd.isna(do_ref.loc[stamp]):
                ok = False
                break
            if do.loc[stamp] < fraction * do_ref.loc[stamp]:
                ok = False
                break
        if ok:
            return {
                "recovery_day": day,
                "recovery_observed": True,
                "recovery_censored": False,
                "censor_reason": "",
                "followup_day": day,
            }
    # Distinguish a fully observed non-recovery from a record that breaks early.
    horizon = pd.date_range(t0, periods=last + 1, freq="D")
    observed = do.reindex(horizon).notna() & do_ref.reindex(horizon).notna()
    if bool(observed.all()):
        return {
            "recovery_day": np.nan,
            "recovery_observed": False,
            "recovery_censored": True,
            "censor_reason": "not_recovered",
            "followup_day": max_day,
        }
    if bool(observed.any()):
        last_good = int(np.where(observed.to_numpy())[0].max())
        return {
            "recovery_day": np.nan,
            "recovery_observed": False,
            "recovery_censored": True,
            "censor_reason": "missing_do",
            "followup_day": min(last_good, max_day),
        }
    return {
        "recovery_day": np.nan,
        "recovery_observed": False,
        "recovery_censored": True,
        "censor_reason": "missing_do",
        "followup_day": 0,
    }
