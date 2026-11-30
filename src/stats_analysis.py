"""Matched event contrasts, saturation decomposition, recovery, and sensitivities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from events import attach_outcomes, build_seasonal_reference, identify_events, seasonal_thresholds
from matching import bootstrap_matched_effect, bootstrap_mean_difference, match_events, standardized_mean_difference
from utils import INTERIM, PROCESSED, TABLES, load_config, read_json, setup_logging, write_json

COVARIATES = ["q_peak_pct", "flood_days", "tw_event"]


def _design(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["W"] = out["event_type"].eq("DtF").astype(float)
    out["sin_doy"] = np.sin(2 * np.pi * out["doy"].astype(float) / 365.0)
    out["cos_doy"] = np.cos(2 * np.pi * out["doy"].astype(float) / 365.0)
    out["year_c"] = out["year"].astype(float) - 2017.0
    return out


def within_coefficients(df: pd.DataFrame, y: str, xcols: list[str]) -> tuple[dict, pd.DataFrame]:
    data = df.dropna(subset=[y, *xcols, "station_id"]).copy()
    if "W" in xcols:
        counts = data.groupby("station_id")["W"].nunique()
        data = data[data["station_id"].isin(counts[counts > 1].index)]
    if data.empty or data["station_id"].nunique() < 5:
        return {}, data
    means = data.groupby("station_id")[[y, *xcols]].transform("mean")
    y_dm = data[y].to_numpy() - means[y].to_numpy()
    x_dm = data[xcols].to_numpy() - means[xcols].to_numpy()
    beta, *_ = np.linalg.lstsq(x_dm, y_dm, rcond=None)
    return dict(zip(xcols, [float(v) for v in beta], strict=True)), data


def bootstrap_within(df: pd.DataFrame, y: str, xcols: list[str], n_boot: int, seed: int) -> dict:
    point, data = within_coefficients(df, y, xcols)
    if not point:
        return {"coefficients": {}, "ci": {}, "p": {}, "n": 0, "n_sites": 0}
    sites = data["station_id"].drop_duplicates().to_numpy()
    grouped = {site: data[data["station_id"] == site] for site in sites}
    rng = np.random.default_rng(seed)
    draws = {col: np.empty(n_boot) for col in xcols}
    for i in range(n_boot):
        chosen = rng.choice(sites, size=len(sites), replace=True)
        parts = []
        for j, site in enumerate(chosen):
            part = grouped[site].copy()
            part["station_id"] = f"{site}__{j}"
            parts.append(part)
        boot = pd.concat(parts, ignore_index=True)
        coef, _ = within_coefficients(boot, y, xcols)
        for col in xcols:
            draws[col][i] = coef.get(col, np.nan)
    ci, pval = {}, {}
    for col, values in draws.items():
        finite = values[np.isfinite(values)]
        ci[col] = [float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))] if len(finite) else [np.nan, np.nan]
        if len(finite):
            pval[col] = float(min(1.0, 2 * min(np.mean(finite <= 0), np.mean(finite >= 0))))
        else:
            pval[col] = np.nan
    return {"coefficients": point, "ci": ci, "p": pval, "n": int(len(data)), "n_sites": int(len(sites))}


def _fast_b7(events: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events
    do = daily["DO_mean"]
    ref = daily["DO_ref"]
    tw = daily["Tw_mean"]
    values = []
    for t0, reason in zip(pd.to_datetime(events["t0"]), events["exclusion_reason"], strict=True):
        if reason == "incomplete_antecedent_q" or pd.isna(t0):
            values.append((np.nan, np.nan))
            continue
        idx = pd.date_range(t0, periods=7, freq="D")
        w_do = do.reindex(idx)
        w_ref = ref.reindex(idx)
        w_tw = tw.reindex(idx)
        if bool(w_do.notna().all() and w_ref.notna().all()):
            values.append((float(np.maximum(0.0, w_ref - w_do).sum()), float(w_tw.mean()) if w_tw.notna().any() else np.nan))
        else:
            values.append((np.nan, float(w_tw.mean()) if w_tw.notna().any() else np.nan))
    out = events.copy()
    out["B7"] = [item[0] for item in values]
    out["tw_event"] = [item[1] for item in values]
    return out


def _events_for_definition(station_day: pd.DataFrame, screening: pd.DataFrame, cfg: dict, spec: dict) -> pd.DataFrame:
    periods = cfg["periods"]
    baseline = cfg["baseline"]
    frames = []
    eligible_stations = set(screening.loc[screening["baseline_ok"], "station_id"].astype(str))
    for station_id, group in station_day.groupby("station_id", sort=False):
        if str(station_id) not in eligible_stations:
            continue
        group = group.sort_values("date").drop_duplicates("date").set_index("date")
        q = group["Q_m3s"]
        if spec["kind"] == "fixed":
            base = q.loc[periods["baseline_start"] : periods["baseline_end"]].dropna()
            thresholds = pd.DataFrame(
                {
                    "q20": float(base.quantile(spec["low"])),
                    "q80": float(base.quantile(spec["merge"])),
                    "q95": float(base.quantile(spec["high"])),
                },
                index=q.index,
            )
        elif spec["kind"] == "monthly":
            base = q.loc[periods["baseline_start"] : periods["baseline_end"]].dropna()
            rows = []
            for stamp in q.index:
                sample = base[base.index.month == stamp.month]
                if len(sample) < 50:
                    rows.append((np.nan, np.nan, np.nan))
                else:
                    rows.append((float(sample.quantile(spec["low"])), float(sample.quantile(spec["merge"])), float(sample.quantile(spec["high"]))))
            thresholds = pd.DataFrame(rows, columns=["q20", "q80", "q95"], index=q.index)
        else:
            probs = sorted({spec["low"], spec["merge"], spec["high"]})
            raw = seasonal_thresholds(q, periods["baseline_start"], periods["baseline_end"], baseline["doy_window"], baseline["min_quantile_points"], tuple(probs))
            rename = {
                f"q{int(spec['low'] * 100):02d}": "q20",
                f"q{int(spec['merge'] * 100):02d}": "q80",
                f"q{int(spec['high'] * 100):02d}": "q95",
            }
            thresholds = raw.rename(columns=rename)[["q20", "q80", "q95"]]
            bad = ~(thresholds["q20"] < thresholds["q95"])
            thresholds.loc[bad, :] = np.nan
        nonextreme = q.notna() & thresholds["q20"].notna() & thresholds["q95"].notna() & q.gt(thresholds["q20"]) & q.le(thresholds["q95"])
        work = group.copy()
        work["DO_ref"] = build_seasonal_reference(
            work["DO_mean"], nonextreme, periods["reference_start"], periods["reference_end"], baseline["doy_window"], cfg["outcomes"]["reference_min_days"]
        )
        events = identify_events(
            q,
            thresholds,
            baseline_q=q.loc[periods["baseline_start"] : periods["baseline_end"]],
            area_km2=group["drain_km2"].iloc[0],
            event_start=periods["event_start"],
            event_end=periods["event_end"],
            low_min_days=spec["low_days"],
            merge_gap_days=cfg["events"]["merge_gap_days"],
            antecedent_days=cfg["events"]["antecedent_days"],
            whiplash_gap_max=spec["gap"],
            buffer_gap_max=90 if spec["gap"] < 90 else 90,
            doy_window=baseline["doy_window"],
            station_id=str(station_id),
        )
        if events.empty:
            continue
        events = _fast_b7(events, work)
        events["huc02"] = group["huc02"].iloc[0]
        events["season"] = events["month"].map(lambda m: "DJF" if m in (12, 1, 2) else "MAM" if m in (3, 4, 5) else "JJA" if m in (6, 7, 8) else "SON")
        events["warm_season"] = events["month"].isin([5, 6, 7, 8, 9, 10])
        frames.append(events)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _flat_effect(row: dict) -> dict:
    if "event_weighted_mean" in row:
        estimate = row.get("event_weighted_mean")
        interval = row.get("event_weighted_ci", [np.nan, np.nan])
    else:
        estimate = row.get("mean")
        interval = row.get("ci", [np.nan, np.nan])
    if not isinstance(interval, (list, tuple)) or len(interval) < 2:
        interval = [np.nan, np.nan]
    return {
        "name": row.get("name"),
        "estimate": estimate,
        "ci_low": interval[0],
        "ci_high": interval[1],
        "n": row.get("n", row.get("n_pairs")),
        "n_sites": row.get("n_sites"),
        "p": row.get("event_p", np.nan),
    }


def _effect_record(name: str, pairs: pd.DataFrame, n_boot: int, seed: int) -> dict:
    effect = bootstrap_matched_effect(pairs, n_boot=n_boot, seed=seed)
    effect.pop("event_boot", None)
    effect.pop("site_boot", None)
    effect["name"] = name
    return effect


def _balance_table(events: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    eligible = events[events["event_type"].isin(["DtF", "control"])].dropna(subset=["B7", *COVARIATES])
    mapping = {cov: (cov, f"dtf_{cov}", f"control_{cov}") for cov in COVARIATES}
    mapping["doy"] = ("doy", "doy_dtf", "doy_control")
    for cov, (raw, treated_col, control_col) in mapping.items():
        before = standardized_mean_difference(
            eligible.loc[eligible["event_type"].eq("DtF"), raw],
            eligible.loc[eligible["event_type"].eq("control"), raw],
        )
        after = np.nan
        if len(pairs) and treated_col in pairs and control_col in pairs:
            after = standardized_mean_difference(pairs[treated_col], pairs[control_col])
        rows.append(
            {
                "covariate": cov,
                "smd_before": before,
                "smd_after": after,
                "n_treated_before": int((eligible.event_type == "DtF").sum()),
                "n_pairs": int(len(pairs)),
            }
        )
    return pd.DataFrame(rows)


def _response_curves(pairs: pd.DataFrame, daily: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame()
    indexed = daily.set_index(["station_id", "date"])
    lags = list(range(-7, 15))
    rows = []
    for pair in pairs.itertuples(index=False):
        for label, t0 in (("DtF", pair.dtf_t0), ("control", pair.control_t0)):
            for lag in lags:
                stamp = pd.Timestamp(t0) + pd.Timedelta(days=lag)
                key = (pair.station_id, stamp)
                if key not in indexed.index:
                    continue
                rec = indexed.loc[key]
                if isinstance(rec, pd.DataFrame):
                    rec = rec.iloc[0]
                if pd.isna(rec["DO_mean"]) or pd.isna(rec["DO_ref"]):
                    continue
                rows.append(
                    {
                        "station_id": pair.station_id,
                        "event_type": label,
                        "lag": lag,
                        "anomaly": float(rec["DO_mean"] - rec["DO_ref"]),
                        "saturation_ratio": float(rec["DO_mean"] / rec["Csat"]) if pd.notna(rec["Csat"]) and rec["Csat"] > 0 else np.nan,
                        "ratio_anomaly": float(rec["DO_mean"] / rec["Csat"] - rec["DO_ref"] / rec["Csat_ref"])
                        if pd.notna(rec["Csat"]) and pd.notna(rec["Csat_ref"]) and rec["Csat"] > 0 and rec["Csat_ref"] > 0
                        else np.nan,
                    }
                )
    long = pd.DataFrame(rows)
    if long.empty:
        return long
    rng = np.random.default_rng(seed)
    sites = long["station_id"].drop_duplicates().to_numpy()
    out_rows = []
    for (event_type, lag), group in long.groupby(["event_type", "lag"]):
        site_means = group.groupby("station_id")["anomaly"].mean()
        ratio_means = group.groupby("station_id")["ratio_anomaly"].mean()
        boots = np.empty(n_boot)
        for i in range(n_boot):
            draw = rng.choice(site_means.index.to_numpy(), size=len(site_means), replace=True)
            boots[i] = float(site_means.loc[draw].mean())
        ratio_point = float(ratio_means.mean()) if ratio_means.notna().any() else np.nan
        out_rows.append(
            {
                "event_type": event_type,
                "lag": int(lag),
                "mean_anomaly": float(site_means.mean()),
                "ci_low": float(np.quantile(boots, 0.025)),
                "ci_high": float(np.quantile(boots, 0.975)),
                "mean_ratio_anomaly": ratio_point,
                "n_sites": int(site_means.size),
            }
        )
    return pd.DataFrame(out_rows)


def _recovery_table(events: pd.DataFrame, pairs: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Kaplan-Meier recovery using matched events and site-cluster intervals at day 14."""
    if pairs.empty:
        return pd.DataFrame()
    info = events[
        ["event_id", "recovery_day", "recovery_observed", "followup_day", "censor_reason"]
    ].drop_duplicates("event_id")
    rows = []
    for label, id_col in (("DtF", "dtf_id"), ("control", "control_id")):
        block = pairs[["station_id", id_col]].merge(info, left_on=id_col, right_on="event_id", how="inner")
        use = block[block["censor_reason"].ne("missing_do") | block["recovery_observed"].eq(True)].copy()
        use["time"] = np.where(use["recovery_observed"].astype(bool), use["recovery_day"], use["followup_day"])
        use = use[np.isfinite(use["time"].astype(float))].copy()
        use["observed"] = use["recovery_observed"].astype(bool)
        if use.empty or use["station_id"].nunique() < 2:
            continue
        curve = []
        for day in range(0, 15):
            at_risk = int((use["time"] >= day).sum())
            recovered = int(((use["time"] == day) & use["observed"]).sum())
            curve.append({"event_type": label, "day": day, "at_risk": at_risk, "recovered": recovered})
        curve_df = pd.DataFrame(curve)
        survival = 1.0
        surv_values = []
        for rec in curve:
            if rec["at_risk"] > 0:
                survival *= 1 - rec["recovered"] / rec["at_risk"]
            surv_values.append(survival)
        curve_df["survival"] = surv_values
        # Site bootstrap of the day-14 recovery probability.
        sites = use["station_id"].drop_duplicates().to_numpy()
        rng = np.random.default_rng(seed)
        stats = np.empty(n_boot)
        rmst = np.empty(n_boot)
        for i in range(n_boot):
            draw = rng.choice(sites, size=len(sites), replace=True)
            sample = pd.concat([use[use["station_id"] == site] for site in draw], ignore_index=True)
            survival_b = 1.0
            area = 0.0
            for day in range(0, 15):
                at_risk = int((sample["time"] >= day).sum())
                recovered = int(((sample["time"] == day) & sample["observed"]).sum())
                if at_risk > 0:
                    survival_b *= 1 - recovered / at_risk
                # RMST = sum_{k=0}^{13} P(T > k). Add the survival value after day k's events.
                if day < 14:
                    area += survival_b
            stats[i] = 1 - survival_b
            rmst[i] = area
        curve_df["recovery_probability_day14"] = 1 - surv_values[-1]
        curve_df["recovery_probability_ci_low"] = float(np.quantile(stats, 0.025))
        curve_df["recovery_probability_ci_high"] = float(np.quantile(stats, 0.975))
        curve_df["rmst_days"] = float(np.sum(surv_values[:-1]))
        curve_df["rmst_ci_low"] = float(np.quantile(rmst, 0.025))
        curve_df["rmst_ci_high"] = float(np.quantile(rmst, 0.975))
        rows.append(curve_df)
    return pd.concat(rows, ignore_index=True)


def _binned(pairs: pd.DataFrame, column: str, edges: list[float], n_boot: int, seed: int) -> pd.DataFrame:
    use = pairs.dropna(subset=[column, "dtf_B7"]).copy()
    use["bin"] = pd.cut(use[column], bins=edges, include_lowest=True)
    rows = []
    rng = np.random.default_rng(seed)
    for interval, group in use.groupby("bin", observed=False):
        if group.empty:
            continue
        sites = group["station_id"].drop_duplicates().to_numpy()
        point = float(group["dtf_B7"].mean())
        if len(sites) >= 8:
            stats = []
            sums = group.groupby("station_id")["dtf_B7"].sum()
            counts = group.groupby("station_id")["dtf_B7"].count()
            for _ in range(n_boot):
                draw = rng.choice(sites, size=len(sites), replace=True)
                stats.append(float(sums.loc[draw].sum() / counts.loc[draw].sum()))
            ci = [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))]
        else:
            ci = [np.nan, np.nan]
        rows.append({"bin": str(interval), "n_events": int(len(group)), "n_sites": int(len(sites)), "mean_B7": point, "ci_low": ci[0], "ci_high": ci[1]})
    return pd.DataFrame(rows)


def _permutation_test(events: pd.DataFrame, n_perm: int, seed: int) -> dict:
    use = events[events["event_type"].isin(["DtF", "control"])].dropna(subset=["B7", "season", "station_id"]).copy()
    use = use.reset_index(drop=True)
    if use.empty:
        return {}
    observed = float(use.loc[use["event_type"].eq("DtF"), "B7"].mean() - use.loc[use["event_type"].eq("control"), "B7"].mean())
    rng = np.random.default_rng(seed)
    labels = use["event_type"].to_numpy().copy()
    stats = np.empty(n_perm)
    grouped = [np.asarray(index, dtype=int) for index in use.groupby(["station_id", "season"]).indices.values()]
    for i in range(n_perm):
        shuffled = labels.copy()
        for idx in grouped:
            shuffled[idx] = rng.permutation(shuffled[idx])
        treated = use["B7"].to_numpy()[shuffled == "DtF"]
        control = use["B7"].to_numpy()[shuffled == "control"]
        stats[i] = float(treated.mean() - control.mean()) if len(treated) and len(control) else np.nan
    finite = stats[np.isfinite(stats)]
    pval = (np.sum(np.abs(finite) >= abs(observed)) + 1) / (len(finite) + 1)
    return {"observed_unmatched_difference": observed, "permutation_p": float(pval), "n_events": int(len(use)), "n_permutations": int(len(finite))}


def _placebo(daily: pd.DataFrame) -> dict:
    if daily.empty:
        return {}
    work = daily[(daily["date"] >= "2010-01-01") & (daily["date"] <= "2025-12-25")].copy()
    work = work.sort_values(["station_id", "date"])
    pieces = []
    for _, group in work.groupby("station_id", sort=False):
        deficit = (group["DO_ref"] - group["DO_mean"]).clip(lower=0)
        complete = group["DO_mean"].notna() & group["DO_ref"].notna()
        future = complete.iloc[::-1].rolling(7, min_periods=7).sum().iloc[::-1]
        b7 = deficit.iloc[::-1].rolling(7, min_periods=7).sum().iloc[::-1]
        group = group.copy()
        group["placebo_b7"] = b7.where(future.eq(7))
        pieces.append(group)
    full = pd.concat(pieces, ignore_index=True)
    mask = (
        full["date"].dt.day.eq(15)
        & full["Q_m3s"].notna()
        & full["q20"].notna()
        & full["q95"].notna()
        & full["Q_m3s"].gt(full["q20"])
        & full["Q_m3s"].le(full["q95"])
        & full["low_len"].eq(0)
        & ~full["is_high"].astype(bool)
        & full["placebo_b7"].notna()
    )
    placebo = full.loc[mask, "placebo_b7"]
    return {"n_placebo_days": int(mask.sum()), "mean_B7": float(placebo.mean()) if len(placebo) else np.nan}


def _funnel(screening: pd.DataFrame, events: pd.DataFrame, pairs: pd.DataFrame, n_candidates: int) -> dict:
    dtf = events[events["event_type"].eq("DtF")] if len(events) else pd.DataFrame()
    control = events[events["event_type"].eq("control")] if len(events) else pd.DataFrame()
    both = []
    if len(events):
        counts = events[events["event_type"].isin(["DtF", "control"])].groupby(["station_id", "event_type"]).size().unstack(fill_value=0)
        if {"DtF", "control"}.issubset(counts.columns):
            both = counts[(counts["DtF"] > 0) & (counts["control"] > 0)].index.tolist()
    huc = sorted(screening.loc[screening["baseline_ok"], "huc02"].dropna().astype(str).unique().tolist()) if len(screening) else []
    summary = {
        "n_candidates": n_candidates,
        "n_stations_screened": int(len(screening)),
        "n_baseline_ok": int(screening["baseline_ok"].sum()) if len(screening) else 0,
        "n_huc2_baseline": len(huc),
        "huc2_list": huc,
        "n_dtf": int(len(dtf)),
        "n_control": int(len(control)),
        "n_buffer": int(events["event_type"].eq("buffer").sum()) if len(events) else 0,
        "n_excluded_incomplete_q": int(events["exclusion_reason"].eq("incomplete_antecedent_q").sum()) if len(events) else 0,
        "n_dtf_with_b7": int(dtf["B7"].notna().sum()) if len(dtf) else 0,
        "n_control_with_b7": int(control["B7"].notna().sum()) if len(control) else 0,
        "n_stations_both_types": int(len(both)),
        "n_matched_pairs": int(len(pairs)),
        "n_matched_sites": int(pairs["station_id"].nunique()) if len(pairs) else 0,
    }
    summary["gates"] = {
        "stations_ge_100": summary["n_baseline_ok"] >= 100,
        "dtf_ge_300": summary["n_dtf"] >= 300,
        "huc2_ge_6": summary["n_huc2_baseline"] >= 6,
        "stations_both_types_ge_50": summary["n_stations_both_types"] >= 50,
    }
    return summary


def run_statistics(n_boot: int | None = None) -> dict:
    logger = setup_logging("stats")
    cfg = load_config()
    n_boot = n_boot or int(cfg["bootstrap"]["n_site"])
    events = pd.read_parquet(PROCESSED / "events.parquet")
    screening = pd.read_parquet(PROCESSED / "station_screening.parquet")
    daily = pd.read_parquet(PROCESSED / "model_daily.parquet")
    events["t0"] = pd.to_datetime(events["t0"])
    events["station_id"] = events["station_id"].astype(str)
    daily["date"] = pd.to_datetime(daily["date"])
    daily["station_id"] = daily["station_id"].astype(str)
    land_path = PROCESSED / "basin_year.parquet"
    if land_path.exists():
        land = pd.read_parquet(land_path)
        land["station_id"] = land["station_id"].astype(str)
        land["year"] = land["year"].astype(int)
        events["year"] = events["year"].astype(int)
        events = events.merge(land, on=["station_id", "year"], how="left")
    reg_path = PROCESSED / "regulation.parquet"
    if reg_path.exists():
        events = events.merge(pd.read_parquet(reg_path), on="station_id", how="left")
    analysis = _design(events)
    pairs = match_events(analysis, COVARIATES, cfg["matching"]["doy_window"], cfg["matching"]["caliper_logit_sd"])
    primary = _effect_record("primary_matched_B7", pairs, n_boot, cfg["seed"])
    logger.info("Primary matched pairs %s", primary.get("n_pairs"))
    TABLES.mkdir(parents=True, exist_ok=True)
    if len(pairs):
        pairs.drop(columns=[], errors="ignore").to_parquet(PROCESSED / "matched_pairs.parquet", index=False)
    balance = _balance_table(analysis, pairs)
    balance.to_csv(TABLES / "balance.csv", index=False)
    contrast_rows = [primary]
    for column, label in (
        ("diff_S7", "signed_7day_anomaly"),
        ("diff_dC", "mean_concentration_change"),
        ("diff_term_solubility", "solubility_component"),
        ("diff_term_nonequilibrium", "nonequilibrium_component"),
        ("diff_stress_days", "stress_days"),
        ("diff_min_do_mean", "minimum_daily_mean_do"),
    ):
        if column in pairs.columns:
            rec = bootstrap_mean_difference(pairs, column, n_boot, cfg["seed"] + 7)
            rec["name"] = label
            contrast_rows.append(rec)
    if "dtf_hypoxia_days" in pairs.columns:
        hypo = pairs.dropna(subset=["dtf_hypoxia_days", "control_hypoxia_days"]).copy()
        hypo["diff_hypoxia_any"] = (hypo["dtf_hypoxia_days"] > 0).astype(float) - (hypo["control_hypoxia_days"] > 0).astype(float)
        hypo["diff_stress_any"] = (hypo["dtf_stress_days"] > 0).astype(float) - (hypo["control_stress_days"] > 0).astype(float)
        for col, label in (("diff_hypoxia_any", "hypoxia_risk_difference"), ("diff_stress_any", "stress_risk_difference")):
            rec = bootstrap_mean_difference(hypo, col, n_boot, cfg["seed"] + 9)
            rec["name"] = label
            contrast_rows.append(rec)
    xcols = ["W", "q_peak_pct", "flood_days", "tw_event", "sin_doy", "cos_doy", "year_c"]
    fe = bootstrap_within(analysis[analysis["event_type"].isin(["DtF", "control"])], "B7", xcols, n_boot, cfg["seed"] + 11)
    interaction_terms = []
    inter_cols = xcols.copy()
    for term, source in (("crop_frac", "crop_frac"), ("imperv_frac", "imperv_frac"), ("regulated", "regulated")):
        if source in analysis.columns and analysis[source].notna().sum() > 50:
            analysis[f"W_{term}"] = analysis["W"] * analysis[source]
            inter_cols.append(f"W_{term}")
            interaction_terms.append(f"W_{term}")
    interaction = bootstrap_within(analysis[analysis["event_type"].isin(["DtF", "control"])], "B7", inter_cols, n_boot, cfg["seed"] + 13) if interaction_terms else {}
    memory = {}
    if len(pairs):
        memory["drought_days"] = _binned(pairs, "drought_days", [7, 14, 21, 31, 61, 400], min(n_boot, 400), cfg["seed"])
        memory["gap_days"] = _binned(pairs, "gap_days", [1, 8, 15, 22, 31], min(n_boot, 400), cfg["seed"])
        memory["drought_days"].to_csv(TABLES / "binned_drought_days.csv", index=False)
        memory["gap_days"].to_csv(TABLES / "binned_gap_days.csv", index=False)
    curves = _response_curves(pairs, daily, min(n_boot, 400), cfg["seed"])
    if len(curves):
        curves.to_csv(TABLES / "response_curves.csv", index=False)
    recovery = _recovery_table(events, pairs, min(n_boot, 400), cfg["seed"])
    if len(recovery):
        recovery.to_csv(TABLES / "recovery_km.csv", index=False)
    permutation = _permutation_test(analysis, int(cfg["bootstrap"]["n_permutation"]), cfg["seed"])
    placebo = _placebo(daily)
    # Family-wise error control for auxiliary contrasts and interactions.
    p_family = []
    if interaction:
        for term in interaction_terms:
            p_family.append((term, interaction["p"].get(term, np.nan)))
    for label in ("hypoxia_risk_difference", "stress_risk_difference"):
        rec = next((row for row in contrast_rows if row.get("name") == label), None)
        if rec and np.isfinite(rec.get("mean", np.nan)):
            # Two-sided bootstrap p from a fresh column is not stored; derive it only when CI excludes zero is not a p-value.
            pass
    pvals = [p for _, p in p_family if np.isfinite(p)]
    if pvals:
        reject, qvals, _, _ = multipletests(pvals, method="fdr_bh")
        fdr = {name: {"p": p, "q": float(q), "reject_0_05": bool(flag)} for (name, p), q, flag in zip([item for item in p_family if np.isfinite(item[1])], qvals, reject, strict=True)}
    else:
        fdr = {}
    from utils import RAW

    cand_path = RAW / "usgs" / "candidates.parquet"
    n_candidates = int(len(pd.read_parquet(cand_path))) if cand_path.exists() else int(screening["station_id"].nunique())
    funnel = _funnel(screening, events, pairs, n_candidates)
    pd.DataFrame(
        [
            {"step": "Candidate stations", "n": funnel["n_candidates"]},
            {"step": "Baseline discharge record", "n": funnel["n_baseline_ok"]},
            {"step": "Drought-to-flood events", "n": funnel["n_dtf"]},
            {"step": "Other high-flow events", "n": funnel["n_control"]},
            {"step": "Stations with both event types", "n": funnel["n_stations_both_types"]},
            {"step": "Matched pairs", "n": funnel["n_matched_pairs"]},
        ]
    ).to_csv(TABLES / "sample_funnel.csv", index=False)
    sensitivity = _sensitivities(analysis, pairs, cfg, min(n_boot, 400))
    pd.DataFrame([_flat_effect(row) for row in contrast_rows]).to_csv(TABLES / "effect_contrasts.csv", index=False)
    pd.DataFrame([_flat_effect(row) for row in sensitivity]).to_csv(TABLES / "sensitivity_effects.csv", index=False)
    summary = {
        "funnel": funnel,
        "primary": primary,
        "contrasts": contrast_rows,
        "fixed_effects": {"coefficients": fe.get("coefficients", {}), "ci": fe.get("ci", {}), "p": fe.get("p", {}), "n": fe.get("n", 0), "n_sites": fe.get("n_sites", 0)},
        "interactions": {"coefficients": interaction.get("coefficients", {}), "ci": interaction.get("ci", {}), "p": interaction.get("p", {}), "fdr": fdr, "n": interaction.get("n", 0)},
        "balance": balance.to_dict(orient="records"),
        "permutation": permutation,
        "placebo": placebo,
        "sensitivity": sensitivity,
        "gates_met": all(funnel["gates"].values()),
    }
    write_json(TABLES / "stats_summary.json", summary)
    logger.info("Statistics written; primary event-weighted B7 = %s", primary.get("event_weighted_mean"))
    return summary


def _sensitivities(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict, n_boot: int) -> list[dict]:
    logger = setup_logging("sensitivity")
    rows = []
    if len(pairs):
        cold = match_events(events[events["warm_season"].eq(False)], COVARIATES, cfg["matching"]["doy_window"], cfg["matching"]["caliper_logit_sd"])
        warm = match_events(events[events["warm_season"].eq(True)], COVARIATES, cfg["matching"]["doy_window"], cfg["matching"]["caliper_logit_sd"])
        simple = match_events(events[events["complex_event"].eq(False)], COVARIATES, cfg["matching"]["doy_window"], cfg["matching"]["caliper_logit_sd"])
        late = match_events(events[pd.to_datetime(events["t0"]) >= "2020-01-01"], COVARIATES, cfg["matching"]["doy_window"], cfg["matching"]["caliper_logit_sd"])
        for name, subset in (("warm_season", warm), ("cold_season", cold), ("exclude_complex", simple), ("events_after_2019", late)):
            rows.append(_effect_record(name, subset, n_boot, cfg["seed"]))
    # Alternate outcome windows use the stored daily series and the locked event set.
    daily = pd.read_parquet(PROCESSED / "model_daily.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    indexed = daily.set_index(["station_id", "date"])
    base = events[events["event_type"].isin(["DtF", "control"])].copy()
    for days, name in ((3, "window_0_2"), (10, "window_0_9"), (14, "window_0_13")):
        scores = []
        for row in base.itertuples(index=False):
            if getattr(row, "exclusion_reason", "") == "incomplete_antecedent_q":
                scores.append(np.nan)
                continue
            idx = pd.date_range(pd.Timestamp(row.t0), periods=days, freq="D")
            vals = []
            ok = True
            for stamp in idx:
                key = (row.station_id, stamp)
                if key not in indexed.index:
                    ok = False
                    break
                rec = indexed.loc[key]
                if isinstance(rec, pd.DataFrame):
                    rec = rec.iloc[0]
                if pd.isna(rec["DO_mean"]) or pd.isna(rec["DO_ref"]):
                    ok = False
                    break
                vals.append(max(0.0, float(rec["DO_ref"] - rec["DO_mean"])))
            scores.append(float(np.sum(vals)) if ok else np.nan)
        alt = base.copy()
        alt["B7"] = scores
        rows.append(_effect_record(name, match_events(alt, COVARIATES, cfg["matching"]["doy_window"], cfg["matching"]["caliper_logit_sd"]), n_boot, cfg["seed"]))
    station_day = pd.read_parquet(INTERIM / "station_day.parquet")
    screening = pd.read_parquet(PROCESSED / "station_screening.parquet")
    definitions = [
        {"name": "p10_p90", "kind": "seasonal", "low": 0.10, "high": 0.90, "merge": 0.80, "low_days": 7, "gap": 30},
        {"name": "p10_p95", "kind": "seasonal", "low": 0.10, "high": 0.95, "merge": 0.80, "low_days": 7, "gap": 30},
        {"name": "p25_p95", "kind": "seasonal", "low": 0.25, "high": 0.95, "merge": 0.80, "low_days": 7, "gap": 30},
        {"name": "dry_14", "kind": "seasonal", "low": 0.20, "high": 0.95, "merge": 0.80, "low_days": 14, "gap": 30},
        {"name": "dry_21", "kind": "seasonal", "low": 0.20, "high": 0.95, "merge": 0.80, "low_days": 21, "gap": 30},
        {"name": "gap_15", "kind": "seasonal", "low": 0.20, "high": 0.95, "merge": 0.80, "low_days": 7, "gap": 15},
        {"name": "gap_60", "kind": "seasonal", "low": 0.20, "high": 0.95, "merge": 0.80, "low_days": 7, "gap": 60},
        {"name": "gap_90", "kind": "seasonal", "low": 0.20, "high": 0.95, "merge": 0.80, "low_days": 7, "gap": 90},
        {"name": "fixed_threshold", "kind": "fixed", "low": 0.20, "high": 0.95, "merge": 0.80, "low_days": 7, "gap": 30},
        {"name": "monthly_threshold", "kind": "monthly", "low": 0.20, "high": 0.95, "merge": 0.80, "low_days": 7, "gap": 30},
    ]
    for spec in definitions:
        logger.info("Sensitivity %s", spec["name"])
        alt_events = _events_for_definition(station_day, screening, cfg, spec)
        if alt_events.empty:
            rows.append({"name": spec["name"], "n_pairs": 0})
            continue
        rows.append(_effect_record(spec["name"], match_events(alt_events, COVARIATES, cfg["matching"]["doy_window"], cfg["matching"]["caliper_logit_sd"]), n_boot, cfg["seed"]))
    return rows


def update_landcover_interactions() -> dict:
    """Add the land-cover interaction terms after NLCD export, without repeating the sensitivity grid."""
    logger = setup_logging("stats_interactions")
    summary_path = TABLES / "stats_summary.json"
    summary = read_json(summary_path)
    cfg = load_config()
    events = pd.read_parquet(PROCESSED / "events.parquet")
    land = pd.read_parquet(PROCESSED / "basin_year.parquet")
    events["station_id"] = events["station_id"].astype(str)
    events["year"] = events["year"].astype(int)
    land["station_id"] = land["station_id"].astype(str)
    land["year"] = land["year"].astype(int)
    events = events.merge(land, on=["station_id", "year"], how="left")
    analysis = _design(events)
    xcols = ["W", "q_peak_pct", "flood_days", "tw_event", "sin_doy", "cos_doy", "year_c"]
    inter_cols = xcols.copy()
    terms = []
    for term, source in (("crop_frac", "crop_frac"), ("imperv_frac", "imperv_frac"), ("regulated", "regulated")):
        if source in analysis.columns and analysis[source].notna().sum() > 50:
            analysis[f"W_{term}"] = analysis["W"] * analysis[source]
            inter_cols.append(f"W_{term}")
            terms.append(f"W_{term}")
    if not terms:
        logger.info("No land-cover column had enough non-missing events")
        return summary
    interaction = bootstrap_within(
        analysis[analysis["event_type"].isin(["DtF", "control"])],
        "B7",
        inter_cols,
        int(cfg["bootstrap"]["n_site"]),
        cfg["seed"] + 13,
    )
    pvals = [(name, interaction["p"].get(name, np.nan)) for name in terms]
    finite = [item for item in pvals if np.isfinite(item[1])]
    fdr = {}
    if finite:
        reject, qvals, _, _ = multipletests([p for _, p in finite], method="fdr_bh")
        fdr = {
            name: {"p": p, "q": float(q), "reject_0_05": bool(flag)}
            for (name, p), q, flag in zip(finite, qvals, reject, strict=True)
        }
    summary["interactions"] = {
        "coefficients": interaction.get("coefficients", {}),
        "ci": interaction.get("ci", {}),
        "p": interaction.get("p", {}),
        "fdr": fdr,
        "n": interaction.get("n", 0),
    }
    write_json(summary_path, summary)
    logger.info("Updated land-cover interactions")
    return summary


if __name__ == "__main__":
    run_statistics()
