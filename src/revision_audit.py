"""Coverage, attrition, recovery-interval, and sensitivity checks.

These analyses do not replace the locked primary matched contrast. They separate
record span from valid observations, describe who drops out of the match, correct
the recovery-time interval, and add pre-specified sensitivities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import SplineTransformer

from matching import bootstrap_matched_effect, match_events
from stats_analysis import _recovery_table
from utils import PROCESSED, TABLES, load_config, setup_logging, write_json


def _num(value):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return float(value)


def station_audit(events: pd.DataFrame) -> pd.DataFrame:
    day = pd.read_parquet(
        PROCESSED.parent / "interim" / "station_day.parquet",
        columns=["station_id", "date", "DO_mean", "Tw_mean", "Q_m3s"],
    )
    day["station_id"] = day["station_id"].astype(str)
    day["date"] = pd.to_datetime(day["date"])
    window = day[(day["date"] >= "2010-01-01") & (day["date"] <= "2025-12-31")].copy()
    calendar_days = int((pd.Timestamp("2025-12-31") - pd.Timestamp("2010-01-01")).days + 1)
    window["do_ok"] = window["DO_mean"].notna()
    window["tw_ok"] = window["Tw_mean"].notna()
    window["q_ok"] = window["Q_m3s"].notna()
    window["joint_ok"] = window["do_ok"] & window["tw_ok"] & window["q_ok"]
    observed = window.loc[window["do_ok"], ["station_id", "date"]]
    span = observed.groupby("station_id")["date"].agg(do_first="min", do_last="max")
    audit = window.groupby("station_id").agg(
        do_valid_days=("do_ok", "sum"),
        tw_valid_days=("tw_ok", "sum"),
        q_valid_days=("q_ok", "sum"),
        joint_valid_days=("joint_ok", "sum"),
    ).reset_index()
    audit = audit.merge(span, on="station_id", how="left")
    audit["calendar_days"] = calendar_days
    audit["do_valid_fraction"] = audit["do_valid_days"] / calendar_days
    audit["joint_fraction"] = audit["joint_valid_days"] / calendar_days
    audit["do_record_span_days"] = (audit["do_last"] - audit["do_first"]).dt.days
    dtf = events[events["event_type"].eq("DtF") & events["t0"].notna()][["station_id", "event_id", "t0"]].copy()
    dtf["station_id"] = dtf["station_id"].astype(str)
    dtf["t0"] = pd.to_datetime(dtf["t0"])
    pieces = []
    for k in range(7):
        part = dtf.copy()
        part["date"] = part["t0"] + pd.to_timedelta(k, unit="D")
        pieces.append(part)
    long = pd.concat(pieces, ignore_index=True)
    oxygen = window[["station_id", "date", "DO_mean"]]
    long = long.merge(oxygen, on=["station_id", "date"], how="left")
    covered = long.groupby("event_id")["DO_mean"].apply(lambda s: float(s.notna().mean()))
    by_station = dtf.assign(coverage=dtf["event_id"].map(covered)).groupby("station_id")["coverage"].mean()
    audit["event_window_do_fraction"] = audit["station_id"].map(by_station)
    return audit


def attrition(events: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    dtf = events[events["event_type"].eq("DtF")].copy()
    matched = set(pairs["dtf_id"].astype(str))
    covariates = ["q_peak_pct", "flood_days", "tw_event", "doy", "B7"]
    rows = [("Drought-to-flood events", len(dtf))]
    has_b7 = dtf["B7"].notna()
    rows.append(("Dissolved oxygen complete for 7 days", int(has_b7.sum())))
    has_cov = has_b7 & dtf[covariates].notna().all(axis=1)
    rows.append(("Matching covariates complete", int(has_cov.sum())))
    rows.append(("Matched to a comparison flood", int(dtf["event_id"].astype(str).isin(matched).sum())))
    reasons = pd.Series("matched", index=dtf.index)
    reasons.loc[~has_b7] = "missing_event_window_oxygen"
    reasons.loc[has_b7 & ~has_cov] = "missing_matching_covariate"
    reasons.loc[has_cov & ~dtf["event_id"].astype(str).isin(matched)] = "no_control_within_caliper"
    counts = reasons.value_counts()
    for name, count in counts.items():
        rows.append((f"Reason: {name}", int(count)))
    return pd.DataFrame(rows, columns=["step", "n"])


def included_vs_excluded(events: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    dtf = events[events["event_type"].eq("DtF")].copy()
    dtf["station_id"] = dtf["station_id"].astype(str)
    matched = set(pairs["dtf_id"].astype(str))
    dtf["included"] = dtf["event_id"].astype(str).isin(matched)
    rows = []
    for column in ("q_peak_pct", "flood_days", "tw_event", "drain_km2", "drought_days", "gap_days"):
        if column not in dtf:
            continue
        for flag, label in ((True, "matched"), (False, "unmatched")):
            values = dtf.loc[dtf["included"].eq(flag), column].dropna()
            rows.append(
                {
                    "variable": column,
                    "group": label,
                    "n": int(values.size),
                    "median": _num(values.median()) if len(values) else None,
                    "mean": _num(values.mean()) if len(values) else None,
                }
            )
    return pd.DataFrame(rows)


def _effect_record(result: dict) -> dict:
    return {
        "n_pairs": None if result.get("n_pairs") is None else int(result.get("n_pairs")),
        "n_sites": None if result.get("n_sites") is None else int(result.get("n_sites")),
        "n_unique_controls": None if result.get("n_unique_controls") is None else int(result.get("n_unique_controls")),
        "estimate": _num(result.get("event_weighted_mean")),
        "ci_low": _num((result.get("event_weighted_ci") or [None, None])[0]),
        "ci_high": _num((result.get("event_weighted_ci") or [None, None])[1]),
        "p": _num(result.get("event_p")),
    }


def coverage_sensitivity(events: pd.DataFrame, audit: pd.DataFrame, cfg: dict) -> list[dict]:
    covariates = cfg["matching"]["covariates"]
    out = []
    for threshold in (0.50, 0.70, 0.80):
        keep = set(audit.loc[audit["joint_fraction"] >= threshold, "station_id"].astype(str))
        subset = events[events["station_id"].astype(str).isin(keep)].copy()
        pairs = match_events(subset, covariates)
        result = bootstrap_matched_effect(pairs, int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + int(threshold * 100))
        record = _effect_record(result)
        record["joint_fraction_min"] = threshold
        record["n_stations_eligible"] = int(len(keep))
        out.append(record)
    return out


def ipw_contrast(events: pd.DataFrame, n_boot: int, seed: int) -> dict:
    use = events[events["event_type"].isin(["DtF", "control"])].copy()
    use = use.dropna(subset=["q_peak_pct", "flood_days", "drain_km2", "month", "station_id"])
    use = use[use["drain_km2"] > 0]
    use["observed"] = use["B7"].notna().astype(int)
    if use["observed"].nunique() < 2 or use["station_id"].nunique() < 5:
        return {"estimated": False}
    design = np.column_stack(
        [
            use["q_peak_pct"].to_numpy(),
            use["flood_days"].to_numpy(),
            np.log(use["drain_km2"].to_numpy()),
            np.sin(2 * np.pi * use["month"].to_numpy() / 12),
            np.cos(2 * np.pi * use["month"].to_numpy() / 12),
            use["event_type"].eq("DtF").astype(float).to_numpy(),
        ]
    )
    design = (design - design.mean(axis=0)) / np.where(design.std(axis=0) < 1e-6, 1, design.std(axis=0))

    def weighted_difference(frame: pd.DataFrame, matrix: np.ndarray) -> float:
        model = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        model.fit(matrix, frame["observed"].to_numpy())
        probability = np.clip(model.predict_proba(matrix)[:, 1], 0.05, 0.95)
        observed = frame["observed"].eq(1).to_numpy()
        weight = frame["observed"].mean() / probability
        values = frame["B7"].to_numpy()
        treated = frame["event_type"].eq("DtF").to_numpy()
        def hajek(mask):
            chosen = observed & mask
            if not np.any(chosen):
                return np.nan
            return float(np.sum(weight[chosen] * values[chosen]) / np.sum(weight[chosen]))
        return hajek(treated) - hajek(~treated)

    point = weighted_difference(use, design)
    sites = use["station_id"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    stats = []
    index = use.reset_index(drop=True)
    groups = {site: index.index[index["station_id"].eq(site)].to_numpy() for site in sites}
    for _ in range(n_boot):
        draw = rng.choice(sites, size=len(sites), replace=True)
        rows = np.concatenate([groups[site] for site in draw])
        sample = index.iloc[rows]
        estimate = weighted_difference(sample, design[rows])
        if np.isfinite(estimate):
            stats.append(estimate)
    stats = np.asarray(stats)
    return {
        "estimated": True,
        "estimand": "unmatched inverse-probability-weighted difference in B7, weighting by the probability that the 7-day oxygen window is observed",
        "estimate": _num(point),
        "ci_low": _num(np.quantile(stats, 0.025)) if len(stats) else None,
        "ci_high": _num(np.quantile(stats, 0.975)) if len(stats) else None,
        "n_events": int(len(use)),
        "n_observed": int(use["observed"].sum()),
        "n_sites": int(len(sites)),
    }


def decomposition_check(events: pd.DataFrame) -> dict:
    daily = pd.read_parquet(
        PROCESSED / "model_daily.parquet",
        columns=["station_id", "date", "DO_mean", "DO_ref", "Csat", "Csat_ref"],
    )
    daily["station_id"] = daily["station_id"].astype(str)
    daily["date"] = pd.to_datetime(daily["date"])
    base = events[events["event_type"].isin(["DtF", "control"]) & events["t0"].notna()].copy()
    base["station_id"] = base["station_id"].astype(str)
    base["t0"] = pd.to_datetime(base["t0"])
    pieces = []
    for k in range(7):
        part = base[["station_id", "event_id", "t0", "term_solubility", "term_nonequilibrium", "dC"]].copy()
        part["date"] = part["t0"] + pd.to_timedelta(k, unit="D")
        pieces.append(part)
    long = pd.concat(pieces, ignore_index=True).merge(daily, on=["station_id", "date"], how="left")
    long = long[(long["Csat"] > 0) & (long["Csat_ref"] > 0)]
    counts = long.groupby("event_id").size()
    full = long[long["event_id"].isin(counts[counts == 7].index)].copy()
    full["R"] = full["DO_mean"] / full["Csat"]
    full["Rref"] = full["DO_ref"] / full["Csat_ref"]
    full["daily_dC"] = full["DO_mean"] - full["DO_ref"]
    full["daily_sol"] = 0.5 * (full["R"] + full["Rref"]) * (full["Csat"] - full["Csat_ref"])
    full["daily_neq"] = 0.5 * (full["Csat"] + full["Csat_ref"]) * (full["R"] - full["Rref"])
    full["closure"] = full["daily_dC"] - full["daily_sol"] - full["daily_neq"]
    by_event = full.groupby("event_id").agg(
        daily_sol=("daily_sol", "mean"),
        daily_neq=("daily_neq", "mean"),
        event_sol=("term_solubility", "first"),
        event_neq=("term_nonequilibrium", "first"),
        mean_abs_closure=("closure", lambda s: float(np.nanmean(np.abs(s)))),
    )
    return {
        "n_events": int(len(by_event)),
        "median_abs_daily_closure": _num(by_event["mean_abs_closure"].median()),
        "mean_daily_minus_event_solubility": _num((by_event["daily_sol"] - by_event["event_sol"]).mean()),
        "mean_daily_minus_event_saturation_ratio": _num((by_event["daily_neq"] - by_event["event_neq"]).mean()),
    }


def _excursion_table(events: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    daily = pd.read_parquet(PROCESSED / "model_daily.parquet", columns=["station_id", "date", "DO_mean", "DO_ref"])
    daily["station_id"] = daily["station_id"].astype(str)
    daily["date"] = pd.to_datetime(daily["date"])
    info = events[["event_id", "t0"]].drop_duplicates("event_id")
    info["t0"] = pd.to_datetime(info["t0"])
    pieces = []
    for label, column in (("DtF", "dtf_id"), ("control", "control_id")):
        block = pairs[["station_id", column]].rename(columns={column: "event_id"})
        block["event_type"] = label
        pieces.append(block)
    block = pd.concat(pieces, ignore_index=True).merge(info, on="event_id", how="inner")
    block["station_id"] = block["station_id"].astype(str)
    long_parts = []
    for k in range(17):
        part = block.copy()
        part["k"] = k
        part["date"] = part["t0"] + pd.to_timedelta(k, unit="D")
        long_parts.append(part)
    long = pd.concat(long_parts, ignore_index=True).merge(daily, on=["station_id", "date"], how="left")
    records = []
    for (event_type, station_id, event_id), group in long.groupby(["event_type", "station_id", "event_id"], sort=False):
        group = group.sort_values("k")
        oxygen = np.full(17, np.nan)
        reference = np.full(17, np.nan)
        oxygen[group["k"].to_numpy()] = group["DO_mean"].to_numpy(dtype=float)
        reference[group["k"].to_numpy()] = group["DO_ref"].to_numpy(dtype=float)
        valid = np.isfinite(oxygen[:7]) & np.isfinite(reference[:7]) & (reference[:7] != 0)
        if valid.sum() < 7:
            continue
        ratio = oxygen[:7] / reference[:7]
        stressed = bool(np.any(ratio < 0.9))
        observed = False
        elapsed = np.nan
        if stressed:
            trough = int(np.nanargmin(oxygen[:7] - reference[:7]))
            found = None
            for day in range(trough, 15):
                sample_o = oxygen[day:day + 3]
                sample_r = reference[day:day + 3]
                if sample_o.size == 3 and np.isfinite(sample_o).all() and np.isfinite(sample_r).all() and np.all(sample_o >= 0.9 * sample_r):
                    found = day - trough
                    break
            elapsed = 14 - trough if found is None else found
            observed = found is not None
        records.append(
            {
                "event_type": event_type,
                "station_id": station_id,
                "event_id": event_id,
                "stressed": stressed,
                "time": elapsed,
                "observed": observed,
            }
        )
    return pd.DataFrame(records)


def _rmst(frame: pd.DataFrame, n_boot: int, seed: int) -> dict:
    use = frame.dropna(subset=["time"]).copy()
    if use.empty or use["station_id"].nunique() < 2:
        return {}
    use["observed"] = use["observed"].astype(bool)

    def summarize(sample: pd.DataFrame) -> tuple[float, float]:
        survival = 1.0
        area = 0.0
        for day in range(0, 15):
            at_risk = int((sample["time"] >= day).sum())
            recovered = int(((sample["time"] == day) & sample["observed"]).sum())
            if at_risk > 0:
                survival *= 1 - recovered / at_risk
            if day < 14:
                area += survival
        return 1 - survival, area

    probability, point = summarize(use)
    sites = use["station_id"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, 2))
    for i in range(n_boot):
        chosen = rng.choice(sites, size=len(sites), replace=True)
        sample = pd.concat([use[use["station_id"].eq(site)] for site in chosen], ignore_index=True)
        draws[i] = summarize(sample)
    return {
        "n": int(len(use)),
        "n_sites": int(len(sites)),
        "day0_fraction": _num(((use["time"] == 0) & use["observed"]).mean()),
        "recovery_probability": _num(probability),
        "recovery_ci": [ _num(np.quantile(draws[:, 0], 0.025)), _num(np.quantile(draws[:, 0], 0.975)) ],
        "rmst": _num(point),
        "rmst_ci": [ _num(np.quantile(draws[:, 1], 0.025)), _num(np.quantile(draws[:, 1], 0.975)) ],
    }


def spline_memory(pairs: pd.DataFrame, n_boot: int, seed: int) -> dict:
    use = pairs.dropna(subset=["diff_B7", "gap_days", "drought_days", "dtf_q_peak_pct", "control_q_peak_pct"]).copy()
    if len(use) < 40:
        return {"estimated": False}
    use["peak_diff"] = use["dtf_q_peak_pct"] - use["control_q_peak_pct"]
    features = use[["gap_days", "drought_days", "peak_diff"]].to_numpy(dtype=float)
    y = use["diff_B7"].to_numpy(dtype=float)
    gap_grid = np.linspace(float(use["gap_days"].quantile(0.05)), float(use["gap_days"].quantile(0.95)), 12)
    drought_grid = np.linspace(float(use["drought_days"].quantile(0.05)), float(use["drought_days"].quantile(0.95)), 12)

    def design(values: np.ndarray, transformer: SplineTransformer | None = None):
        maker = transformer or SplineTransformer(n_knots=4, degree=3, include_bias=False)
        if transformer is None:
            basis = maker.fit_transform(values[:, :2])
        else:
            basis = maker.transform(values[:, :2])
        return np.column_stack([basis, values[:, 2]]), maker

    matrix, maker = design(features)
    model = LinearRegression().fit(matrix, y)

    def predict(grid_gap, grid_drought, peak=0.0):
        values = np.column_stack([grid_gap, grid_drought, np.full(len(grid_gap), peak)])
        built, _ = design(values, maker)
        return model.predict(built)

    gap_point = predict(gap_grid, np.full(len(gap_grid), float(use["drought_days"].median())))
    drought_point = predict(np.full(len(drought_grid), float(use["gap_days"].median())), drought_grid)
    sites = use["station_id"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    gap_draws = []
    drought_draws = []
    grouped = {site: use[use["station_id"].eq(site)] for site in sites}
    for _ in range(n_boot):
        sample = pd.concat([grouped[site] for site in rng.choice(sites, size=len(sites), replace=True)], ignore_index=True)
        sample_x = sample[["gap_days", "drought_days", "peak_diff"]].to_numpy(dtype=float)
        sample_y = sample["diff_B7"].to_numpy(dtype=float)
        sample_matrix, sample_maker = design(sample_x)
        sample_model = LinearRegression().fit(sample_matrix, sample_y)
        gap_values = np.column_stack([gap_grid, np.full(len(gap_grid), float(use["drought_days"].median())), np.zeros(len(gap_grid))])
        drought_values = np.column_stack([np.full(len(drought_grid), float(use["gap_days"].median())), drought_grid, np.zeros(len(drought_grid))])
        gap_draws.append(sample_model.predict(design(gap_values, sample_maker)[0]))
        drought_draws.append(sample_model.predict(design(drought_values, sample_maker)[0]))
    gap_draws = np.vstack(gap_draws)
    drought_draws = np.vstack(drought_draws)
    gap_table = pd.DataFrame(
        {
            "gap_days": gap_grid,
            "estimate": gap_point,
            "ci_low": np.quantile(gap_draws, 0.025, axis=0),
            "ci_high": np.quantile(gap_draws, 0.975, axis=0),
        }
    )
    drought_table = pd.DataFrame(
        {
            "drought_days": drought_grid,
            "estimate": drought_point,
            "ci_low": np.quantile(drought_draws, 0.025, axis=0),
            "ci_high": np.quantile(drought_draws, 0.975, axis=0),
        }
    )
    gap_table.to_csv(TABLES / "spline_gap.csv", index=False)
    drought_table.to_csv(TABLES / "spline_drought.csv", index=False)
    return {
        "estimated": True,
        "n_pairs": int(len(use)),
        "n_sites": int(len(sites)),
        "method": "cubic regression spline with station-cluster bootstrap; not a mgcv GAMM",
        "gap_at_short": _num(gap_point[0]),
        "gap_at_long": _num(gap_point[-1]),
        "gap_short_ci": [_num(np.quantile(gap_draws[:, 0], 0.025)), _num(np.quantile(gap_draws[:, 0], 0.975))],
        "gap_long_ci": [_num(np.quantile(gap_draws[:, -1], 0.025)), _num(np.quantile(gap_draws[:, -1], 0.975))],
    }


def run_revision() -> dict:
    logger = setup_logging("revision")
    cfg = load_config()
    events = pd.read_parquet(PROCESSED / "events.parquet")
    events["station_id"] = events["station_id"].astype(str)
    pairs = pd.read_parquet(PROCESSED / "matched_pairs.parquet")
    pairs["station_id"] = pairs["station_id"].astype(str)
    logger.info("Station coverage")
    audit = station_audit(events)
    screening = pd.read_parquet(PROCESSED / "station_screening.parquet")
    screening["station_id"] = screening["station_id"].astype(str)
    audit = audit.merge(screening[["station_id", "baseline_ok", "station_nm", "huc02", "drain_km2", "do_days_2010_2025"]], on="station_id", how="right")
    audit = audit[audit["baseline_ok"].fillna(False)].copy()
    audit.to_csv(TABLES / "station_coverage.csv", index=False)
    logger.info("Attrition and matching loss")
    loss = attrition(events, pairs)
    loss.to_csv(TABLES / "attrition.csv", index=False)
    contrast = included_vs_excluded(events, pairs)
    contrast.to_csv(TABLES / "included_excluded.csv", index=False)
    reuse = pairs["control_id"].astype(str).value_counts()
    logger.info("Coverage subsets")
    subsets = coverage_sensitivity(events, audit, cfg)
    logger.info("Missing-oxygen weights")
    weighted = ipw_contrast(events, int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 19)
    logger.info("Corrected recovery interval")
    corrected = _recovery_table(events, pairs, int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 5)
    corrected.to_csv(TABLES / "recovery_km.csv", index=False)
    logger.info("Two-stage recovery")
    excursions = _excursion_table(events, pairs)
    excursions.to_csv(TABLES / "recovery_excursions.csv", index=False)
    twostage = {}
    for label, group in excursions.groupby("event_type"):
        stressed = group[group["stressed"]]
        twostage[label] = {
            "n_window": int(len(group)),
            "fraction_no_excursion": _num((~group["stressed"]).mean()) if len(group) else None,
            "excursion": _rmst(stressed, int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 7),
        }
    logger.info("Decomposition closure")
    closure = decomposition_check(events)
    logger.info("Spline memory")
    memory = spline_memory(pairs, int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 23)
    below = int((audit["do_valid_days"] < 2920).sum())
    summary = {
        "n_baseline_stations": int(len(audit)),
        "n_do_valid_days_below_2920": below,
        "fraction_do_valid_days_below_2920": _num(below / len(audit)) if len(audit) else None,
        "screening_rule": "The 8-year rule is the overlap of the catalog begin and end dates with 2010-2025, not a requirement of 2920 valid observation days.",
        "control_reuse": {
            "n_pairs": int(len(pairs)),
            "n_unique_controls": int(reuse.size),
            "max_reuse": int(reuse.max()) if len(reuse) else 0,
            "pairs_per_control_median": _num(reuse.median()) if len(reuse) else None,
        },
        "coverage_sensitivity": subsets,
        "ipw": weighted,
        "closure": closure,
        "twostage": twostage,
        "spline": memory,
        "rmst_corrected": {
            label: {
                "rmst": _num(part["rmst_days"].iloc[0]),
                "ci_low": _num(part["rmst_ci_low"].iloc[0]),
                "ci_high": _num(part["rmst_ci_high"].iloc[0]),
                "day0_recovered": int(part.loc[part["day"].eq(0), "recovered"].iloc[0]),
                "day0_at_risk": int(part.loc[part["day"].eq(0), "at_risk"].iloc[0]),
            }
            for label, part in corrected.groupby("event_type")
        },
    }
    write_json(TABLES / "revision_summary.json", summary)
    logger.info("Revision audit written")
    return summary


if __name__ == "__main__":
    run_revision()
