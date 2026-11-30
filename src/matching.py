"""Within-site propensity-score matching for high-flow events."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def circular_abs_diff(left: np.ndarray, right: float, modulo: int = 365) -> np.ndarray:
    delta = np.abs(left.astype(float) - float(right)) % modulo
    return np.minimum(delta, modulo - delta)


def standardized_mean_difference(treated: pd.Series, control: pd.Series, control_weights: pd.Series | None = None) -> float:
    treated = treated.astype(float)
    control = control.astype(float)
    t_mean = float(treated.mean())
    if control_weights is None:
        c_mean = float(control.mean())
        t_var = float(treated.var(ddof=1))
        c_var = float(control.var(ddof=1))
    else:
        w = control_weights.astype(float)
        c_mean = float(np.average(control, weights=w))
        t_var = float(treated.var(ddof=1))
        c_var = float(np.average((control - c_mean) ** 2, weights=w))
    denom = np.sqrt((t_var + c_var) / 2.0)
    if not np.isfinite(denom) or denom == 0:
        return np.nan
    return (t_mean - c_mean) / denom


def match_events(
    events: pd.DataFrame,
    covariates: list[str],
    doy_window: int = 30,
    caliper_sd: float = 0.2,
) -> pd.DataFrame:
    """1:1 nearest-neighbor matching with replacement, within site and season window.

    The propensity score uses only pre-specified hydrological covariates and the
    calendar day. Dissolved-oxygen outcomes are not predictors.
    """
    needed = ["station_id", "event_id", "event_type", "doy", "B7", *covariates]
    sample = events.dropna(subset=needed).copy()
    sample = sample[sample["event_type"].isin(["DtF", "control"])]
    if sample["event_type"].nunique() < 2 or len(sample) < 10:
        return pd.DataFrame()
    treated_flag = sample["event_type"].eq("DtF").astype(int)
    design = sample[covariates].astype(float)
    scale = design.std(ddof=0).replace(0, 1.0)
    design = (design - design.mean()) / scale
    design["sin_doy"] = np.sin(2 * np.pi * sample["doy"].to_numpy() / 365.0)
    design["cos_doy"] = np.cos(2 * np.pi * sample["doy"].to_numpy() / 365.0)
    model = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    model.fit(design.to_numpy(), treated_flag.to_numpy())
    sample["logit"] = model.decision_function(design.to_numpy())
    caliper = float(caliper_sd * np.std(sample["logit"].to_numpy(), ddof=0))
    if not np.isfinite(caliper) or caliper <= 0:
        return pd.DataFrame()
    rows = []
    for station_id, group in sample.groupby("station_id", sort=False):
        treated = group[group["event_type"] == "DtF"]
        control = group[group["event_type"] == "control"]
        if treated.empty or control.empty:
            continue
        control_doy = control["doy"].to_numpy()
        control_logit = control["logit"].to_numpy()
        control_ids = control["event_id"].astype(str).to_numpy()
        for treated_row in treated.itertuples(index=False):
            doy_ok = circular_abs_diff(control_doy, treated_row.doy) <= doy_window
            distance = np.abs(control_logit - treated_row.logit)
            ok = doy_ok & (distance <= caliper)
            if not np.any(ok):
                continue
            candidates = np.flatnonzero(ok)
            order = sorted(candidates, key=lambda i: (distance[i], control_ids[i]))
            chosen = control.iloc[order[0]]
            record = {
                "station_id": station_id,
                "huc02": getattr(treated_row, "huc02", ""),
                "dtf_id": treated_row.event_id,
                "control_id": chosen["event_id"],
                "dtf_t0": treated_row.t0,
                "control_t0": chosen["t0"],
                "diff_B7": float(treated_row.B7 - chosen["B7"]),
                "dtf_B7": float(treated_row.B7),
                "control_B7": float(chosen["B7"]),
                "logit_dtf": float(treated_row.logit),
                "logit_control": float(chosen["logit"]),
                "doy_dtf": int(treated_row.doy),
                "doy_control": int(chosen["doy"]),
                "season": getattr(treated_row, "season", ""),
                "warm_season": bool(getattr(treated_row, "warm_season", False)),
                "complex_event": bool(getattr(treated_row, "complex_event", False)),
                "drought_days": getattr(treated_row, "drought_days", np.nan),
                "gap_days": getattr(treated_row, "gap_days", np.nan),
                "deficit_mm": getattr(treated_row, "deficit_mm", np.nan),
                "q_peak_pct_dtf": getattr(treated_row, "q_peak_pct", np.nan),
            }
            for cov in covariates:
                record[f"dtf_{cov}"] = float(getattr(treated_row, cov))
                record[f"control_{cov}"] = float(chosen[cov])
            for outcome in (
                "S7",
                "dC",
                "dCsat",
                "dR",
                "term_solubility",
                "term_nonequilibrium",
                "stress_days",
                "hypoxia_days",
                "min_do_mean",
                "recovery_day",
            ):
                if hasattr(treated_row, outcome) and outcome in chosen.index:
                    t_val = getattr(treated_row, outcome)
                    c_val = chosen[outcome]
                    record[f"dtf_{outcome}"] = t_val
                    record[f"control_{outcome}"] = c_val
                    if pd.notna(t_val) and pd.notna(c_val):
                        record[f"diff_{outcome}"] = float(t_val - c_val)
            rows.append(record)
    return pd.DataFrame(rows)


def _cluster_estimates(pairs: pd.DataFrame, draw: np.ndarray) -> tuple[float, float]:
    sums = pairs.groupby("station_id")["diff_B7"].sum()
    counts = pairs.groupby("station_id")["diff_B7"].count()
    means = pairs.groupby("station_id")["diff_B7"].mean()
    event_mean = float(sums.loc[draw].sum() / counts.loc[draw].sum())
    site_mean = float(means.loc[draw].mean())
    return event_mean, site_mean


def bootstrap_matched_effect(pairs: pd.DataFrame, n_boot: int, seed: int) -> dict:
    if pairs.empty:
        return {}
    sites = pairs["station_id"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    event_stats = np.empty(n_boot)
    site_stats = np.empty(n_boot)
    for i in range(n_boot):
        draw = rng.choice(sites, size=len(sites), replace=True)
        event_stats[i], site_stats[i] = _cluster_estimates(pairs, draw)
    point_event = float(pairs["diff_B7"].mean())
    point_site = float(pairs.groupby("station_id")["diff_B7"].mean().mean())
    return {
        "n_pairs": int(len(pairs)),
        "n_sites": int(len(sites)),
        "n_unique_controls": int(pairs["control_id"].nunique()),
        "event_weighted_mean": point_event,
        "event_weighted_ci": [float(np.quantile(event_stats, 0.025)), float(np.quantile(event_stats, 0.975))],
        "site_equal_mean": point_site,
        "site_equal_ci": [float(np.quantile(site_stats, 0.025)), float(np.quantile(site_stats, 0.975))],
        "event_boot_mean": float(event_stats.mean()),
        "site_boot_mean": float(site_stats.mean()),
        "event_p": float(min(1.0, 2 * min(np.mean(event_stats <= 0), np.mean(event_stats >= 0)))),
        "event_boot": event_stats,
        "site_boot": site_stats,
    }


def bootstrap_mean_difference(pairs: pd.DataFrame, column: str, n_boot: int, seed: int) -> dict:
    use = pairs.dropna(subset=[column])
    if use.empty:
        return {"n": 0, "mean": np.nan, "ci": [np.nan, np.nan]}
    sites = use["station_id"].drop_duplicates().to_numpy()
    sums = use.groupby("station_id")[column].sum()
    counts = use.groupby("station_id")[column].count()
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        draw = rng.choice(sites, size=len(sites), replace=True)
        stats[i] = float(sums.loc[draw].sum() / counts.loc[draw].sum())
    return {
        "n": int(len(use)),
        "n_sites": int(len(sites)),
        "mean": float(use[column].mean()),
        "ci": [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))],
    }
