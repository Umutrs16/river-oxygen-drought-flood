"""Join the 2010 GAGES attributes and estimate regulation associations.

The official GAGES-II workbook was not retrieved (the USGS GIS zip returned HTTP 502).
These files are the Ecological Archives release of GAGES (Falcone and others, 2010):
a hydrologic-disturbance index and 2006 dam storage. They are basin attributes
through about 2009, not a 2011 GAGES-II extract, and they are not a causal
estimate of reservoir operations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stats_analysis import _design, bootstrap_within
from utils import PROCESSED, TABLES, load_config, setup_logging, write_json


def _station_key(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    return text.map(lambda value: value.zfill(8) if value.isdigit() and len(value) < 8 else value)


def load_gages() -> pd.DataFrame:
    raw = PROCESSED.parent / "raw" / "gages"
    klass = pd.read_csv(raw / "bas_classif.txt", sep="\t", dtype={"GAGE_ID": str}, encoding="latin-1")
    dams = pd.read_csv(raw / "hydromod_dams.txt", sep="\t", dtype={"GAGE_ID": str}, encoding="latin-1")
    keep_class = klass[["GAGE_ID", "CLASS", "HYDRO_DISTURB_INDX"]].copy()
    keep_dams = dams[["GAGE_ID", "STOR_2006", "DDENS_2006"]].copy()
    table = keep_class.merge(keep_dams, on="GAGE_ID", how="outer")
    table["station_id"] = _station_key(table["GAGE_ID"])
    for column in ("STOR_2006", "DDENS_2006", "HYDRO_DISTURB_INDX"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
        table.loc[table[column] <= -900, column] = np.nan
    table["log_storage"] = np.log1p(table["STOR_2006"])
    table["nonreference"] = table["CLASS"].astype(str).str.upper().str.startswith("NON").astype(float)
    table.loc[~table["CLASS"].astype(str).str.upper().isin(["REF", "NON-REF", "NONREF"]), "nonreference"] = np.nan
    return table.drop_duplicates("station_id")


def _cluster_ols(frame: pd.DataFrame, y: str, xcols: list[str], n_boot: int, seed: int) -> dict:
    use = frame.dropna(subset=[y, *xcols, "station_id"]).copy()
    if use["station_id"].nunique() < 8:
        return {}
    x = np.column_stack([np.ones(len(use)), use[xcols].to_numpy(dtype=float)])
    beta = np.linalg.lstsq(x, use[y].to_numpy(dtype=float), rcond=None)[0]
    sites = use["station_id"].drop_duplicates().to_numpy()
    grouped = {site: use[use["station_id"].eq(site)] for site in sites}
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(beta)))
    for i in range(n_boot):
        sample = pd.concat([grouped[site] for site in rng.choice(sites, size=len(sites), replace=True)], ignore_index=True)
        sample_x = np.column_stack([np.ones(len(sample)), sample[xcols].to_numpy(dtype=float)])
        draws[i] = np.linalg.lstsq(sample_x, sample[y].to_numpy(dtype=float), rcond=None)[0]
    names = ["intercept", *xcols]
    return {
        "n": int(len(use)),
        "n_sites": int(len(sites)),
        "coefficients": {name: float(beta[i]) for i, name in enumerate(names)},
        "ci": {
            name: [float(np.quantile(draws[:, i], 0.025)), float(np.quantile(draws[:, i], 0.975))]
            for i, name in enumerate(names)
        },
    }


def run_gages() -> dict:
    logger = setup_logging("gages")
    cfg = load_config()
    attributes = load_gages()
    events = pd.read_parquet(PROCESSED / "events.parquet")
    events["station_id"] = _station_key(events["station_id"])
    events = events[events["event_type"].isin(["DtF", "control"])].copy()
    merged = events.merge(
        attributes[["station_id", "CLASS", "HYDRO_DISTURB_INDX", "STOR_2006", "DDENS_2006", "log_storage", "nonreference"]],
        on="station_id",
        how="left",
    )
    matched_stations = set(_station_key(pd.read_parquet(PROCESSED / "matched_pairs.parquet")["station_id"]))
    coverage = {
        "source": "Ecological Archives E091-045, GAGES (Falcone and others, 2010). Not the 2011 GAGES-II workbook.",
        "n_analysis_stations": int(events["station_id"].nunique()),
        "n_joined_stations": int(merged.loc[merged["HYDRO_DISTURB_INDX"].notna(), "station_id"].nunique()),
        "n_matched_stations": int(len(matched_stations)),
        "n_matched_stations_joined": int(merged.loc[merged["station_id"].isin(matched_stations) & merged["HYDRO_DISTURB_INDX"].notna(), "station_id"].nunique()),
    }
    logger.info("Joined %s analysis stations", coverage["n_joined_stations"])
    work = _design(merged)
    work["W_disturb"] = work["W"] * work["HYDRO_DISTURB_INDX"]
    work["W_log_storage"] = work["W"] * work["log_storage"]
    work["W_nonreference"] = work["W"] * work["nonreference"]
    base = ["W", "q_peak_pct", "flood_days", "tw_event", "sin_doy", "cos_doy", "year_c"]
    n_boot = int(cfg["bootstrap"]["n_site"])
    models = {
        "disturbance": bootstrap_within(work, "B7", [*base, "W_disturb"], n_boot, int(cfg["seed"]) + 31),
        "storage": bootstrap_within(work, "B7", [*base, "W_log_storage"], n_boot, int(cfg["seed"]) + 37),
        "nonreference": bootstrap_within(work, "B7", [*base, "W_nonreference"], n_boot, int(cfg["seed"]) + 41),
    }
    pairs = pd.read_parquet(PROCESSED / "matched_pairs.parquet")
    pairs["station_id"] = _station_key(pairs["station_id"])
    pairs["year"] = pd.to_datetime(pairs["dtf_t0"]).dt.year.astype(int)
    land = pd.read_parquet(PROCESSED / "basin_year.parquet")
    land["station_id"] = _station_key(land["station_id"])
    land["year"] = land["year"].astype(int)
    pairs = pairs.merge(land[["station_id", "year", "crop_frac"]], on=["station_id", "year"], how="left")
    pairs["gap_c"] = pairs["gap_days"] - pairs["gap_days"].mean()
    pairs["crop_c"] = pairs["crop_frac"] - pairs["crop_frac"].mean()
    pairs["gap_crop"] = pairs["gap_c"] * pairs["crop_c"]
    pairs["peak_diff"] = pairs["dtf_q_peak_pct"] - pairs["control_q_peak_pct"]
    crop_gap = _cluster_ols(pairs, "diff_B7", ["gap_c", "crop_c", "gap_crop", "peak_diff"], n_boot, int(cfg["seed"]) + 43)
    payload = {"coverage": coverage, "models": models, "crop_by_gap": crop_gap}
    write_json(TABLES / "gages_modulation.json", payload)
    logger.info("GAGES modulation written")
    return payload


if __name__ == "__main__":
    run_gages()
