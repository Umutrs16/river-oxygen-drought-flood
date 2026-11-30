"""Quality control for the station-day table.

Rules are applied uniformly and do not depend on the oxygen-stress hypothesis.
Approved daily values (code A) are the primary record. Stuck dissolved-oxygen or
temperature runs are removed. A reported discharge of zero is retained.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from oxygen import saturation_concentration
from utils import INTERIM, RAW, setup_logging


def _stuck_mask(values: pd.Series, min_run: int) -> pd.Series:
    rounded = values.round(3)
    change = rounded.ne(rounded.shift()) | rounded.isna()
    group = change.cumsum()
    size = rounded.groupby(group).transform("size")
    nunique = rounded.groupby(group).transform("nunique")
    return rounded.notna() & nunique.eq(1) & size.ge(min_run)


def clean_daily(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rules = cfg["outcomes"]
    out = daily.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date")

    def accepted(raw_col: str, code_col: str) -> pd.Series:
        code = out[code_col].fillna("").astype(str).str.strip().str.upper()
        return out[raw_col].where(code.eq("A"))

    out["Q_m3s"] = accepted("Q_raw", "Q_code")
    out.loc[out["Q_m3s"] < 0, "Q_m3s"] = np.nan
    out["DO_mean"] = accepted("DO_mean_raw", "DO_mean_code")
    out["DO_min"] = accepted("DO_min_raw", "DO_min_code")
    out["Tw_mean"] = accepted("Tw_mean_raw", "Tw_mean_code")
    out["Tw_min"] = accepted("Tw_min_raw", "Tw_min_code")
    for col in ("DO_mean", "DO_min"):
        bad = out[col].notna() & ((out[col] < 0) | (out[col] > rules["do_plausible_max"]))
        out.loc[bad, col] = np.nan
    inconsistent = out["DO_min"].notna() & out["DO_mean"].notna() & (out["DO_min"] > out["DO_mean"] + 0.05)
    out.loc[inconsistent, ["DO_min", "DO_mean"]] = np.nan
    for col in ("Tw_mean", "Tw_min"):
        bad = out[col].notna() & ((out[col] < rules["tw_min"]) | (out[col] > rules["tw_max"]))
        out.loc[bad, col] = np.nan
    stuck_days = int(rules["stuck_run_days"])
    for col in ("DO_mean", "DO_min", "Tw_mean", "Tw_min"):
        mask = _stuck_mask(out[col], stuck_days)
        out.loc[mask, col] = np.nan
        out[f"{col}_stuck"] = mask.to_numpy()
    out["do_inconsistent"] = inconsistent.to_numpy()
    return out


def build_station_day(cfg: dict) -> pd.DataFrame:
    logger = setup_logging("qc")
    attributes = pd.read_parquet(RAW / "usgs" / "site_attributes.parquet")
    attributes["site_no"] = attributes["site_no"].astype(str)
    candidates = pd.read_parquet(RAW / "usgs" / "candidates.parquet")
    frames = []
    code_counts: dict[str, int] = {}
    for site in candidates["site_no"].astype(str):
        path = RAW / "usgs" / "daily" / f"{site}.parquet"
        if not path.exists():
            logger.warning("Missing daily file %s", site)
            continue
        daily = pd.read_parquet(path)
        for col in ("Q_code", "DO_mean_code", "DO_min_code", "Tw_mean_code"):
            if col in daily:
                counts = daily[col].fillna("").astype(str).str.strip().value_counts()
                for key, value in counts.items():
                    code_counts[f"{col}:{key}"] = code_counts.get(f"{col}:{key}", 0) + int(value)
        cleaned = clean_daily(daily, cfg)
        attr = attributes.loc[attributes["site_no"] == site]
        if len(attr):
            row = attr.iloc[0]
            cleaned["lat"] = row["dec_lat_va"]
            cleaned["lon"] = row["dec_long_va"]
            cleaned["alt_m"] = row["alt_m"]
            cleaned["drain_km2"] = row["drain_km2"]
            cleaned["huc_cd"] = str(row["huc_cd"]).strip()
            cleaned["station_nm"] = row["station_nm"]
            cleaned["state_cd"] = row["state_cd"]
        else:
            cleaned["lat"] = np.nan
            cleaned["lon"] = np.nan
            cleaned["alt_m"] = np.nan
            cleaned["drain_km2"] = np.nan
            cleaned["huc_cd"] = ""
            cleaned["station_nm"] = ""
            cleaned["state_cd"] = ""
        cleaned["huc02"] = cleaned["huc_cd"].astype(str).str[:2]
        cleaned["Csat"] = saturation_concentration(
            cleaned["Tw_mean"].to_numpy(),
            np.nan_to_num(cleaned["alt_m"].to_numpy(), nan=0.0),
            0.0,
        )
        cleaned.loc[cleaned["Tw_mean"].isna() | cleaned["alt_m"].isna(), "Csat"] = np.nan
        frames.append(cleaned)
    station_day = pd.concat(frames, ignore_index=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    station_day.to_parquet(INTERIM / "station_day.parquet", index=False)
    pd.Series(code_counts).sort_values(ascending=False).to_csv(INTERIM / "qualifier_counts.csv", header=["n"])
    logger.info(
        "Station-day rows %s, stations %s, approved DO days %s",
        len(station_day),
        station_day["station_id"].nunique(),
        int(station_day["DO_mean"].notna().sum()),
    )
    return station_day


if __name__ == "__main__":
    from utils import load_config

    build_station_day(load_config())
