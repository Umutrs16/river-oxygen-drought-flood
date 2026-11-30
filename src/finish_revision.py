"""Analyses that use the newly downloaded public tables.

The locked matched contrast is not refit under a new event definition. GAGES-II
regulation terms, the matched daily difference, regional subsets, and a
leave-one-station check of the cropland coefficient are separate estimates.
"""

from __future__ import annotations

import gzip
import io
import json

import numpy as np
import pandas as pd

from matching import bootstrap_matched_effect
from stats_analysis import _design, bootstrap_within, within_coefficients
from utils import PROCESSED, RAW, TABLES, load_config, setup_logging, write_json


def _key(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    return text.map(lambda value: value.zfill(8) if value.isdigit() and len(value) < 8 else value)


def _gages2_table() -> pd.DataFrame:
    folder = RAW / "gages2" / "spreadsheets-in-csv-format"
    klass = pd.read_csv(folder / "conterm_bas_classif.txt", dtype={"STAID": str}, encoding="latin-1")
    dams = pd.read_csv(folder / "conterm_hydromod_dams.txt", dtype={"STAID": str}, encoding="latin-1")
    table = klass[["STAID", "CLASS", "HYDRO_DISTURB_INDX"]].merge(
        dams[["STAID", "STOR_NID_2009", "DDENS_2009"]], on="STAID", how="outer"
    )
    table["station_id"] = _key(table["STAID"])
    for column in ("HYDRO_DISTURB_INDX", "STOR_NID_2009", "DDENS_2009"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
        table.loc[table[column] <= -900, column] = np.nan
    table["log_storage"] = np.log1p(table["STOR_NID_2009"])
    label = table["CLASS"].astype(str).str.upper()
    table["nonreference"] = np.where(label.str.startswith("NON"), 1.0, np.where(label.eq("REF"), 0.0, np.nan))
    return table.drop_duplicates("station_id")


def gages2_models(events: pd.DataFrame, cfg: dict) -> dict:
    attributes = _gages2_table()
    work = events[events["event_type"].isin(["DtF", "control"])].copy()
    work["station_id"] = _key(work["station_id"])
    merged = work.merge(attributes, on="station_id", how="left")
    coverage = {
        "source": "GAGES-II basin characteristics, Falcone 2011, doi:10.5066/P96CPHOT",
        "storage_variable": "STOR_NID_2009, megaliters per square kilometer",
        "n_analysis_stations": int(work["station_id"].nunique()),
        "n_joined_stations": int(merged.loc[merged["HYDRO_DISTURB_INDX"].notna(), "station_id"].nunique()),
    }
    frame = _design(merged)
    frame["W_disturb"] = frame["W"] * frame["HYDRO_DISTURB_INDX"]
    frame["W_log_storage"] = frame["W"] * frame["log_storage"]
    frame["W_nonreference"] = frame["W"] * frame["nonreference"]
    base = ["W", "q_peak_pct", "flood_days", "tw_event", "sin_doy", "cos_doy", "year_c"]
    n_boot = int(cfg["bootstrap"]["n_site"])
    models = {}
    for name, column, seed in (
        ("disturbance", "W_disturb", 51),
        ("storage", "W_log_storage", 53),
        ("nonreference", "W_nonreference", 59),
    ):
        models[name] = bootstrap_within(frame, "B7", [*base, column], n_boot, int(cfg["seed"]) + seed)
    return {"coverage": coverage, "models": models}


def matched_daily(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    daily = pd.read_parquet(PROCESSED / "model_daily.parquet", columns=["station_id", "date", "DO_mean", "DO_ref"])
    daily["station_id"] = daily["station_id"].astype(str)
    daily["date"] = pd.to_datetime(daily["date"])
    info = events[["event_id", "t0"]].drop_duplicates("event_id")
    info["t0"] = pd.to_datetime(info["t0"])
    left = pairs[["station_id", "dtf_id", "control_id"]].copy()
    left["station_id"] = left["station_id"].astype(str)
    left["pair"] = np.arange(len(left))
    pieces = []
    for role, column in (("dtf", "dtf_id"), ("control", "control_id")):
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
    wide = long.pivot_table(index=["pair", "station_id", "lag"], columns="role", values="anomaly", aggfunc="first")
    wide = wide.dropna(subset=["dtf", "control"]).reset_index()
    wide["diff"] = wide["dtf"] - wide["control"]
    rows = []
    n_boot = int(cfg["bootstrap"]["n_site"])
    rng = np.random.default_rng(int(cfg["seed"]) + 61)
    for lag, group in wide.groupby("lag"):
        sums = group.groupby("station_id")["diff"].sum()
        counts = group.groupby("station_id")["diff"].count()
        sites = sums.index.to_numpy()
        if len(sites) < 8:
            continue
        draws = np.empty(n_boot)
        for i in range(n_boot):
            chosen = rng.choice(sites, size=len(sites), replace=True)
            draws[i] = float(sums.loc[chosen].sum() / counts.loc[chosen].sum())
        rows.append(
            {
                "lag": int(lag),
                "n_pairs": int(len(group)),
                "n_sites": int(len(sites)),
                "estimate": float(group["diff"].mean()),
                "ci_low": float(np.quantile(draws, 0.025)),
                "ci_high": float(np.quantile(draws, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def regional_effects(pairs: pd.DataFrame, screening: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    stations = screening.loc[screening["baseline_ok"], ["station_id", "huc02"]].copy()
    stations["station_id"] = _key(stations["station_id"])
    stations["huc02"] = stations["huc02"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)
    use = pairs.copy()
    use["station_id"] = _key(use["station_id"])
    if "huc02" not in use.columns:
        use = use.merge(stations, on="station_id", how="left")
    use["huc02"] = use["huc02"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)
    use.loc[use["huc02"].isin(["nan", "None", ""]), "huc02"] = np.nan
    groups = {f"HUC {code}": use[use["huc02"].eq(code)] for code in sorted(use["huc02"].dropna().unique())}
    groups["Regions 02-05"] = use[use["huc02"].isin(["02", "03", "04", "05"])]
    groups["Other regions"] = use[~use["huc02"].isin(["02", "03", "04", "05"])]
    rows = []
    for name, subset in groups.items():
        if subset["station_id"].nunique() < 8 or len(subset) < 20:
            rows.append({"region": name, "n_pairs": int(len(subset)), "n_sites": int(subset["station_id"].nunique())})
            continue
        result = bootstrap_matched_effect(subset, int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 67)
        rows.append(
            {
                "region": name,
                "n_pairs": result.get("n_pairs"),
                "n_sites": result.get("n_sites"),
                "estimate": result.get("event_weighted_mean"),
                "ci_low": (result.get("event_weighted_ci") or [None, None])[0],
                "ci_high": (result.get("event_weighted_ci") or [None, None])[1],
            }
        )
    return pd.DataFrame(rows)


def crop_influence(events: pd.DataFrame, cfg: dict) -> dict:
    land = pd.read_parquet(PROCESSED / "basin_year.parquet")
    work = events[events["event_type"].isin(["DtF", "control"])].copy()
    work["station_id"] = _key(work["station_id"])
    work["year"] = work["year"].astype(int)
    land["station_id"] = _key(land["station_id"])
    land["year"] = land["year"].astype(int)
    work = work.merge(land[["station_id", "year", "crop_frac", "imperv_frac"]], on=["station_id", "year"], how="left")
    frame = _design(work)
    frame["W_crop_frac"] = frame["W"] * frame["crop_frac"]
    frame["W_imperv_frac"] = frame["W"] * frame["imperv_frac"]
    columns = ["W", "q_peak_pct", "flood_days", "tw_event", "sin_doy", "cos_doy", "year_c", "W_crop_frac", "W_imperv_frac"]
    point, data = within_coefficients(frame, "B7", columns)
    shifts = []
    for site, group_index in data.groupby("station_id").groups.items():
        reduced = data.drop(index=group_index)
        coef, _ = within_coefficients(reduced, "B7", columns)
        if "W_crop_frac" in coef:
            shifts.append({"station_id": str(site), "coefficient": coef["W_crop_frac"], "delta": coef["W_crop_frac"] - point["W_crop_frac"]})
    table = pd.DataFrame(shifts).sort_values("delta", key=lambda s: s.abs(), ascending=False)
    table.to_csv(TABLES / "crop_influence.csv", index=False)
    dropped = table["station_id"].head(5).tolist()
    held = bootstrap_within(
        data[~data["station_id"].isin(dropped)],
        "B7",
        columns,
        int(cfg["bootstrap"]["n_site"]),
        int(cfg["seed"]) + 71,
    )
    return {
        "full_coefficient": point.get("W_crop_frac"),
        "n_stations": int(data["station_id"].nunique()),
        "leave_one_out_min": float(table["coefficient"].min()) if len(table) else None,
        "leave_one_out_max": float(table["coefficient"].max()) if len(table) else None,
        "dropped_stations": dropped,
        "without_five_largest_shifts": {
            "coefficient": held.get("coefficients", {}).get("W_crop_frac"),
            "ci": held.get("ci", {}).get("W_crop_frac"),
            "n": held.get("n"),
            "n_sites": held.get("n_sites"),
        },
    }


def _cluster_interval(frame: pd.DataFrame, value: str, n_boot: int, seed: int) -> dict:
    sums = frame.groupby("station_id")[value].sum()
    counts = frame.groupby("station_id")[value].count()
    sites = sums.index.to_numpy()
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        chosen = rng.choice(sites, size=len(sites), replace=True)
        draws[i] = float(sums.loc[chosen].sum() / counts.loc[chosen].sum())
    return {
        "estimate": float(frame[value].mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_pairs": int(len(frame)),
        "n_sites": int(len(sites)),
    }


def chemistry_contrast(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    path = RAW / "wqp" / "results.csv.gz"
    if not path.exists():
        return {"sentence": "The Water Quality Portal extract was not on disk, so no chemistry contrast is reported."}
    columns = [
        "MonitoringLocationIdentifier",
        "ActivityStartDate",
        "CharacteristicName",
        "ResultSampleFractionText",
        "ResultMeasureValue",
        "ResultMeasure/MeasureUnitCode",
        "ResultStatusIdentifier",
        "ResultValueTypeName",
    ]
    raw = pd.read_csv(path, usecols=columns, dtype=str)
    raw = raw[raw["ResultStatusIdentifier"].fillna("").str.lower().eq("accepted")]
    raw = raw[raw["ResultValueTypeName"].fillna("").str.lower().eq("actual")]
    raw["value"] = pd.to_numeric(raw["ResultMeasureValue"], errors="coerce")
    raw = raw[raw["value"].notna() & (raw["value"] >= 0)].copy()
    raw["station_id"] = _key(raw["MonitoringLocationIdentifier"].str.replace(r"^USGS-", "", regex=True))
    raw["date"] = pd.to_datetime(raw["ActivityStartDate"], errors="coerce")
    raw = raw.dropna(subset=["date"])
    fraction = raw["ResultSampleFractionText"].fillna("unspecified")
    raw["analyte"] = raw["CharacteristicName"].fillna("Unknown")
    organic = raw["analyte"].eq("Organic carbon")
    raw.loc[organic, "analyte"] = "Organic carbon (" + fraction[organic].astype(str) + ")"
    raw["unit"] = raw["ResultMeasure/MeasureUnitCode"].fillna("unspecified")
    counts = raw.groupby(["analyte", "unit"]).size().reset_index(name="n")
    modal = counts.sort_values("n", ascending=False).drop_duplicates("analyte")
    raw = raw.merge(modal[["analyte", "unit"]], on=["analyte", "unit"])
    daily = raw.groupby(["station_id", "analyte", "unit", "date"], as_index=False)["value"].mean()
    info = events[["event_id", "station_id", "t0"]].drop_duplicates("event_id").copy()
    info["station_id"] = _key(info["station_id"])
    info["t0"] = pd.to_datetime(info["t0"])
    wanted = set(pairs["dtf_id"]).union(set(pairs["control_id"]))
    info = info[info["event_id"].isin(wanted)]
    joined = daily.merge(info, on="station_id", how="inner")
    joined = joined[(joined["date"] >= joined["t0"]) & (joined["date"] <= joined["t0"] + pd.Timedelta(days=6))]
    means = joined.groupby(["event_id", "analyte", "unit"], as_index=False)["value"].mean()
    left = pairs[["station_id", "dtf_id", "control_id"]].copy()
    left["station_id"] = _key(left["station_id"])
    rows = []
    bits = []
    for i, rec in enumerate(modal.itertuples(index=False)):
        part = means[means["analyte"].eq(rec.analyte)][["event_id", "value"]]
        both = left.merge(part, left_on="dtf_id", right_on="event_id", how="inner").drop(columns=["event_id"])
        both = both.merge(part, left_on="control_id", right_on="event_id", how="inner", suffixes=("_dtf", "_control"))
        both["diff"] = both["value_dtf"] - both["value_control"]
        record = {"analyte": rec.analyte, "unit": rec.unit, "n_samples_in_modal_unit": int(rec.n)}
        if both["station_id"].nunique() < 8:
            record.update({"n_pairs": int(len(both)), "n_sites": int(both["station_id"].nunique())})
            bits.append(
                f"{rec.analyte} ({rec.unit}) had samples in both windows for {len(both)} pairs at {both['station_id'].nunique()} stations, so no interval is reported"
            )
        else:
            interval = _cluster_interval(both, "diff", int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 80 + i)
            record.update(interval)
            bits.append(
                f"{rec.analyte} ({rec.unit}) differed by {interval['estimate']:.3f} {rec.unit} (95% CI {interval['ci_low']:.3f} to {interval['ci_high']:.3f}; pairs = {interval['n_pairs']}, stations = {interval['n_sites']})"
            )
        rows.append(record)
    if rows:
        pd.DataFrame(rows).to_csv(TABLES / "chemistry_contrasts.csv", index=False)
    present = [bit for bit, row in zip(bits, rows, strict=True) if row.get("n_pairs", 0) > 0]
    absent = [row["analyte"] for row in rows if row.get("n_pairs", 0) == 0]
    sentence = ". ".join(present) + ("." if present else "")
    if absent:
        sentence += " No paired window was available for " + ", ".join(absent) + "."
    sentence = sentence.strip() or "No matched pair had an accepted discrete sample of the requested analytes inside both seven-day windows."
    return {"n_result_rows": int(len(raw)), "sentence": sentence, "analytes": rows}


def _read_iv_do(path) -> pd.DataFrame:
    if path.stat().st_size < 80:
        return pd.DataFrame(columns=["datetime", "do"])
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        lines = [line for line in handle if line.strip() and not line.startswith("#")]
    if len(lines) < 3:
        return pd.DataFrame(columns=["datetime", "do"])
    header = lines[0].rstrip("\n").split("\t")
    frame = pd.read_csv(io.StringIO("".join(lines[2:])), sep="\t", names=header, dtype=str)
    do_name = next((name for name in header if name.endswith("_00300")), None)
    if do_name is None:
        return pd.DataFrame(columns=["datetime", "do"])
    code_name = f"{do_name}_cd" if f"{do_name}_cd" in frame.columns else None
    out = pd.DataFrame({"datetime": pd.to_datetime(frame["datetime"], errors="coerce"), "do": pd.to_numeric(frame[do_name], errors="coerce")})
    if code_name is not None:
        out = out[frame[code_name].fillna("").str.upper().eq("A").to_numpy()]
    return out.dropna(subset=["datetime", "do"])


def hourly_contrast(events: pd.DataFrame, pairs: pd.DataFrame, cfg: dict) -> dict:
    minima = {}
    window_dir = RAW / "usgs" / "iv_window"
    if window_dir.exists():
        for path in window_dir.glob("*.rdb.gz"):
            stem = path.name[: -len(".rdb.gz")]
            station, _, remainder = stem.partition("_")
            event_id = remainder if remainder.startswith(station) else stem
            series = _read_iv_do(path)
            if len(series):
                minima[event_id] = float(series["do"].min())
    year_dir = RAW / "usgs" / "iv"
    info = events[["event_id", "station_id", "t0"]].drop_duplicates("event_id").copy()
    info["station_id"] = info["station_id"].astype(str)
    info["t0"] = pd.to_datetime(info["t0"])
    wanted = set(pairs["dtf_id"]).union(set(pairs["control_id"]))
    info = info[info["event_id"].isin(wanted) & ~info["event_id"].isin(minima)]
    if year_dir.exists() and len(info):
        for (station, year), group in info.groupby([info["station_id"], info["t0"].dt.year]):
            path = year_dir / f"{station}_{int(year)}.rdb.gz"
            if not path.exists() or path.stat().st_size < 80:
                continue
            series = _read_iv_do(path)
            if series.empty:
                continue
            for row in group.itertuples(index=False):
                start = pd.Timestamp(row.t0)
                window = series[(series["datetime"] >= start) & (series["datetime"] < start + pd.Timedelta(days=7))]
                if len(window):
                    minima[str(row.event_id)] = float(window["do"].min())
    left = pairs[["station_id", "dtf_id", "control_id"]].copy()
    left["dtf_min"] = left["dtf_id"].map(minima)
    left["control_min"] = left["control_id"].map(minima)
    both = left.dropna(subset=["dtf_min", "control_min"]).copy()
    both["diff"] = both["dtf_min"] - both["control_min"]
    n_files = 0
    if window_dir.exists():
        n_files += sum(1 for path in window_dir.glob("*.rdb.gz") if path.stat().st_size > 80)
    if both["station_id"].nunique() < 8 or len(both) < 20:
        sentence = (
            f"Approved instantaneous values were available for both members of {len(both)} pairs at {both['station_id'].nunique()} stations"
            f" ({n_files} event-window files contained values). That is below the eight-station minimum, so no interval is reported."
        )
        record = {"n_pairs": int(len(both)), "n_sites": int(both["station_id"].nunique()), "n_window_files": n_files}
    else:
        record = _cluster_interval(both, "diff", int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 91)
        record["n_window_files"] = n_files
        sentence = (
            f"The paired difference in the minimum approved instantaneous dissolved oxygen was {record['estimate']:.3f} mg/L "
            f"(95% CI {record['ci_low']:.3f} to {record['ci_high']:.3f}; pairs = {record['n_pairs']}, stations = {record['n_sites']})."
        )
        pd.DataFrame([record]).to_csv(TABLES / "hourly_minimum_contrast.csv", index=False)
    record["sentence"] = sentence
    return record


def soil_sentence(events: pd.DataFrame, cfg: dict) -> dict:
    path = PROCESSED / "basin_soil_moisture.parquet"
    era_dir = RAW / "gee" / "era5"
    if not path.exists():
        n_files = len(list(era_dir.glob("batch*.csv"))) if era_dir.exists() else 0
        return {
            "sentence": (
                f"ERA5-Land volumetric soil water in the 0–7 cm layer was exported as {n_files} monthly basin-mean files. "
                "The export had not been assembled, so no soil-moisture coefficient is reported."
            )
        }
    soil = pd.read_parquet(path)
    soil["station_id"] = _key(soil["station_id"])
    soil["date"] = pd.to_datetime(soil["date"])
    soil["mean"] = pd.to_numeric(soil["mean"], errors="coerce")
    soil = soil.dropna(subset=["mean"]).sort_values(["station_id", "date"])
    soil["ante"] = soil.groupby("station_id")["mean"].transform(lambda values: values.rolling(30, min_periods=20).mean())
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
        pieces.append(pd.merge_asof(ordered, series[["date", "ante"]], left_on="t0", right_on="date", direction="backward", tolerance=pd.Timedelta(days=2)))
    if not pieces:
        return {"sentence": "ERA5-Land basin means did not join to any analysis event, so no soil-moisture coefficient is reported."}
    joined = pd.concat(pieces, ignore_index=True)
    frame = _design(joined)
    frame["W_soil"] = frame["W"] * frame["ante"]
    columns = ["W", "q_peak_pct", "flood_days", "tw_event", "sin_doy", "cos_doy", "year_c", "W_soil"]
    fitted = bootstrap_within(frame, "B7", columns, int(cfg["bootstrap"]["n_site"]), int(cfg["seed"]) + 97)
    coef = fitted.get("coefficients", {}).get("W_soil")
    ci = fitted.get("ci", {}).get("W_soil", [None, None])
    if coef is None:
        return {"sentence": "The soil-moisture interaction was not estimable from the joined events."}
    includes = ci[0] is not None and ci[0] <= 0 <= ci[1]
    note = "The interval includes zero." if includes else "The interval excludes zero. It does not replace the locked contrast."
    sentence = (
        f"The within-station interaction with antecedent ERA5-Land soil moisture, a 30-day mean of 0–7 cm volumetric water ending the day before the anchor, "
        f"was {coef:.3f} mg d/L per m3/m3 (95% CI {ci[0]:.3f} to {ci[1]:.3f}; n = {fitted.get('n')}, stations = {fitted.get('n_sites')}). {note} "
        "Soil moisture was not a matching covariate."
    )
    return {"coefficient": coef, "ci": ci, "n": fitted.get("n"), "n_sites": fitted.get("n_sites"), "sentence": sentence}


def late() -> None:
    logger = setup_logging("finish_late")
    cfg = load_config()
    events = pd.read_parquet(PROCESSED / "events.parquet")
    pairs = pd.read_parquet(PROCESSED / "matched_pairs.parquet")
    path = TABLES / "finish_revision.json"
    payload = {}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    logger.info("Hourly minimum")
    payload["hourly"] = hourly_contrast(events, pairs, cfg)
    logger.info("Soil moisture")
    payload["soil"] = soil_sentence(events, cfg)
    write_json(path, payload)
    logger.info("Late results written")


def main() -> None:
    logger = setup_logging("finish_revision")
    cfg = load_config()
    events = pd.read_parquet(PROCESSED / "events.parquet")
    pairs = pd.read_parquet(PROCESSED / "matched_pairs.parquet")
    screening = pd.read_parquet(PROCESSED / "station_screening.parquet")
    logger.info("GAGES-II interactions")
    gages = gages2_models(events, cfg)
    logger.info("Matched daily difference")
    daily = matched_daily(events, pairs, cfg)
    daily.to_csv(TABLES / "matched_daily_difference.csv", index=False)
    logger.info("Regional subsets")
    regions = regional_effects(pairs, screening, cfg)
    regions.to_csv(TABLES / "regional_effects.csv", index=False)
    logger.info("Cropland influence")
    influence = crop_influence(events, cfg)
    logger.info("Water-quality subset")
    chemistry = chemistry_contrast(events, pairs, cfg)
    payload = {
        "gages2": gages,
        "crop_influence": influence,
        "regions": regions.to_dict(orient="records"),
        "chemistry": chemistry,
    }
    write_json(TABLES / "finish_revision.json", payload)
    logger.info("Finish revision written")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "late":
        late()
    elif len(sys.argv) > 1 and sys.argv[1] == "chemistry":
        cfg = load_config()
        events = pd.read_parquet(PROCESSED / "events.parquet")
        pairs = pd.read_parquet(PROCESSED / "matched_pairs.parquet")
        path = TABLES / "finish_revision.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["chemistry"] = chemistry_contrast(events, pairs, cfg)
        write_json(path, payload)
    elif len(sys.argv) > 1 and sys.argv[1] == "refresh":
        logger = setup_logging("finish_refresh")
        cfg = load_config()
        events = pd.read_parquet(PROCESSED / "events.parquet")
        pairs = pd.read_parquet(PROCESSED / "matched_pairs.parquet")
        path = TABLES / "finish_revision.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        logger.info("Refresh influence and chemistry")
        payload["crop_influence"] = crop_influence(events, cfg)
        payload["chemistry"] = chemistry_contrast(events, pairs, cfg)
        write_json(path, payload)
        logger.info("Refresh written")
    else:
        main()
