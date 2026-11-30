"""NLDI basins plus Earth Engine land-cover epochs and Daymet basin means."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely.geometry import shape

from utils import PROCESSED, RAW, load_config, setup_logging

NLCD_LAND = {21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82, 90, 95}


def _initialize(project: str) -> None:
    delay = 30
    last = None
    for _ in range(8):
        try:
            ee.Initialize(project=project)
            ee.data.setDeadline(180000)
            return
        except Exception as exc:  # noqa: BLE001 - restricted-mode 429s clear after the previous request ends.
            last = exc
            time.sleep(delay)
            delay = min(delay * 2, 120)
    raise RuntimeError(f"Earth Engine did not initialize: {last}") from last


def _get_info(obj, attempts: int = 6):
    """Earth Engine getInfo with backoff. The project is in restricted mode, so calls stay serial."""
    delay = 20
    last = None
    for _ in range(attempts):
        try:
            return obj.getInfo()
        except Exception as exc:  # noqa: BLE001 - 429 and transient EE errors are retried.
            last = exc
            time.sleep(delay)
            delay = min(delay * 2, 180)
    raise RuntimeError(f"Earth Engine request failed after retries: {last}") from last


def fetch_basins(station_ids: list[str], force: bool = False) -> gpd.GeoDataFrame:
    logger = setup_logging("basins")
    out_path = RAW / "nldi" / "basins.gpkg"
    if out_path.exists() and not force:
        return gpd.read_file(out_path)
    rows = []
    for i, site in enumerate(station_ids, start=1):
        dest = RAW / "nldi" / f"{site}.geojson"
        if dest.exists() and not force:
            payload = json.loads(dest.read_text(encoding="utf-8"))
        else:
            url = f"https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{site}/basin"
            try:
                response = requests.get(url, timeout=90, headers={"User-Agent": "hydro-whiplash-research"})
            except requests.RequestException as exc:
                logger.warning("NLDI failed %s: %s", site, exc)
                continue
            if response.status_code != 200:
                logger.warning("NLDI HTTP %s for %s", response.status_code, site)
                continue
            payload = response.json()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(response.text, encoding="utf-8")
            time.sleep(0.05)
        geometry = payload.get("geometry")
        if geometry is None and payload.get("features"):
            geometry = payload["features"][0].get("geometry")
        if not geometry:
            continue
        geom = shape(geometry)
        if geom.is_empty:
            continue
        rows.append({"station_id": site, "geometry": geom})
        if i % 25 == 0:
            logger.info("NLDI basins %s/%s", i, len(station_ids))
    frame = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    if frame.empty:
        raise RuntimeError("No NLDI basins were retrieved")
    equal_area = frame.to_crs(5070)
    frame["nldi_area_km2"] = equal_area.area / 1e6
    frame["geometry"] = frame.geometry.simplify(0.005, preserve_topology=True)
    equal_simple = frame.to_crs(5070)
    frame["simple_area_km2"] = equal_simple.area / 1e6
    frame["simplify_rel_change"] = (frame["simple_area_km2"] - frame["nldi_area_km2"]).abs() / frame["nldi_area_km2"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_file(out_path, driver="GPKG")
    logger.info("Saved %s basins", len(frame))
    return frame


def _feature_collection(basins: gpd.GeoDataFrame) -> ee.FeatureCollection:
    features = []
    for row in basins.itertuples(index=False):
        geom = ee.Geometry(row.geometry.__geo_interface__, proj="EPSG:4326", geodesic=False)
        features.append(ee.Feature(geom, {"station_id": str(row.station_id)}))
    return ee.FeatureCollection(features)


def _land_fractions(histogram: dict) -> dict:
    counts = {}
    for key, value in (histogram or {}).items():
        try:
            counts[int(float(key))] = float(value)
        except (TypeError, ValueError):
            continue
    land = sum(value for key, value in counts.items() if key in NLCD_LAND)
    if land <= 0:
        return {"crop_frac": np.nan, "pasture_frac": np.nan, "developed_frac": np.nan, "land_pixels": 0}
    return {
        "crop_frac": counts.get(82, 0.0) / land,
        "pasture_frac": counts.get(81, 0.0) / land,
        "developed_frac": sum(counts.get(k, 0.0) for k in (21, 22, 23, 24)) / land,
        "land_pixels": land,
    }


def export_landcover(basins: gpd.GeoDataFrame, cfg: dict) -> pd.DataFrame:
    logger = setup_logging("gee_landcover")
    _initialize(cfg["gee_project"])
    dest = PROCESSED / "basin_year.parquet"
    epochs = cfg["gee"]["nlcd_epochs"]
    rows = []
    batch = int(cfg["gee"]["basins_per_batch"])
    for epoch in epochs:
        image = ee.Image(epoch["id"])
        landcover = image.select("landcover")
        impervious = image.select("impervious").updateMask(landcover.neq(11).And(landcover.gt(0))).divide(100)
        for start in range(0, len(basins), batch):
            cache_path = RAW / "gee" / "nlcd" / f"{int(epoch['year'])}_{start}.parquet"
            if cache_path.exists():
                rows.extend(pd.read_parquet(cache_path).to_dict(orient="records"))
                logger.info("NLCD %s batch %s cached", epoch["year"], start)
                continue
            chunk = basins.iloc[start : start + batch]
            if "nldi_area_km2" in chunk.columns:
                large_mask = chunk["nldi_area_km2"].astype(float) > 50000
            else:
                large_mask = pd.Series(False, index=chunk.index)
            parts = [(chunk.loc[~large_mask], int(cfg["gee"]["nlcd_scale"]))]
            for _, one in chunk.loc[large_mask].iterrows():
                parts.append((chunk.loc[[one.name]], 1000))
            hist = {}
            imperv = {}
            for part, scale in parts:
                if part.empty:
                    continue
                tile = max(int(cfg["gee"]["tile_scale"]), 8 if scale >= 1000 else int(cfg["gee"]["tile_scale"]))
                collection = _feature_collection(part)
                hist_fc = landcover.reduceRegions(
                    collection=collection,
                    reducer=ee.Reducer.frequencyHistogram(),
                    scale=scale,
                    tileScale=tile,
                )
                imp_fc = impervious.reduceRegions(
                    collection=collection,
                    reducer=ee.Reducer.mean(),
                    scale=scale,
                    tileScale=tile,
                )
                for feature in _get_info(hist_fc)["features"]:
                    props = feature["properties"]
                    hist[str(props["station_id"])] = props.get("histogram", {})
                for feature in _get_info(imp_fc)["features"]:
                    props = feature["properties"]
                    imperv[str(props["station_id"])] = props.get("mean", np.nan)
            for site in chunk["station_id"].astype(str):
                fractions = _land_fractions(hist.get(site, {}))
                area = np.nan
                if "nldi_area_km2" in chunk.columns:
                    match = chunk.loc[chunk["station_id"].astype(str).eq(site), "nldi_area_km2"]
                    if len(match):
                        area = float(match.iloc[0])
                fractions.update(
                    {
                        "station_id": site,
                        "epoch": int(epoch["year"]),
                        "nlcd_id": epoch["id"],
                        "imperv_frac": imperv.get(site, np.nan),
                        "nlcd_scale_m": 1000 if area > 50000 else int(cfg["gee"]["nlcd_scale"]),
                    }
                )
                rows.append(fractions)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows[-len(chunk):]).to_parquet(cache_path, index=False)
            logger.info("NLCD %s batch %s", epoch["year"], start)
            time.sleep(2)
    epoch_table = pd.DataFrame(rows)
    years = list(range(2010, 2026))
    expanded = []
    for year in years:
        eligible = [int(item["year"]) for item in epochs if int(item["year"]) <= year - 1]
        chosen = max(eligible) if eligible else int(epochs[0]["year"])
        part = epoch_table[epoch_table["epoch"] == chosen].copy()
        part["year"] = year
        expanded.append(part)
    basin_year = pd.concat(expanded, ignore_index=True)
    basin_year["data_version"] = "NLCD epoch snapshot, most recent epoch at or before year-1"
    PROCESSED.mkdir(parents=True, exist_ok=True)
    basin_year.to_parquet(dest, index=False)
    logger.info("Land-cover rows %s", len(basin_year))
    return basin_year


def _canon_site(value) -> str:
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if text.isdigit() and len(text) < 8:
        return text.zfill(8)
    return text


def _known_station_lookup() -> dict[str, str]:
    known: list[str] = []
    gpkg = RAW / "nldi" / "usable_basins.gpkg"
    if gpkg.exists():
        known.extend(gpd.read_file(gpkg)["station_id"].astype(str).tolist())
    screening = PROCESSED / "station_screening.parquet"
    if screening.exists():
        known.extend(pd.read_parquet(screening, columns=["station_id"])["station_id"].astype(str).tolist())
    lookup: dict[str, str] = {}
    for site in known:
        text = _canon_site(site)
        lookup.setdefault(text.lstrip("0"), text)
    return lookup


def _restore_station_ids(values: pd.Series) -> pd.Series:
    lookup = _known_station_lookup()
    return values.map(lambda value: lookup.get(_canon_site(value).lstrip("0"), _canon_site(value)))


def _assemble_daymet(out_dir, bands: list[str]) -> pd.DataFrame:
    frames = []
    for path in sorted(out_dir.glob("*.csv")):
        if path.stat().st_size == 0:
            continue
        frames.append(pd.read_csv(path, dtype={"station_id": str}))
    if not frames:
        raise RuntimeError("No Daymet tables were exported")
    climate = pd.concat(frames, ignore_index=True)
    climate["date"] = pd.to_datetime(climate["date"])
    climate["station_id"] = _restore_station_ids(climate["station_id"])
    for column in bands:
        if column in climate:
            climate[column] = pd.to_numeric(climate[column], errors="coerce")
    if "prcp" in climate:
        climate.loc[climate["prcp"] < 0, "prcp"] = np.nan
    if {"srad", "dayl"}.issubset(climate.columns):
        climate["srad_mj"] = climate["srad"] * climate["dayl"] / 1e6
    if {"tmin", "tmax"}.issubset(climate.columns):
        climate["tmean"] = (climate["tmin"] + climate["tmax"]) / 2
    climate = climate.drop_duplicates(["station_id", "date"])
    return climate


def _month_starts(start: str, end: str) -> list[tuple[str, str]]:
    stamps = pd.date_range(start, end, freq="MS")
    out = []
    for stamp in stamps:
        nxt = stamp + pd.offsets.MonthBegin(1)
        out.append((stamp.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
    return out


def _daymet_month(start_i: int, start: str, end: str, collection, cfg: dict, collection_id: str, bands: list[str], out_dir) -> str:
    dest = out_dir / f"batch{start_i:03d}_{start[:7]}.csv"
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    images = ee.ImageCollection(collection_id).filterDate(start, end).select(bands)

    def summarize(image):
        reduced = image.reduceRegions(
            collection=collection,
            reducer=ee.Reducer.mean(),
            scale=int(cfg["gee"]["daymet_scale"]),
            tileScale=int(cfg["gee"]["tile_scale"]),
        )
        return reduced.map(lambda feature: ee.Feature(None, feature.toDictionary()).set("date", image.date().format("YYYY-MM-dd")))

    table = ee.FeatureCollection(images.map(summarize)).flatten()
    last_error = None
    for _attempt in range(2):
        try:
            features = _get_info(table)["features"]
            last_error = None
            break
        except Exception as exc:  # noqa: BLE001 - a failed month is left unwritten so a later run retries it.
            last_error = exc
            time.sleep(20)
    if last_error is not None:
        return f"fail {start} {last_error}"
    rows = []
    for feature in features:
        props = feature.get("properties", {})
        props["batch"] = start_i
        if "station_id" in props:
            props["station_id"] = _canon_site(props["station_id"])
        rows.append(props)
    frame = pd.DataFrame(rows)
    if "station_id" in frame:
        frame["station_id"] = _restore_station_ids(frame["station_id"])
    frame.to_csv(dest, index=False)
    return f"ok {start[:7]} {len(rows)}"


def export_daymet(basins: gpd.GeoDataFrame, cfg: dict) -> pd.DataFrame:
    logger = setup_logging("gee_daymet")
    _initialize(cfg["gee_project"])
    out_dir = RAW / "gee" / "daymet"
    out_dir.mkdir(parents=True, exist_ok=True)
    periods = cfg["periods"]
    bands = cfg["gee"]["daymet_bands"]
    batch_size = int(cfg["gee"]["basins_per_batch"])
    collection_id = cfg["gee"]["daymet"]
    for start_i in range(0, len(basins), batch_size):
        chunk = basins.iloc[start_i : start_i + batch_size]
        collection = _feature_collection(chunk)
        months = _month_starts(periods["climate_start"], periods["climate_end"])
        with ThreadPoolExecutor(max_workers=1) as pool:
            futures = [
                pool.submit(_daymet_month, start_i, start, end, collection, cfg, collection_id, bands, out_dir)
                for start, end in months
            ]
            for future in as_completed(futures):
                message = future.result()
                if message.startswith("fail"):
                    logger.warning("Daymet %s", message)
                elif message.startswith("ok"):
                    logger.info("Daymet batch %s %s", start_i, message)
    climate = _assemble_daymet(out_dir, bands)
    dest = PROCESSED / "basin_day_climate.parquet"
    climate.to_parquet(dest, index=False)
    logger.info("Daymet rows %s", len(climate))
    return climate


def _usable_basins(station_ids: list[str]) -> gpd.GeoDataFrame:
    basins = fetch_basins(station_ids)
    attributes = pd.read_parquet(RAW / "usgs" / "site_attributes.parquet")
    attributes["site_no"] = attributes["site_no"].astype(str)
    merged = basins.merge(attributes[["site_no", "drain_km2"]], left_on="station_id", right_on="site_no", how="left")
    merged["area_rel_diff"] = (merged["nldi_area_km2"] - merged["drain_km2"]).abs() / merged["drain_km2"]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    merged[["station_id", "nldi_area_km2", "drain_km2", "area_rel_diff", "simplify_rel_change"]].to_csv(
        PROCESSED / "basin_area_check.csv", index=False
    )
    usable = merged[merged["area_rel_diff"].isna() | (merged["area_rel_diff"] <= 0.15)].copy()
    usable_path = RAW / "nldi" / "usable_basins.gpkg"
    if usable_path.exists():
        usable_path.unlink()
    usable.to_file(usable_path, driver="GPKG")
    return usable


def run_landcover(station_ids: list[str] | None = None) -> None:
    cfg = load_config()
    if station_ids is None:
        screening = pd.read_parquet(PROCESSED / "station_screening.parquet")
        station_ids = screening.loc[screening["baseline_ok"], "station_id"].astype(str).tolist()
    usable = _usable_basins(station_ids)
    export_landcover(usable, cfg)


def run_daymet() -> None:
    cfg = load_config()
    usable = gpd.read_file(RAW / "nldi" / "usable_basins.gpkg")
    export_daymet(usable, cfg)


def run_gee(station_ids: list[str] | None = None) -> None:
    run_landcover(station_ids)
    run_daymet()


if __name__ == "__main__":
    run_gee()
