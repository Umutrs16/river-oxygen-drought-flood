"""Basin-mean ERA5-Land soil moisture for the stations with a usable watershed.

This is the optional antecedent-moisture table. It does not replace Daymet and
it does not enter the locked oxygen contrast unless a later model step joins it.
Months are cached, so an interrupted export continues at the next run.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

from gee_export import _daymet_month, _feature_collection, _initialize, _month_starts
from utils import PROCESSED, RAW, load_config, setup_logging


def export_soil() -> None:
    logger = setup_logging("era5_soil")
    cfg = load_config()
    local = dict(cfg)
    local["gee"] = dict(cfg["gee"])
    local["gee"]["daymet_scale"] = 11132
    basins = gpd.read_file(RAW / "nldi" / "usable_basins.gpkg")
    _initialize(local["gee_project"])
    out_dir = RAW / "gee" / "era5"
    out_dir.mkdir(parents=True, exist_ok=True)
    periods = local["periods"]
    bands = ["volumetric_soil_water_layer_1"]
    collection_id = "ECMWF/ERA5_LAND/DAILY_AGGR"
    batch_size = int(local["gee"]["basins_per_batch"])
    for start_i in range(0, len(basins), batch_size):
        chunk = basins.iloc[start_i : start_i + batch_size]
        collection = _feature_collection(chunk)
        for start, end in _month_starts(periods["climate_start"], periods["climate_end"]):
            message = _daymet_month(start_i, start, end, collection, local, collection_id, bands, out_dir)
            if message.startswith("fail"):
                logger.warning("ERA5 %s", message)
            elif message.startswith("ok"):
                logger.info("ERA5 batch %s %s", start_i, message)
    frames = []
    for path in sorted(out_dir.glob("batch*.csv")):
        frames.append(pd.read_csv(path, dtype={"station_id": str}))
    if not frames:
        logger.warning("No ERA5 months were saved")
        return
    soil = pd.concat(frames, ignore_index=True)
    soil.to_parquet(PROCESSED / "basin_soil_moisture.parquet", index=False)
    logger.info("ERA5 rows %s", len(soil))


if __name__ == "__main__":
    export_soil()
