"""Run the analysis stages after the USGS download has finished."""

from __future__ import annotations

import argparse

from concurrent.futures import ThreadPoolExecutor

from build_events import build_event_table
from gee_export import run_daymet, run_gee, run_landcover
from models import run_models
from qc import build_station_day
from restore_split_tables import restore
from stats_analysis import run_statistics
from utils import load_config, setup_logging


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        default="all",
        choices=["qc", "events", "gee", "landcover", "daymet", "stats", "models", "all"],
    )
    args = parser.parse_args()
    logger = setup_logging("pipeline")
    restore()
    cfg = load_config()
    stage = args.stage
    if stage in {"qc", "all"}:
        logger.info("Quality control")
        build_station_day(cfg)
    if stage in {"events", "all"}:
        logger.info("Events")
        build_event_table(cfg)
    daymet_future = None
    daymet_pool = None
    if stage == "gee":
        logger.info("Earth Engine basins, land cover, and Daymet")
        run_gee()
    if stage in {"landcover", "all"}:
        logger.info("NLDI basins and NLCD epochs")
        try:
            run_landcover()
        except Exception:
            logger.exception("Land-cover stage failed; the oxygen contrast does not require it")
    if stage == "all":
        daymet_pool = ThreadPoolExecutor(max_workers=1)
        daymet_future = daymet_pool.submit(run_daymet)
    if stage == "daymet":
        logger.info("Daymet basin means")
        run_daymet()
    if stage in {"stats", "all"}:
        logger.info("Statistics")
        run_statistics()
    if daymet_future is not None:
        logger.info("Waiting for Daymet")
        try:
            daymet_future.result()
        except Exception:
            logger.exception("Daymet stage failed; the oxygen model will run without meteorological inputs")
        finally:
            daymet_pool.shutdown(wait=False)
    if stage in {"models", "all"}:
        logger.info("Models")
        run_models()
    _ = cfg


if __name__ == "__main__":
    main()
