"""Instantaneous dissolved oxygen for matched-event windows.

A full station-year is skipped when that year file is already present. The
remaining requests cover only the seven days after each matched-event anchor.
Empty responses are saved so a later run does not repeat them.
"""

from __future__ import annotations

import gzip
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from usgs_download import usgs_get
from utils import PROCESSED, RAW, setup_logging


def _jobs() -> list[tuple[str, str, str, str]]:
    pairs = pd.read_parquet(PROCESSED / "matched_pairs.parquet", columns=["dtf_id", "control_id"])
    events = pd.read_parquet(PROCESSED / "events.parquet", columns=["event_id", "station_id", "t0"])
    wanted = set(pairs["dtf_id"]).union(set(pairs["control_id"]))
    events = events[events["event_id"].isin(wanted)].drop_duplicates("event_id")
    events["t0"] = pd.to_datetime(events["t0"])
    events["station_id"] = events["station_id"].astype(str)
    jobs = []
    for row in events.itertuples(index=False):
        start = pd.Timestamp(row.t0)
        end = start + pd.Timedelta(days=6)
        year_file = RAW / "usgs" / "iv" / f"{row.station_id}_{start.year}.rdb.gz"
        if year_file.exists() and year_file.stat().st_size > 200 and start.year == end.year:
            continue
        jobs.append((str(row.station_id), str(row.event_id), start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")))
    return jobs


def _one(job: tuple[str, str, str, str]) -> str:
    station, event_id, start, end = job
    dest = RAW / "usgs" / "iv_window" / f"{station}_{event_id}.rdb.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return f"skip {station} {event_id}"
    try:
        response = usgs_get(
            "https://waterservices.usgs.gov/nwis/iv/",
            {
                "format": "rdb",
                "sites": station,
                "startDT": start,
                "endDT": end,
                "parameterCd": "00300,00010",
                "siteStatus": "all",
            },
            timeout=90,
            attempts=3,
        )
    except RuntimeError as exc:
        return f"fail {station} {event_id} {exc}"
    text = response.text
    payload = b"" if ("No sites found" in text or text.count("\n") < 8) else text.encode("utf-8")
    dest.write_bytes(gzip.compress(payload))
    return f"ok {station} {event_id} {dest.stat().st_size}"


def main() -> None:
    logger = setup_logging("event_iv")
    jobs = _jobs()
    logger.info("Event windows to request %s", len(jobs))
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_one, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), start=1):
            message = future.result()
            if message.startswith("fail") or i % 50 == 0 or message.startswith("ok") and i <= 5:
                logger.info("%s (%s/%s)", message, i, len(jobs))
    logger.info("Event-window instantaneous download finished")


if __name__ == "__main__":
    main()
