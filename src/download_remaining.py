"""Download the public tables that were still missing.

GAGES-II is the 2011 basin-characteristic workbook. Water Quality Portal rows are
discrete samples at the analysis stations. Instantaneous dissolved oxygen is
saved year by year so an interrupted download can resume. None of these files
changes the locked event definition.
"""

from __future__ import annotations

import gzip
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from usgs_download import USER_AGENT, usgs_get
from utils import PROCESSED, RAW, setup_logging

HEADERS = {"User-Agent": USER_AGENT}
WQP_NAMES = [
    "Turbidity",
    "Nitrate",
    "Inorganic nitrogen (nitrate and nitrite)",
    "Phosphorus",
    "Organic carbon",
]


def _get(url: str, params: dict | None = None, timeout: int = 180) -> requests.Response:
    last = None
    for attempt in range(5):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        except requests.RequestException as exc:
            last = exc
            time.sleep(min(30, 2**attempt))
            continue
        if response.status_code == 200 and b"Just a moment" not in response.content[:400]:
            return response
        last = RuntimeError(f"HTTP {response.status_code}")
        time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"Download failed for {url}: {last}")


def download_huc(force: bool = False) -> Path:
    dest = RAW / "gis" / "huc2.geojson"
    if dest.exists() and not force:
        return dest
    response = _get(
        "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/FeatureServer/1/query",
        {
            "where": "1=1",
            "outFields": "huc2,name",
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "geojson",
            "maxAllowableOffset": "0.08",
        },
        timeout=180,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(response.content)
    return dest


def download_states(force: bool = False) -> Path:
    dest = RAW / "gis" / "states.geojson"
    if dest.exists() and not force:
        return dest
    response = _get(
        "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_1_states_provinces.geojson",
        timeout=120,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(response.content)
    return dest


def download_gages2(force: bool = False) -> Path:
    dest = RAW / "gages2" / "basinchar_and_report_sept_2011.zip"
    if dest.exists() and dest.stat().st_size > 1_000_000 and not force:
        return dest
    urls = [
        "https://water.usgs.gov/GIS/dsdl/basinchar_and_report_sept_2011.zip",
        "http://water.usgs.gov/GIS/dsdl/basinchar_and_report_sept_2011.zip",
    ]
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for url in urls:
        try:
            response = _get(url, timeout=300)
        except RuntimeError as exc:
            last = exc
            continue
        if response.content[:2] != b"PK":
            last = RuntimeError(f"{url} did not return a zip")
            continue
        dest.write_bytes(response.content)
        return dest
    raise RuntimeError(f"GAGES-II workbook was not retrieved: {last}")


def _station_ids() -> list[str]:
    screening = pd.read_parquet(PROCESSED / "station_screening.parquet")
    screening = screening[screening["baseline_ok"].fillna(False)]
    return sorted(screening["station_id"].astype(str).unique())


def download_wqp(force: bool = False) -> Path:
    dest = RAW / "wqp" / "results.csv.gz"
    if dest.exists() and not force:
        return dest
    stations = _station_ids()
    frames = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    for name in WQP_NAMES:
        for start in range(0, len(stations), 20):
            batch = stations[start:start + 20]
            siteids = ";".join(f"USGS-{site}" for site in batch)
            response = requests.post(
                "https://www.waterqualitydata.us/data/Result/search",
                data={
                    "siteid": siteids,
                    "characteristicName": name,
                    "startDateLo": "01-01-2010",
                    "startDateHi": "12-31-2025",
                    "mimeType": "csv",
                    "zip": "no",
                    "dataProfile": "narrowResult",
                },
                headers={**HEADERS, "Accept": "text/csv"},
                timeout=240,
            )
            response.raise_for_status()
            text = response.content.decode("utf-8", errors="replace")
            if not text.strip() or "OrganizationIdentifier" not in text.splitlines()[0]:
                raise RuntimeError(text[:400])
            frames.append(pd.read_csv(io.StringIO(text), dtype=str, low_memory=False))
            time.sleep(0.3)
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    with gzip.open(dest, "wt", encoding="utf-8") as handle:
        table.to_csv(handle, index=False)
    return dest


def _one_year(site: str, year: int, out: Path) -> str:
    path = out / f"{site}_{year}.rdb.gz"
    if path.exists():
        return f"skip {site} {year}"
    try:
        response = usgs_get(
            "https://waterservices.usgs.gov/nwis/iv/",
            {
                "format": "rdb",
                "sites": site,
                "startDT": f"{year}-01-01",
                "endDT": f"{year}-12-31",
                "parameterCd": "00300,00010",
                "siteStatus": "all",
            },
            timeout=180,
            attempts=4,
        )
    except RuntimeError as exc:
        return f"fail {site} {year} {exc}"
    text = response.text
    if "No sites found" in text or text.count("\n") < 8:
        path.write_bytes(gzip.compress(b""))
    else:
        path.write_bytes(gzip.compress(text.encode("utf-8")))
    return f"ok {site} {year} {path.stat().st_size}"


def download_instantaneous(force: bool = False) -> None:
    logger = setup_logging("iv_do")
    out = RAW / "usgs" / "iv"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for site in _station_ids():
        for year in range(2010, 2026):
            path = out / f"{site}_{year}.rdb.gz"
            if path.exists() and not force:
                continue
            jobs.append((site, year))
    logger.info("Station-years still to request %s", len(jobs))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_one_year, site, year, out) for site, year in jobs]
        for i, future in enumerate(as_completed(futures), start=1):
            message = future.result()
            if message.startswith("fail") or i % 25 == 0:
                logger.info("%s (%s/%s)", message, i, len(jobs))


def extract_gages2_csv() -> Path | None:
    archive = RAW / "gages2" / "basinchar_and_report_sept_2011.zip"
    if not archive.exists():
        return None
    target = RAW / "gages2" / "spreadsheets-in-csv-format"
    with zipfile.ZipFile(archive) as outer:
        names = outer.namelist()
        inner = next((name for name in names if name.lower().endswith("spreadsheets-in-csv-format.zip")), None)
        if inner is None:
            return None
        payload = outer.read(inner)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as inner_zip:
        inner_zip.extractall(target)
    return target


def main() -> None:
    logger = setup_logging("download_remaining")
    logger.info("HUC2 %s", download_huc())
    logger.info("States %s", download_states())
    try:
        logger.info("GAGES-II %s", download_gages2())
        logger.info("GAGES-II csv %s", extract_gages2_csv())
    except RuntimeError as exc:
        logger.warning("%s", exc)
    logger.info("WQP %s", download_wqp())
    download_instantaneous()
    logger.info("Remaining downloads finished")


if __name__ == "__main__":
    main()
