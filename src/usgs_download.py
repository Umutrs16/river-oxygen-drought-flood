"""USGS NWIS inventory and daily-value download.

The executed downloader uses the public WaterServices RDB endpoints. Raw responses
are gzipped, hashed, and parsed without averaging duplicate sensors.
"""

from __future__ import annotations

import gzip
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import numpy as np
import pandas as pd
import requests

from oxygen import CFS_TO_M3S, FT_TO_M, SQMI_TO_KM2
from utils import RAW, load_config, setup_logging, write_json

USGS_SITE = "https://waterservices.usgs.gov/nwis/site/"
USGS_DV = "https://waterservices.usgs.gov/nwis/dv/"
USER_AGENT = "hydro-whiplash-research (academic reproducibility; public NWIS daily values)"
CONUS_STATES = [
    "al", "az", "ar", "ca", "co", "ct", "de", "dc", "fl", "ga", "id", "il", "in", "ia",
    "ks", "ky", "la", "me", "md", "ma", "mi", "mn", "ms", "mo", "mt", "ne", "nv", "nh",
    "nj", "nm", "ny", "nc", "nd", "oh", "ok", "or", "pa", "ri", "sc", "sd", "tn", "tx",
    "ut", "vt", "va", "wa", "wv", "wi", "wy",
]
VALUE_COL = re.compile(r"^(\d+)_(\d{5})_(\d{5})$")
TIDAL_RE = re.compile(r"tidal|estuary|oceanfront|salt marsh", re.I)


def canon_site(value) -> str:
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if text.isdigit() and len(text) < 8:
        return text.zfill(8)
    return text


def parse_rdb(text: str) -> tuple[pd.DataFrame, list[str]]:
    comments, rows = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            comments.append(line)
        else:
            rows.append(line)
    if len(rows) < 3:
        return pd.DataFrame(), comments
    header = rows[0].split("\t")
    data = [line.split("\t") for line in rows[2:]]
    width = len(header)
    data = [row[:width] + [""] * (width - len(row)) for row in data]
    return pd.DataFrame(data, columns=header), comments


def usgs_get(url: str, params: dict, timeout: int = 240, attempts: int = 6) -> requests.Response:
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
    last_error = None
    for attempt in range(attempts):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(min(60, 2**attempt))
            continue
        if response.status_code == 200 and not response.text.lstrip().startswith("<!DOCTYPE"):
            return response
        last_error = RuntimeError(f"HTTP {response.status_code} for {response.url}")
        time.sleep(min(60, 2**attempt))
    raise RuntimeError(f"USGS request failed: {last_error}")


def _save_text(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)


def _load_text(path) -> str:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return handle.read()


def inventory_sites(force: bool = False) -> pd.DataFrame:
    logger = setup_logging("usgs_inventory")
    frames = []
    out_dir = RAW / "usgs" / "inventory"
    for state in CONUS_STATES:
        path = out_dir / f"{state}.rdb.gz"
        if path.exists() and not force:
            text = _load_text(path)
        else:
            logger.info("Inventory %s", state)
            try:
                response = usgs_get(
                    USGS_SITE,
                    {
                        "format": "rdb",
                        "stateCd": state,
                        "siteStatus": "all",
                        "parameterCd": "00300",
                        "hasDataTypeCd": "dv",
                    },
                )
            except RuntimeError as exc:
                logger.error("Inventory failed for %s: %s", state, exc)
                fallback = {
                    "ma": "-73.53,41.23,-69.90,42.89",
                }.get(state)
                if not fallback:
                    continue
                try:
                    response = usgs_get(
                        USGS_SITE,
                        {
                            "format": "rdb",
                            "bBox": fallback,
                            "siteStatus": "all",
                            "parameterCd": "00300",
                            "hasDataTypeCd": "dv",
                        },
                    )
                except RuntimeError as exc2:
                    logger.error("Bounding-box inventory failed for %s: %s", state, exc2)
                    continue
            text = response.text
            _save_text(path, text)
            time.sleep(0.2)
        frame, _ = parse_rdb(text)
        if not frame.empty:
            frame["source_state"] = state
            frames.append(frame)
    sites = pd.concat(frames, ignore_index=True)
    sites["site_no"] = sites["site_no"].map(canon_site)
    sites = sites.drop_duplicates("site_no")
    for col in ("dec_lat_va", "dec_long_va"):
        sites[col] = pd.to_numeric(sites[col], errors="coerce")
    sites["huc02"] = sites["huc_cd"].astype(str).str.strip().str[:2]
    sites["station_nm"] = sites["station_nm"].astype(str)
    keep = sites["site_tp_cd"].astype(str).str.startswith("ST")
    keep &= sites["huc02"].isin([f"{i:02d}" for i in range(1, 19)])
    keep &= ~sites["station_nm"].str.contains(TIDAL_RE, na=False)
    sites = sites.loc[keep].copy()
    sites["site_no"] = sites["site_no"].astype(str)
    dest = RAW / "usgs" / "site_inventory.parquet"
    sites.to_parquet(dest, index=False)
    logger.info("Inventory retained %s stream sites", len(sites))
    return sites


def _catalog_batches(site_ids: list[str], force: bool = False) -> pd.DataFrame:
    logger = setup_logging("usgs_catalog")
    frames = []
    out_dir = RAW / "usgs" / "catalog"
    for i in range(0, len(site_ids), 25):
        batch = site_ids[i : i + 25]
        path = out_dir / f"batch_{i:05d}.rdb.gz"
        if path.exists() and not force:
            text = _load_text(path)
        else:
            logger.info("Series catalog %s-%s", i, i + len(batch))
            response = usgs_get(
                USGS_SITE,
                {
                    "format": "rdb",
                    "sites": ",".join(batch),
                    "seriesCatalogOutput": "true",
                    "outputDataTypeCd": "dv",
                    "parameterCd": "00060,00300,00010",
                },
            )
            text = response.text
            _save_text(path, text)
            time.sleep(0.1)
        frame, _ = parse_rdb(text)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    catalog = pd.concat(frames, ignore_index=True)
    catalog["site_no"] = catalog["site_no"].map(canon_site)
    catalog.to_parquet(RAW / "usgs" / "series_catalog.parquet", index=False)
    logger.info("Catalog rows %s", len(catalog))
    return catalog


def _overlap_years(begin, end, start, stop) -> float:
    if pd.isna(begin) or pd.isna(end):
        return 0.0
    left = max(pd.Timestamp(begin), pd.Timestamp(start))
    right = min(pd.Timestamp(end), pd.Timestamp(stop))
    if right < left:
        return 0.0
    return (right - left).days / 365.25


def select_candidates(sites: pd.DataFrame, catalog: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    logger = setup_logging("usgs_select")
    catalog = catalog.copy()
    catalog["parm_cd"] = catalog["parm_cd"].astype(str).str.strip().str.zfill(5)
    catalog["stat_cd"] = catalog["stat_cd"].astype(str).str.strip().str.zfill(5)
    catalog["begin_date"] = pd.to_datetime(catalog["begin_date"], errors="coerce")
    catalog["end_date"] = pd.to_datetime(catalog["end_date"], errors="coerce")
    catalog["count_nu"] = pd.to_numeric(catalog["count_nu"], errors="coerce").fillna(0)
    dv = catalog[catalog["data_type_cd"].astype(str).str.strip().eq("dv")]
    pieces = []
    for parm, stat, label in (
        ("00060", "00003", "q"),
        ("00300", "00003", "do"),
        ("00300", "00002", "do_min"),
        ("00010", "00003", "tw"),
    ):
        part = dv[(dv["parm_cd"] == parm) & (dv["stat_cd"] == stat)].copy()
        if part.empty:
            continue
        part = part.sort_values(["count_nu", "begin_date"], ascending=[False, True])
        part = part.drop_duplicates("site_no")
        keep = part[["site_no", "begin_date", "end_date", "count_nu", "ts_id"]].rename(
            columns={
                "begin_date": f"{label}_begin",
                "end_date": f"{label}_end",
                "count_nu": f"{label}_count",
                "ts_id": f"{label}_ts",
            }
        )
        pieces.append(keep.set_index("site_no"))
    meta = sites.set_index("site_no")
    merged = meta.join(pieces, how="left")
    screen = cfg["screening"]
    merged["do_overlap_years"] = [
        _overlap_years(b, e, "2010-01-01", "2025-12-31")
        for b, e in zip(merged["do_begin"], merged["do_end"], strict=False)
    ]
    merged["tw_overlap_years"] = [
        _overlap_years(b, e, "2010-01-01", "2025-12-31")
        for b, e in zip(merged.get("tw_begin", pd.Series(index=merged.index)), merged.get("tw_end", pd.Series(index=merged.index)), strict=False)
    ]
    ok = merged["q_begin"].notna() & merged["do_begin"].notna()
    ok &= merged["q_begin"] <= pd.Timestamp(screen["min_q_begin"])
    ok &= merged["q_end"] >= pd.Timestamp(screen["min_q_end"])
    ok &= merged["do_overlap_years"] >= float(screen["min_overlap_years"])
    if screen.get("require_temperature", True):
        ok &= merged["tw_overlap_years"] >= float(screen["min_overlap_years"])
    chosen = merged.loc[ok].copy()
    cap = int(screen["max_sites_per_huc2"])
    total_cap = int(screen["max_sites"])
    if chosen.empty:
        logger.warning("No sites passed the period-of-record screen")
        empty = merged.head(0).reset_index()
        empty.to_parquet(RAW / "usgs" / "candidates.parquet", index=False)
        return empty
    parts = []
    for _, group in chosen.groupby("huc02"):
        parts.append(group.sort_values(["do_count", "do_overlap_years"], ascending=False).head(cap))
    capped = pd.concat(parts).sort_values(["do_count", "do_overlap_years"], ascending=False).head(total_cap)
    capped = capped.reset_index()
    capped["site_no"] = capped["site_no"].astype(str)
    dest = RAW / "usgs" / "candidates.parquet"
    capped.to_parquet(dest, index=False)
    logger.info("Candidates %s of %s inventoried; capped %s", int(ok.sum()), len(sites), len(capped))
    return capped


def _long_from_rdb(text: str) -> tuple[pd.DataFrame, list[str]]:
    frame, comments = parse_rdb(text)
    if frame.empty or "datetime" not in frame.columns:
        return pd.DataFrame(), comments
    pieces = []
    for column in frame.columns:
        match = VALUE_COL.match(column)
        code_col = f"{column}_cd"
        if not match or code_col not in frame.columns:
            continue
        pieces.append(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(frame["datetime"], errors="coerce"),
                    "ts_id": match.group(1),
                    "parm_cd": match.group(2),
                    "stat_cd": match.group(3),
                    "value": pd.to_numeric(frame[column], errors="coerce"),
                    "code": frame[code_col].fillna("").astype(str).str.strip(),
                }
            )
        )
    if not pieces:
        return pd.DataFrame(), comments
    long = pd.concat(pieces, ignore_index=True)
    long = long.dropna(subset=["date"])
    return long, comments


def _accepted_code(code: str) -> bool:
    tokens = [token for token in re.split(r"[\s,;]+", str(code).strip().upper()) if token]
    return tokens == ["A"]


def _pick_series(long: pd.DataFrame, parm: str, stat: str) -> pd.DataFrame:
    part = long[(long["parm_cd"] == parm) & (long["stat_cd"] == stat)].copy()
    if part.empty:
        return pd.DataFrame(columns=["date", "value", "code", "ts_id"])
    part["accepted"] = part["code"].map(_accepted_code) & part["value"].notna()
    ranked = (
        part.groupby("ts_id")["accepted"]
        .sum()
        .sort_values(ascending=False)
    )
    if ranked.empty:
        return pd.DataFrame(columns=["date", "value", "code", "ts_id"])
    # Tie-break already stable because groupby sorts labels; re-sort by count then ts id.
    order = ranked.reset_index().sort_values(["accepted", "ts_id"], ascending=[False, True])
    chosen = str(order.iloc[0]["ts_id"])
    keep = part[part["ts_id"] == chosen].sort_values("date").drop_duplicates("date", keep="first")
    keep = keep[["date", "value", "code"]].copy()
    keep["ts_id"] = chosen
    return keep


def _download_site(site: str, cfg: dict, force: bool = False) -> dict:
    dest = RAW / "usgs" / "daily" / f"{site}.parquet"
    if dest.exists() and not force:
        return {"site_no": site, "status": "cached", "rows": None}
    periods = cfg["periods"]
    q_response = usgs_get(
        USGS_DV,
        {
            "format": "rdb",
            "sites": site,
            "startDT": periods["q_download_start"],
            "endDT": periods["q_download_end"],
            "parameterCd": "00060",
            "statCd": "00003",
        },
    )
    wq_response = usgs_get(
        USGS_DV,
        {
            "format": "rdb",
            "sites": site,
            "startDT": periods["wq_download_start"],
            "endDT": periods["wq_download_end"],
            "parameterCd": "00300,00010",
            "statCd": "00002,00003",
        },
    )
    q_text, wq_text = q_response.text, wq_response.text
    if "cubic meters per second" in q_text.lower():
        q_factor = 1.0
        q_unit = "m3s"
    else:
        q_factor = CFS_TO_M3S
        q_unit = "cfs_converted"
    _save_text(RAW / "usgs" / "rdb" / f"{site}_q.rdb.gz", q_text)
    _save_text(RAW / "usgs" / "rdb" / f"{site}_wq.rdb.gz", wq_text)
    q_long, _ = _long_from_rdb(q_text)
    wq_long, _ = _long_from_rdb(wq_text)
    q = _pick_series(q_long, "00060", "00003")
    do_mean = _pick_series(wq_long, "00300", "00003")
    do_min = _pick_series(wq_long, "00300", "00002")
    tw_mean = _pick_series(wq_long, "00010", "00003")
    tw_min = _pick_series(wq_long, "00010", "00002")
    dates = pd.date_range(periods["q_download_start"], periods["q_download_end"], freq="D")
    daily = pd.DataFrame({"date": dates})

    def _merge(frame: pd.DataFrame, value_name: str, code_name: str, ts_name: str, factor: float = 1.0):
        if frame.empty:
            daily[value_name] = np.nan
            daily[code_name] = ""
            daily[ts_name] = ""
            return
        use = frame.rename(columns={"value": value_name, "code": code_name, "ts_id": ts_name})
        use[value_name] = use[value_name] * factor
        merged = daily.merge(use, on="date", how="left")
        daily[value_name] = merged[value_name].to_numpy()
        daily[code_name] = merged[code_name].fillna("").to_numpy()
        daily[ts_name] = merged[ts_name].fillna("").to_numpy()

    _merge(q, "Q_raw", "Q_code", "Q_ts", q_factor)
    _merge(do_mean, "DO_mean_raw", "DO_mean_code", "DO_mean_ts")
    _merge(do_min, "DO_min_raw", "DO_min_code", "DO_min_ts")
    _merge(tw_mean, "Tw_mean_raw", "Tw_mean_code", "Tw_mean_ts")
    _merge(tw_min, "Tw_min_raw", "Tw_min_code", "Tw_min_ts")
    daily.insert(0, "station_id", site)
    daily["q_unit_source"] = q_unit
    dest.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(dest, index=False)
    return {"site_no": site, "status": "downloaded", "rows": int(len(daily))}


def download_candidates(candidates: pd.DataFrame, cfg: dict, workers: int = 4, force: bool = False) -> pd.DataFrame:
    logger = setup_logging("usgs_download")
    sites = candidates["site_no"].map(canon_site).tolist()
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_site, site, cfg, force): site for site in sites}
        done = 0
        for future in as_completed(futures):
            site = futures[future]
            done += 1
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001 - keep the batch moving and record the site.
                logger.exception("Failed %s", site)
                results.append({"site_no": site, "status": "error", "rows": None, "error": str(exc)})
            if done % 10 == 0 or done == len(sites):
                logger.info("Downloaded %s/%s", done, len(sites))
    report = pd.DataFrame(results)
    report.to_csv(RAW / "usgs" / "download_report.csv", index=False)
    n_ok = int(report["status"].isin(["downloaded", "cached"]).sum())
    logger.info("Daily files ready for %s sites", n_ok)
    return report


def download_site_attributes(site_ids: list[str], force: bool = False) -> pd.DataFrame:
    logger = setup_logging("usgs_attributes")
    dest = RAW / "usgs" / "site_attributes.parquet"
    if dest.exists() and not force:
        return pd.read_parquet(dest)
    frames = []
    for i in range(0, len(site_ids), 40):
        batch = site_ids[i : i + 40]
        logger.info("Attributes %s-%s", i, i + len(batch))
        response = usgs_get(
            USGS_SITE,
            {"format": "rdb", "sites": ",".join(batch), "siteOutput": "expanded", "siteStatus": "all"},
        )
        frame, comments = parse_rdb(response.text)
        if frame.empty:
            continue
        comment_text = "\n".join(comments).lower()
        if "square kilometers" in comment_text or "sq km" in comment_text:
            area_factor = 1.0
        else:
            area_factor = SQMI_TO_KM2
        frame["site_no"] = frame["site_no"].map(canon_site)
        frame["drain_area_sqmi"] = pd.to_numeric(frame["drain_area_va"], errors="coerce")
        frame["drain_km2"] = frame["drain_area_sqmi"] * area_factor
        frame["alt_ft"] = pd.to_numeric(frame["alt_va"], errors="coerce")
        frame["alt_m"] = frame["alt_ft"] * FT_TO_M
        frame["dec_lat_va"] = pd.to_numeric(frame["dec_lat_va"], errors="coerce")
        frame["dec_long_va"] = pd.to_numeric(frame["dec_long_va"], errors="coerce")
        frames.append(
            frame[
                [
                    "site_no",
                    "station_nm",
                    "site_tp_cd",
                    "dec_lat_va",
                    "dec_long_va",
                    "huc_cd",
                    "state_cd",
                    "drain_area_sqmi",
                    "drain_km2",
                    "alt_ft",
                    "alt_m",
                    "alt_datum_cd",
                ]
            ]
        )
        time.sleep(0.1)
    attributes = pd.concat(frames, ignore_index=True).drop_duplicates("site_no")
    attributes.to_parquet(dest, index=False)
    potomac = attributes.loc[attributes["site_no"] == "01646500", "drain_area_sqmi"]
    if len(potomac):
        value = float(potomac.iloc[0])
        logger.info("Unit check 01646500 drainage area = %.1f square miles", value)
        if abs(value - 11560) > 50:
            logger.warning("Unexpected Potomac drainage area; review unit conversion")
    write_json(RAW / "usgs" / "attribute_note.json", {"area_unit": "square miles converted to km2", "altitude_unit": "feet converted to m"})
    return attributes


def run_download(force: bool = False, workers: int = 4) -> pd.DataFrame:
    cfg = load_config()
    sites = inventory_sites(force=force)
    catalog = _catalog_batches(sites["site_no"].tolist(), force=force)
    candidates = select_candidates(sites, catalog, cfg)
    download_site_attributes(candidates["site_no"].tolist(), force=force)
    return download_candidates(candidates, cfg, workers=workers, force=force)


if __name__ == "__main__":
    run_download()
