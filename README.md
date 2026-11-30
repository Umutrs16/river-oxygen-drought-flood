# River oxygen responses to drought-to-flood transitions

Analysis code and derived tables for dissolved-oxygen contrasts between drought-to-flood transitions and comparison floods at U.S. Geological Survey river stations, 2010–2025.

The repository contains station screening, event definition, within-station matching, oxygen-deficit contrasts, land-cover and antecedent-moisture checks, and the predictive comparison. It does not contain manuscript files or document-export code.

## Data

Derived tables are included:

- `data/interim/station_day.parquet` — quality-controlled daily discharge, dissolved oxygen, and water temperature.
- `data/processed/station_screening.parquet` — station screen.
- `data/processed/events.parquet` — drought-to-flood and comparison-flood events.
- `data/processed/matched_pairs.parquet` — within-station matched pairs.
- `data/processed/model_daily.parquet` — daily model inputs.
- `data/processed/basin_year.parquet`, `basin_day_climate.parquet`, `basin_soil_moisture.parquet` — catchment attributes used in the regressions. Tables larger than the upload limit are stored as consecutive `.part00` files and joined by `src/restore_split_tables.py`.
- `results/tables/` — estimates reported by the analysis.

Daily discharge (parameter 00060), dissolved oxygen (00300), and water temperature (00010) are U.S. Geological Survey National Water Information System daily values. Basin polygons come from the Network Linked Data Index. Land cover is the USGS NLCD epoch nearest to, and not after, the year before each event. Daily climate is Daymet V4. GAGES-II attributes are the 2011 USGS workbook, doi:10.5066/P96CPHOT. Raw service responses are not redistributed here; `src/usgs_download.py` retrieves them.

Replace `gee_project` in `config.yaml` with your own Google Earth Engine project before rerunning the land-cover or Daymet stages. No Earth Engine credential is stored in this repository.

Event thresholds in `config.yaml` were fixed before the oxygen contrasts were estimated.

## Setup

```bash
pip install -r requirements.txt
```

Run commands from the repository root.

```bash
python src/restore_split_tables.py
python -m pytest tests
python src/run_pipeline.py --stage stats
```

`--stage` accepts `qc`, `events`, `gee`, `landcover`, `daymet`, `stats`, and `models`.
