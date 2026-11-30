# River oxygen responses to drought-to-flood transitions

Analysis code and derived tables for a comparison of dissolved oxygen (DO) after drought-to-flood transitions and after comparison floods at U.S. Geological Survey river stations, 2010–2025.

The repository covers station screening, event definition, within-station matching, daily and hourly oxygen contrasts, hydrological-memory and land-cover models, antecedent soil-moisture checks, and the retrospective oxygen models. It contains no manuscript files or document-export code.

Release [`v1.0-submission`](https://github.com/Umutrs16/river-oxygen-drought-flood/releases/tag/v1.0-submission) is the version that produced the submitted estimates.

## Layout

| Path | Contents |
| --- | --- |
| `config.yaml` | Event thresholds, study periods, bootstrap settings and seeds. The thresholds were fixed before the oxygen contrasts were estimated. |
| `src/` | Download, quality-control, event, matching, statistics and model code. |
| `tests/` | Unit tests for event classification, matching and the hourly metrics. |
| `data/interim/`, `data/processed/` | Derived station-day, event, matched-pair, catchment and model-input tables. |
| `results/tables/` | Estimates. `final_results.json` and `final_results.csv` hold every reported estimate with its interval, sample size and bootstrap seed. |
| `results/models/` | Weights of the event-aware network for the primary seed. |

## Derived tables

- `data/interim/station_day.parquet`: quality-controlled daily discharge, DO and water temperature.
- `data/processed/station_screening.parquet`: station screen.
- `data/processed/events.parquet`: drought-to-flood and comparison-flood events.
- `data/processed/matched_pairs.parquet`: within-station matched pairs.
- `data/processed/model_daily.parquet`: daily model inputs; `temporal_predictions.parquet`: test-period predictions of the retrospective models.
- `data/processed/basin_year.parquet`, `basin_day_climate.parquet`, `basin_soil_moisture.parquet`: catchment land cover, Daymet climate and ERA5-Land soil moisture.
- `results/tables/hourly_pair_metrics.csv`: hourly DO metrics for each matched pair (minimum, 5th percentile, hours and longest run below 5 mg L⁻¹) under the three coverage rules, with the source of each window (`event window` request or `calendar year` file). The `huc4` column is the block label of the HUC4 bootstrap, taken from the first four characters of the integer NWIS `huc_cd`; labels in regions 01–09 therefore lack the leading zero (`2030` is HUC4 0203). Each label corresponds to exactly one HUC4 unit.

Tables larger than the upload limit are stored as consecutive `.partNN` files; `python src/restore_split_tables.py` joins them.

## Reproducing the reported estimates

Run from the repository root:

```bash
pip install -r requirements-lock.txt
python src/restore_split_tables.py
python -m pytest tests
python src/compare_results.py --save
python src/final_results.py
python src/compare_results.py
```

`final_results.py` recomputes every reported estimate from the derived tables with the seeds in `config.yaml` and rewrites `results/tables/final_results.json` and `final_results.csv`; `compare_results.py` compares the rerun with the committed values. In a clean environment built from `requirements-lock.txt` on the release archive, all 980 values agreed with the committed ones to within 3 × 10⁻¹³ and none changed at three decimals. The remaining differences come from the linear-algebra library: the committed run used Intel MKL through Anaconda, whereas the PyPI wheels use OpenBLAS. The run takes about 7 minutes on a laptop CPU. When `data/raw/usgs/iv_window` is absent, the hourly metrics are read from `results/tables/hourly_pair_metrics.csv` instead of being rebuilt from the instantaneous files.

`requirements.txt` lists minimum versions; `requirements-lock.txt` lists the versions used for the reported results.

## Full rerun from the public services

The stages below write raw service responses to `data/raw/`, which is not redistributed. Stages that use Earth Engine need your own project in `config.yaml` (`gee_project`) and an authenticated `earthengine-api`; no credential is stored in this repository. Run them in this order:

1. `python src/usgs_download.py`: NWIS site inventory and daily values.
2. `python src/run_pipeline.py --stage qc`, then `--stage events`.
3. `python src/run_pipeline.py --stage landcover` and `--stage daymet` (NLDI basins, NLCD epochs and Daymet V4), then `python src/export_soil.py` (ERA5-Land soil moisture).
4. `python src/run_pipeline.py --stage stats`: matching, the primary contrast and the sensitivity grid.
5. `python src/download_event_iv.py` and `python src/download_remaining.py`: instantaneous DO for the matched windows, the GAGES-II workbook and Water Quality Portal samples. `src/gages_modulation.py` also needs the GAGES files of Ecological Archives E091-045 in `data/raw/gages/` (see `DATA_NOTICE.md`).
6. `python src/revision_audit.py`, `python src/finish_revision.py`, `python src/round2.py`, `python src/round3.py` and `python src/gages_modulation.py`: coverage, attrition, recovery, flood-window, hourly, spatial-block, land-cover, regulation and soil-moisture analyses.
7. `python src/run_pipeline.py --stage models`, then `python src/score_event_baselines.py`, `python src/score_ratio.py` and `python src/model_checks.py`: retrospective oxygen models and their checks.
8. `python src/final_results.py`.

The network was trained on a CUDA GPU, and retraining on other hardware can change its estimates slightly; the trained weights and the test-period predictions are therefore included.

## Licence and data terms

Code: MIT License (`LICENSE`). Derived tables: CC BY 4.0, subject to the terms of the source data in `DATA_NOTICE.md`, which also gives the required ERA5-Land attribution.
