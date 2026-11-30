"""Hourly low-oxygen metrics and the per-pair hourly table."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import final_results  # noqa: E402
from round3 import _duration_metrics  # noqa: E402


def _hours(values: dict[int, float]) -> pd.Series:
    return pd.Series(values, dtype=float)


def test_run_continues_across_midnight():
    # Offset 24 is local midnight at the end of the anchor day.
    metrics = _duration_metrics(_hours({20: 6.0, 21: 6.0, 22: 4.0, 23: 4.5, 24: 4.8, 25: 3.9, 26: 5.2}))
    assert metrics["hours_below"] == 4
    assert metrics["max_run"] == 4


def test_missing_hour_ends_a_run():
    metrics = _duration_metrics(_hours({0: 4.0, 1: 4.0, 2: 4.0, 4: 4.0, 5: 4.0}))
    assert metrics["hours_below"] == 5
    assert metrics["max_run"] == 3


def test_five_mg_per_litre_is_not_below_threshold():
    metrics = _duration_metrics(_hours({0: 5.0, 1: 4.99, 2: 5.0}))
    assert metrics["hours_below"] == 1
    assert metrics["max_run"] == 1
    assert metrics["min"] == 4.99


def test_empty_window_has_missing_metrics():
    metrics = _duration_metrics(pd.Series(dtype=float))
    assert metrics["n_hours"] == 0
    assert pd.isna(metrics["max_run"])


def test_hourly_table_round_trip_keeps_identifiers_and_values(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {
            "station_id": ["01388000"],
            "dtf_id": ["01388000_20100823"],
            "control_id": ["01388000_20240819"],
            "dtf_source": ["event window"],
            "control_source": ["calendar year"],
            "both_80": [True],
            "min_all": [-0.6749999999999989],
            "station_key": ["01388000"],
            "huc4": ["2030"],
        }
    )
    path = tmp_path / "hourly_pair_metrics.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setattr(final_results, "HOURLY_PAIRS", path)
    back = final_results._read_hourly_pairs()
    assert back.loc[0, "station_id"] == "01388000"
    assert back.loc[0, "huc4"] == "2030"
    assert bool(back.loc[0, "both_80"]) is True
    assert back.loc[0, "min_all"] == -0.6749999999999989
