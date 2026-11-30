"""Protocol test list for event identification and oxygen outcomes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from events import (  # noqa: E402
    attach_outcomes,
    baseline_year_count,
    identify_events,
    seasonal_thresholds,
)
from oxygen import flow_deficit_mm, saturation_concentration  # noqa: E402


def _series(start: str, values) -> pd.Series:
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def _thresholds(q: pd.Series, q20=5.0, q80=8.0, q95=10.0) -> pd.DataFrame:
    return pd.DataFrame(
        {"q20": q20, "q40": 6.0, "q60": 7.0, "q80": q80, "q95": q95},
        index=q.index,
    )


def _classify(q, thresholds, **kwargs):
    return identify_events(
        q,
        thresholds,
        baseline_q=q.dropna(),
        area_km2=100.0,
        event_start="2000-01-01",
        event_end="2030-01-01",
        station_id="TEST",
        **kwargs,
    )


def test_dtf_after_seven_low_days_and_ten_day_gap():
    values = [6.0] * 160
    values[83:90] = [1.0] * 7
    values[99:101] = [20.0, 20.0]
    q = _series("2012-01-01", values)
    events = _classify(q, _thresholds(q))
    kept = events[events["event_type"] != "excluded"]
    assert list(kept["event_type"]) == ["DtF"]
    assert int(kept.iloc[0]["gap_days"]) == 10
    assert int(kept.iloc[0]["drought_days"]) == 7


def test_control_when_no_low_flow_in_prior_90_days():
    values = [6.0] * 160
    values[120:122] = [20.0, 20.0]
    q = _series("2012-01-01", values)
    events = _classify(q, _thresholds(q))
    kept = events[events["event_type"] != "excluded"]
    assert list(kept["event_type"]) == ["control"]


def test_buffer_when_low_flow_ended_45_days_earlier():
    values = [6.0] * 180
    # Drought ends on day 74; flood starts on day 120; gap = 46 days.
    values[68:75] = [1.0] * 7
    values[120:122] = [20.0, 18.0]
    q = _series("2012-01-01", values)
    events = _classify(q, _thresholds(q))
    kept = events[events["event_type"] != "excluded"]
    assert list(kept["event_type"]) == ["buffer"]
    assert int(kept.iloc[0]["gap_days"]) == 46
    assert bool(kept.iloc[0]["eligible"]) is False


def test_missing_antecedent_discharge_is_excluded():
    values = [6.0] * 160
    values[100:102] = [20.0, 20.0]
    values[50] = np.nan
    q = _series("2012-01-01", values)
    events = _classify(q, _thresholds(q))
    assert list(events["event_type"]) == ["excluded"]
    assert events.iloc[0]["exclusion_reason"] == "incomplete_antecedent_q"


def test_b7_missing_when_one_oxygen_day_is_missing():
    values = [6.0] * 160
    values[83:90] = [1.0] * 7
    values[99:102] = [20.0, 20.0, 12.0]
    q = _series("2012-01-01", values)
    events = _classify(q, _thresholds(q))
    daily = pd.DataFrame({"Q": q, "DO_mean": 8.0, "DO_min": 7.0, "DO_ref": 10.0, "Tw_mean": 18.0}, index=q.index)
    daily.loc[q.index[100], "DO_mean"] = np.nan
    out = attach_outcomes(events, daily)
    assert np.isnan(out.iloc[0]["B7"])


def test_b7_is_positive_deficit_sum():
    values = [6.0] * 160
    values[99:101] = [20.0, 20.0]
    q = _series("2012-01-01", values)
    events = _classify(q, _thresholds(q))
    do = np.full(len(q), 8.0)
    do[99:106] = [8, 8, 12, 8, 8, 8, 8]
    daily = pd.DataFrame(
        {"Q": q, "DO_mean": do, "DO_min": do - 0.5, "DO_ref": 10.0, "Tw_mean": 18.0, "Csat": 9.0, "Csat_ref": 9.5},
        index=q.index,
    )
    out = attach_outcomes(events, daily)
    # Days: deficits 2, 2, 0, 2, 2, 2, 2.
    assert out.iloc[0]["B7"] == 12
    assert abs((out.iloc[0]["term_solubility"] + out.iloc[0]["term_nonequilibrium"]) - out.iloc[0]["dC"]) < 1e-8


def test_cross_year_transition():
    index = pd.date_range("2015-10-01", "2016-02-01", freq="D")
    q = pd.Series(6.0, index=index)
    q.loc["2015-12-20":"2015-12-26"] = 1.0
    q.loc["2016-01-05":"2016-01-06"] = 20.0
    events = _classify(q, _thresholds(q))
    kept = events[events["event_type"] != "excluded"]
    assert kept.iloc[0]["event_type"] == "DtF"
    assert int(kept.iloc[0]["gap_days"]) == (pd.Timestamp("2016-01-05") - pd.Timestamp("2015-12-26")).days


def test_leap_day_uses_adjacent_threshold():
    q = pd.Series(np.linspace(1, 3, 800), index=pd.date_range("2014-01-01", periods=800, freq="D"))
    # Repeat the series over a longer baseline so each day-of-year has enough points.
    long_index = pd.date_range("2001-10-01", "2009-09-30", freq="D")
    long_q = pd.Series(2.0 + 0.01 * (long_index.dayofyear % 50), index=long_index)
    thresholds = seasonal_thresholds(long_q, "2001-10-01", "2009-09-30", min_points=30)
    feb28 = thresholds.loc["2004-02-28", "q20"]
    feb29 = thresholds.loc["2004-02-29", "q20"]
    assert np.isfinite(feb29)
    assert feb29 == feb28


def test_all_zero_threshold_is_not_a_drought():
    values = [0.0] * 160
    values[100:102] = [5.0, 5.0]
    q = _series("2012-01-01", values)
    events = _classify(q, _thresholds(q, q20=0.0, q80=1.0, q95=2.0))
    kept = events[events["event_type"] != "excluded"]
    assert list(kept["event_type"]) == ["control"]


def test_high_flow_merge_and_overlapping_windows():
    values = [6.0] * 160
    values[100] = 20.0
    values[101] = 9.0  # above q80 and below q95
    values[102] = 20.0
    values[112] = 20.0
    q = _series("2012-01-01", values)
    events = _classify(q, _thresholds(q))
    kept = events[events["event_type"] != "excluded"].reset_index(drop=True)
    assert len(kept) == 2
    assert kept.loc[0, "t1"] == q.index[102]
    assert int(kept.loc[0, "flood_days"]) == 3
    assert bool(kept.loc[0, "complex_event"]) is True
    assert int((kept.loc[1, "t0"] - kept.loc[0, "t0"]).days) == 12


def test_gap_above_q80_is_required_for_merge():
    values = [6.0] * 140
    values[100] = 20.0
    values[101] = 7.0  # not above q80
    values[102] = 20.0
    q = _series("2012-01-01", values)
    events = _classify(q, _thresholds(q))
    kept = events[events["event_type"] != "excluded"]
    assert len(kept) == 2
    assert int(kept.iloc[0]["flood_days"]) == 1


def test_short_low_flow_does_not_qualify():
    values = [6.0] * 160
    values[90:96] = [1.0] * 6
    values[110:112] = [20.0, 20.0]
    q = _series("2012-01-01", values)
    events = _classify(q, _thresholds(q))
    kept = events[events["event_type"] != "excluded"]
    assert list(kept["event_type"]) == ["control"]


def test_saturation_reference_values_and_elevation_effect():
    sea = float(saturation_concentration(20.0, 0.0, 0.0))
    cold = float(saturation_concentration(0.0, 0.0, 0.0))
    warm = float(saturation_concentration(25.0, 0.0, 0.0))
    high = float(saturation_concentration(20.0, 1000.0, 0.0))
    assert abs(sea - 9.092) < 0.03
    assert abs(cold - 14.62) < 0.05
    assert abs(warm - 8.26) < 0.05
    assert high < sea
    assert np.isnan(float(saturation_concentration(np.nan, 0.0)))


def test_flow_deficit_conversion():
    index = pd.date_range("2012-01-01", periods=1, freq="D")
    deficit = flow_deficit_mm(pd.Series([0.0], index=index), pd.Series([1.0], index=index), 1.0)
    assert abs(deficit - 86.4) < 1e-8


def test_baseline_year_count():
    index = pd.date_range("2000-10-01", "2003-09-30", freq="D")
    q = pd.Series(1.0, index=index)
    q.iloc[:40] = np.nan
    count = baseline_year_count(q, "2000-10-01", "2003-09-30", 0.90)
    assert count == 2
