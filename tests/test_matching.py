"""A constructed contrast should be recovered by the matcher."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from matching import bootstrap_matched_effect, match_events  # noqa: E402


def test_matcher_recovers_a_known_within_site_contrast():
    rng = np.random.default_rng(1)
    rows = []
    for site in range(12):
        for i in range(8):
            for kind, shift in (("DtF", 4.0), ("control", 0.0)):
                rows.append(
                    {
                        "station_id": f"S{site:02d}",
                        "event_id": f"S{site:02d}_{kind}_{i}",
                        "event_type": kind,
                        "doy": int(150 + rng.normal(0, 2)),
                        "B7": float(shift + rng.normal(0, 0.4)),
                        "q_peak_pct": float(0.97 + rng.normal(0, 0.005)),
                        "flood_days": 2,
                        "tw_event": float(20 + rng.normal(0, 0.2)),
                        "t0": pd.Timestamp("2015-06-01") + pd.Timedelta(days=i),
                        "huc02": "02",
                        "season": "JJA",
                        "warm_season": True,
                        "complex_event": False,
                    }
                )
    events = pd.DataFrame(rows)
    pairs = match_events(events, ["q_peak_pct", "flood_days", "tw_event"], doy_window=30, caliper_sd=0.5)
    assert len(pairs) >= 40
    effect = bootstrap_matched_effect(pairs, n_boot=200, seed=1)
    assert 3.0 < effect["event_weighted_mean"] < 5.0
    assert effect["event_weighted_ci"][0] > 2.0
