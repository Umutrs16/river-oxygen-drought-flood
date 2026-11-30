"""Dissolved-oxygen saturation after Benson and Krause (1984), as used by USGS DOTABLES.

Freshwater solubility at 1 atm follows the four-term equation in temperature (K).
Salinity and barometric-pressure corrections follow the USGS DOTABLES implementation:
vapor pressure of water, the theta factor, and the Benson-Krause salinity exponent.
Salinity is zero unless a measurement is supplied. Pressure is estimated from gage altitude.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# USGS site-file drainage areas are published in square miles and altitudes in feet.
CFS_TO_M3S = 0.028316846592
SQMI_TO_KM2 = 2.589988110336
FT_TO_M = 0.3048


def freshwater_do_1atm(temp_c: np.ndarray | float) -> np.ndarray:
    """Saturation concentration (mg/L) in fresh water at 1 atm, salinity 0."""
    t_c = np.asarray(temp_c, dtype=float)
    temp_k = t_c + 273.15
    ln_c = (
        -139.34411
        + 1.575701e5 / temp_k
        - 6.642308e7 / temp_k**2
        + 1.243800e10 / temp_k**3
        - 8.621949e11 / temp_k**4
    )
    return np.exp(ln_c)


def vapor_pressure_atm(temp_c: np.ndarray | float) -> np.ndarray:
    temp_k = np.asarray(temp_c, dtype=float) + 273.15
    return np.exp(11.8571 - 3840.70 / temp_k - 216961.0 / temp_k**2)


def pressure_atm_from_elevation_m(elev_m: np.ndarray | float) -> np.ndarray:
    elev = np.asarray(elev_m, dtype=float)
    # International standard atmosphere. Negative elevations are clipped at sea level
    # only for the exponent base; the actual altitude is retained if it is above -50 m.
    elev = np.clip(elev, -50.0, 5000.0)
    return (1.0 - 2.25577e-5 * elev) ** 5.25588


def theta_factor(temp_c: np.ndarray | float) -> np.ndarray:
    t_c = np.asarray(temp_c, dtype=float)
    return 0.000975 - 1.426e-5 * t_c + 6.436e-8 * t_c**2


def saturation_concentration(
    temp_c: np.ndarray | float,
    elev_m: np.ndarray | float = 0.0,
    salinity_ppt: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Pressure- and salinity-corrected DO saturation (mg/L).

    Returns NaN where temperature is missing or outside -1 to 40 C.
    """
    t_c = np.asarray(temp_c, dtype=float)
    scalar = t_c.ndim == 0
    c_star = freshwater_do_1atm(t_c)
    temp_k = t_c + 273.15
    salinity = np.asarray(salinity_ppt, dtype=float)
    fs = np.exp(-salinity * (0.017674 - 10.754 / temp_k + 2140.7 / temp_k**2))
    pressure = pressure_atm_from_elevation_m(elev_m)
    vapor = vapor_pressure_atm(t_c)
    theta = theta_factor(t_c)
    factor = ((pressure - vapor) * (1.0 - theta * pressure)) / ((1.0 - vapor) * (1.0 - theta))
    out = c_star * fs * factor
    invalid = ~np.isfinite(t_c) | (t_c < -1.0) | (t_c > 40.0)
    out = np.where(invalid, np.nan, out)
    if scalar:
        return out.reshape(())
    return out


def flow_deficit_mm(q_m3s: pd.Series, q20_m3s: pd.Series, area_km2: float) -> float:
    """Cumulative flow deficit over the supplied index, expressed as millimetres.

    S = sum(max(0, q20 - Q) * 86400 * 1000 / area_m2).
    """
    if area_km2 is None or not np.isfinite(area_km2) or area_km2 <= 0:
        return np.nan
    deficit = (q20_m3s - q_m3s).clip(lower=0)
    area_m2 = float(area_km2) * 1e6
    return float((deficit * 86400.0 * 1000.0 / area_m2).sum())
