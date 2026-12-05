"""Step 2 · Small helpers for daily data: relative humidity from dew point and the calendar day without 29 February.

Data are read with pandas (a station CSV) or xarray (a NetCDF grid) and given to `build_hazards`, which removes
29 February itself. The readers of the paper's inputs are in tools/readers.py."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rel_humidity(t: np.ndarray, td: np.ndarray) -> np.ndarray:
    """Relative humidity from temperature and dew point (Magnus formula, Alduchov and Eskridge 1996).

    Parameters
    ----------
    t : array_like
        Air temperature (°C).
    td : array_like
        Dew-point temperature (°C), same shape as `t`.

    Returns
    -------
    ndarray
        Relative humidity (%)."""
    return 100 * np.exp(17.625 * td / (243.04 + td) - 17.625 * t / (243.04 + t))


def _doy365(t):
    d = t.dayofyear.values
    return np.where(t.is_leap_year & (t.month > 2), d - 1, d)


def doy365(t: pd.DatetimeIndex) -> np.ndarray:
    """Calendar day 1–365 with 29 February removed (1 March is always day 60).

    Parameters
    ----------
    t : pandas.DatetimeIndex
        Dates.

    Returns
    -------
    ndarray of int
        Calendar day of each date; 29 February gets the number of 28 February."""
    return _doy365(t)
