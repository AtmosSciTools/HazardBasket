"""Step 2 · Read and prepare daily data: station tables (JMA) and grids (ERA5-Land, NOAA CPC).

All readers remove 29 February, so that every year has 365 days (the year-shuffle null model swaps whole years),
and return arrays shaped (time,) for a station or (time, cell) for a grid."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

def load_jma(path) -> pd.DataFrame:
    """Read a CSV written by io_jma and drop 29 Feb.

    In files written by earlier versions of io_jma, JMA '--' (phenomenon absent, e.g. no rain) is stored as NaN,
    like truly missing values. For precipitation and sunshine, NaN is read as 0 on days on which the station
    reports other variables, but only in calendar years in which the variable has at least one finite value;
    years without any value (variable not observed, e.g. a mountain station without a rain gauge) stay missing."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df = df[~((df.index.month == 2) & (df.index.day == 29))]
    yr = df.index.year
    for c in ("pr", "pr1h", "sun"):
        if c in df:
            observed = df[c].notna().groupby(yr).transform("sum") > 0
            other = df.drop(columns=[k for k in ("pr", "pr1h", "sun") if k in df]).notna().any(axis=1)
            df[c] = df[c].where(df[c].notna() | ~(observed & other), 0.0)
    return df


def rel_humidity(t: np.ndarray, td: np.ndarray) -> np.ndarray:
    """Relative humidity (%) from temperature and dewpoint (degC), Magnus formula (Alduchov & Eskridge 1996)."""
    return 100 * np.exp(17.625 * td / (243.04 + td) - 17.625 * t / (243.04 + t))


def load_cpc(paths: dict) -> tuple[pd.DatetimeIndex, dict, np.ndarray, np.ndarray, np.ndarray]:
    """paths = {'precip': f, 'tmax': f, 'tmin': f}. Returns time index (no 29 Feb), {var: (time, cell)},
    lat/lon of cells, and the 2-D land mask. Cells with >5 % missing in any variable are dropped."""
    das = {v: xr.open_dataarray(p) for v, p in paths.items()}
    t = pd.DatetimeIndex(das["precip"].time.values)
    keep_t = ~((t.month == 2) & (t.day == 29))
    t = t[keep_t]
    arrs = {}
    for v, da in das.items():
        da = da.sel(time=t)
        arrs[v] = da.values.reshape(len(t), -1)
    lat2, lon2 = np.meshgrid(das["precip"].lat.values, das["precip"].lon.values, indexing="ij")
    ok = np.ones(arrs["precip"].shape[1], bool)
    for a in arrs.values():
        ok &= np.isnan(a).mean(0) < .05
    mask2d = ok.reshape(lat2.shape)
    arrs = {v: a[:, ok] for v, a in arrs.items()}
    return t, arrs, lat2.ravel()[ok], lon2.ravel()[ok], mask2d


def load_era5land(paths: dict):
    """paths = {'pr', 'tmax', 'tmin', 'tmean', 'd2m', 'ssrd'} files from io_era5land.
    Returns time index (no 29 Feb), {precip, tmax, tmin, rh, rhmin, rad: (time, cell)}, lat/lon of land
    cells, and the 2-D land mask. rh = daily-mean RH from daily-mean T and Td; rhmin ~ RH at Tmax with
    daily-mean Td (an approximation of the daily minimum RH)."""
    das = {v: xr.open_dataarray(p) for v, p in paths.items()}
    tall = pd.DatetimeIndex(das["tmax"].time.values)
    keep_t = ~((tall.month == 2) & (tall.day == 29))
    t = tall[keep_t]
    ref = das["tmax"]
    lat2, lon2 = np.meshgrid(ref.latitude.values, ref.longitude.values, indexing="ij")
    # land = cells with data in the first year of tmax (sea is NaN in ERA5-Land)
    ok = ~np.isnan(ref.isel(time=slice(0, 365)).values.reshape(365, -1)).all(0)

    def read(da, step=366):
        # contiguous time slabs: indexing netCDF with a date list reads (and decompresses) day by day
        out = []
        for i in range(0, da.sizes["time"], step):
            a = da.isel(time=slice(i, i + step)).values
            out.append(a[keep_t[i:i + step]].reshape(-1, a.shape[1] * a.shape[2])[:, ok].astype("float32"))
        return np.concatenate(out)

    raw = {v: read(da) for v, da in das.items()}
    for da in das.values():
        da.close()
    good = np.ones(ok.sum(), bool)
    for a in raw.values():
        good &= np.isnan(a).mean(0) < .05
    raw = {v: a[:, good] for v, a in raw.items()}
    ok[ok] = good
    arrs = {"precip": raw["pr"], "tmax": raw["tmax"], "tmin": raw["tmin"]}
    if "d2m" in raw:
        arrs["rh"] = rel_humidity(raw["tmean"], raw["d2m"]).astype("float32")
        arrs["rhmin"] = rel_humidity(raw["tmax"], raw["d2m"]).astype("float32")
    if "ssrd" in raw:
        arrs["rad"] = raw["ssrd"]
    return t, arrs, lat2.ravel()[ok], lon2.ravel()[ok], ok.reshape(lat2.shape)


def _doy365(t):
    d = t.dayofyear.values
    return np.where(t.is_leap_year & (t.month > 2), d - 1, d)


def doy365(t: pd.DatetimeIndex) -> np.ndarray:
    """Calendar day 1–365 with 29 February removed (1 March is always day 60)."""
    return _doy365(t)
