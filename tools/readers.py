"""Readers of inputs with a format of their own, moved from the package (`hazardbasket.prepare`) unchanged: JMA daily
tables written by io_jma and CPC files written by io_cpc. The ERA5-Land files of io_era5land are read with xarray in
the notebooks (paper/2_grid.ipynb), as any NetCDF data, and given to `hazardbasket.build_hazards`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from hazardbasket.prepare import rel_humidity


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
