"""Download ERA5-Land daily fields for a region from the Copernicus Climate Data Store (CDS).

Needs a CDS account and ~/.cdsapirc (https://cds.climate.copernicus.eu/how-to-api).

* tmax, tmin, tmean, d2m: dataset 'derived-era5-land-daily-statistics' (daily max/min/mean of hourly
  2 m temperature and 2 m dewpoint), days in local time (default UTC+9, Japan).
* pr, ssrd: dataset 'reanalysis-era5-land', step 00 UTC. ERA5-Land accumulates from 00 UTC, so the
  00 UTC value is the total of the previous UTC day; it is assigned to that day (00-24 UTC = 09-09 JST).

Units on output: degC, mm/day, MJ m-2 day-1. One request per variable and year, cached in <out>/parts
so that an interrupted run resumes.

Usage: python -m hazardbasket.io_era5land 1991 2025 [vars...]   -> data/era5land/era5land_japan_<var>_1991-2025.nc
       python -m hazardbasket.io_era5land t3h 1991 2025         -> tmax3h, tmin3h, tmean3h, d2m3h from 3-hourly data
       python -m hazardbasket.io_era5land merge 1991 2025 pr ssrd  -> re-merge finished per-year parts only
       (faster alternative to the CDS daily-statistics service, whose queue can be very long)
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

JAPAN = [46, 127, 24, 146]          # N, W, S, E
DAILY = {"tmax": ("2m_temperature", "daily_maximum", "t2m"),
         "tmin": ("2m_temperature", "daily_minimum", "t2m"),
         "tmean": ("2m_temperature", "daily_mean", "t2m"),
         "d2m": ("2m_dewpoint_temperature", "daily_mean", "d2m")}
ACCUM = {"pr": ("total_precipitation", "tp", 1000.0),                       # m -> mm
         "ssrd": ("surface_solar_radiation_downwards", "ssrd", 1e-6)}       # J m-2 -> MJ m-2
VARS = list(DAILY) + list(ACCUM)
DAYS = [f"{d:02d}" for d in range(1, 32)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]


def _retrieve(dataset: str, req: dict, target: Path, tries: int = 5) -> None:
    import cdsapi
    for k in range(tries):
        try:
            cdsapi.Client(quiet=True, progress=False).retrieve(dataset, req).download(str(target))
            return
        except Exception as e:  # noqa: BLE001  (CDS raises plain Exceptions)
            if k == tries - 1:
                raise
            wait = 60 * 2 ** k
            print(f"  retry {target.name} in {wait}s ({type(e).__name__}: {str(e)[:120]})", flush=True)
            time.sleep(wait)


def _year(var: str, y: int, area, cache: Path, tz: str) -> Path:
    part = cache / f"{var}_{y}.nc"
    if part.exists():
        return part
    raw = cache / f"{var}_{y}.raw.nc"
    if var in DAILY:
        name, stat, short = DAILY[var]
        _retrieve("derived-era5-land-daily-statistics",
                  {"variable": [name], "year": str(y), "month": MONTHS, "day": DAYS, "daily_statistic": stat,
                   "time_zone": tz, "frequency": "1_hourly", "area": area}, raw)
        with xr.open_dataset(raw) as ds:
            da = (ds[short] - 273.15).rename(var).load()
    else:
        name, short, scale = ACCUM[var]
        # 00 UTC of 1 Jan (y) .. 1 Jan (y+1) gives the totals of 31 Dec (y-1) .. 31 Dec (y)
        req = {"variable": [name], "year": [str(y)], "month": MONTHS, "day": DAYS, "time": ["00:00"],
               "data_format": "netcdf", "download_format": "unarchived", "area": area}
        _retrieve("reanalysis-era5-land", req, raw)
        nxt = cache / f"{var}_{y + 1}_0101.raw.nc"
        if not nxt.exists():
            _retrieve("reanalysis-era5-land", {**req, "year": [str(y + 1)], "month": ["01"], "day": ["01"]}, nxt)
        with xr.open_dataset(raw) as a, xr.open_dataset(nxt) as b:
            da = xr.concat([a[short], b[short]], "valid_time").load()
        da = (da.clip(min=0) * scale).rename(var)
        da["valid_time"] = da.valid_time - np.timedelta64(1, "D")
        da = da.sel(valid_time=slice(f"{y}-01-01", f"{y}-12-31"))
    da = da.rename(valid_time="time").drop_vars([c for c in ("number", "expver") if c in da.coords])
    da.astype("float32").to_netcdf(part, encoding={var: {"zlib": True, "complevel": 4}})
    raw.unlink(missing_ok=True)
    print(f"  {var} {y}", flush=True)
    return part


def _year_3h(y: int, area, cache: Path) -> list[Path]:
    """tmax3h, tmin3h, tmean3h, d2m3h for the JST days of year y from 3-hourly 2 m temperature and dewpoint
    (00, 03, ..., 21 UTC = 09, 12, ..., 06 JST). Daily max/min of 8 samples slightly underestimate the true
    extremes, but percentile-based hazards are insensitive to such a consistent offset."""
    names = ["tmax3h", "tmin3h", "tmean3h", "d2m3h"]
    parts = [cache / f"{v}_{y}.nc" for v in names]
    if all(p.exists() for p in parts):
        return parts
    times = [f"{h:02d}:00" for h in range(0, 24, 3)]
    base = {"variable": ["2m_temperature", "2m_dewpoint_temperature"], "data_format": "netcdf",
            "download_format": "unarchived", "area": area}
    raw, prev = cache / f"t3h_{y}.raw.nc", cache / f"t3h_{y - 1}_1231.raw.nc"
    if not raw.exists():
        _retrieve("reanalysis-era5-land", {**base, "year": [str(y)], "month": MONTHS, "day": DAYS, "time": times}, raw)
    if not prev.exists():
        _retrieve("reanalysis-era5-land", {**base, "year": [str(y - 1)], "month": ["12"], "day": ["31"],
                                           "time": ["15:00", "18:00", "21:00"]}, prev)
    with xr.open_dataset(raw) as a, xr.open_dataset(prev) as b:
        ds = xr.concat([b[["t2m", "d2m"]], a[["t2m", "d2m"]]], "valid_time").load()
    ds = ds.drop_vars([c for c in ("number", "expver") if c in ds.coords])
    jst = (ds.valid_time + np.timedelta64(9, "h")).dt.floor("D")
    ds = ds.assign_coords(jst=("valid_time", jst.values))
    ds = ds.where((ds.jst >= np.datetime64(f"{y}-01-01")) & (ds.jst <= np.datetime64(f"{y}-12-31")), drop=True)
    g = ds.groupby("jst")
    out = {"tmax3h": g.max()["t2m"], "tmin3h": g.min()["t2m"], "tmean3h": g.mean()["t2m"], "d2m3h": g.mean()["d2m"]}
    for (v, da), p in zip(out.items(), parts):
        (da - 273.15).rename(v).rename(jst="time").astype("float32").to_netcdf(
            p, encoding={v: {"zlib": True, "complevel": 4}})
    raw.unlink(missing_ok=True)
    print(f"  t3h {y}", flush=True)
    return parts


def fetch_3h(y0: int, y1: int, out_dir: str | Path = "data/era5land", area=JAPAN, workers: int = 4) -> None:
    out_dir = Path(out_dir); cache = out_dir / "parts"; cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda y: _year_3h(y, area, cache), range(y0, y1 + 1)))
    for v in ["tmax3h", "tmin3h", "tmean3h", "d2m3h"]:
        merge(v, y0, y1, out_dir)


def merge(var: str, y0: int, y1: int, out_dir: str | Path = "data/era5land") -> Path:
    """Concatenate the per-year parts <out_dir>/parts/<var>_<year>.nc into era5land_japan_<var>_<y0>-<y1>.nc
    (plain concat: no dask needed)."""
    out_dir = Path(out_dir)
    parts = [out_dir / "parts" / f"{var}_{y}.nc" for y in range(y0, y1 + 1)]
    missing = [p.name for p in parts if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{var}: missing parts {missing}")
    das = []
    for p in parts:
        with xr.open_dataset(p) as ds:
            das.append(ds[var].load())
    da = xr.concat(das, "time")
    out = out_dir / f"era5land_japan_{var}_{y0}-{y1}.nc"
    da.to_netcdf(out, encoding={var: {"zlib": True, "complevel": 4}})
    print(var, da.shape, "->", out, flush=True)
    return out


def fetch(var: str, y0: int, y1: int, out: str | Path, area=JAPAN, tz: str = "utc+09:00", workers: int = 4) -> Path:
    out = Path(out); cache = out.parent / "parts"; cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda y: _year(var, y, area, cache, tz), range(y0, y1 + 1)))
    return merge(var, y0, y1, out.parent)


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "merge":                 # merge y0 y1 var...  (re-merge finished parts)
        for v in sys.argv[4:]:
            merge(v, int(sys.argv[2]), int(sys.argv[3]))
        sys.exit()
    if sys.argv[1] == "t3h":
        fetch_3h(int(sys.argv[2]), int(sys.argv[3]))
        sys.exit()
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    names = sys.argv[3:] or VARS
    # variables in parallel too (CDS queues them); each variable fetches its years with 2 workers
    with ThreadPoolExecutor(len(names)) as ex:
        list(ex.map(lambda v: fetch(v, y0, y1, f"data/era5land/era5land_japan_{v}_{y0}-{y1}.nc", workers=2), names))
