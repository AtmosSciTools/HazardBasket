"""Download NOAA CPC global daily gauge-based grids (0.5 deg) and keep a regional subset.

precip: CPC Unified Gauge-Based Analysis of Global Daily Precipitation
tmax/tmin: CPC Global Unified Temperature
Source: NOAA PSL, https://psl.noaa.gov/data/gridded/ (no account needed).
"""
from __future__ import annotations

import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import xarray as xr

BASE = "https://downloads.psl.noaa.gov/Datasets"
PATHS = {"precip": "cpc_global_precip/precip.{y}.nc",
         "tmax": "cpc_global_temp/tmax.{y}.nc",
         "tmin": "cpc_global_temp/tmin.{y}.nc"}
JAPAN = dict(lat=(24, 46), lon=(122, 146))


def _download(url: str, f: Path, tries: int = 6) -> None:
    for k in range(tries):
        try:
            with requests.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(f, "wb") as h:
                    for chunk in r.iter_content(1 << 20):
                        h.write(chunk)
            return
        except requests.RequestException as e:
            if k == tries - 1:
                raise
            wait = 10 * 2 ** k
            print(f"  retry {url.rsplit('/', 1)[-1]} in {wait}s ({type(e).__name__})", flush=True)
            time.sleep(wait)


def _year(var: str, y: int, box: dict, tmp: Path, cache: Path) -> xr.DataArray:
    """Regional subset for one year; cached so an interrupted run resumes."""
    part = cache / f"{var}_{y}.nc"
    if part.exists():
        return xr.open_dataarray(part).load()
    f = tmp / f"{var}.{y}.nc"
    _download(f"{BASE}/{PATHS[var].format(y=y)}", f)
    with xr.open_dataset(f) as ds:
        da = ds[var].sel(lat=slice(box["lat"][1], box["lat"][0]),
                         lon=slice(box["lon"][0], box["lon"][1])).load()
    os.remove(f)                       # keep only the regional subset
    da.to_netcdf(part)
    print(f"  {var} {y}", flush=True)
    return da


def fetch(var: str, y0: int, y1: int, out: str | Path, box: dict = JAPAN, workers: int = 2) -> Path:
    cache = Path(out).parent / "parts"; cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        with ThreadPoolExecutor(workers) as ex:
            parts = list(ex.map(lambda y: _year(var, y, box, Path(td), cache), range(y0, y1 + 1)))
    da = xr.concat(parts, "time").astype("float32")
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    da.to_netcdf(out, encoding={var: {"zlib": True, "complevel": 4}})
    print(var, da.shape, "->", out, flush=True)
    return out


if __name__ == "__main__":
    import sys
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    for v in sys.argv[3:] or list(PATHS):
        fetch(v, y0, y1, f"data/grid/cpc_japan_{v}_{y0}-{y1}.nc")
