"""Cut the small data sets used by the toy notebooks (run once, from the repository root):

Inputs (the paper's, see the top-level README): data/jma_kansho/47646.csv (JMA Tateno, Tsukuba) and
data/era5land/era5land_japan_<var>_1981-2020.nc.

* Tsukuba (JMA), 2011–2020: examples/data/tsukuba_2011-2020.csv
* ERA5-Land over Kanto (34.8–37.0 N, 138.5–141.0 E, the Kanto box of notebook 02), 2011–2020:
  examples/data/era5land_kanto_<var>_2011-2020.nc for pr, ssrd, tmax3h, tmin3h, tmean3h, d2m3h

Ten years keep every notebook fast (seconds) while the data are real.
"""
from pathlib import Path

import pandas as pd
import xarray as xr

Y0, Y1 = 2011, 2020
BOX = dict(latitude=slice(37.0, 34.8), longitude=slice(138.5, 141.0))      # latitude is stored north to south

Path("examples/data").mkdir(parents=True, exist_ok=True)
raw = pd.read_csv("data/jma_kansho/47646.csv", index_col=0, parse_dates=True)
raw.loc[f"{Y0}":f"{Y1}"].to_csv(f"examples/data/tsukuba_{Y0}-{Y1}.csv")
for v in ["pr", "ssrd", "tmax3h", "tmin3h", "tmean3h", "d2m3h"]:
    with xr.open_dataarray(f"data/era5land/era5land_japan_{v}_1981-2020.nc") as da:
        da.sel(time=slice(f"{Y0}", f"{Y1}"), **BOX).load().to_netcdf(f"examples/data/era5land_kanto_{v}_{Y0}-{Y1}.nc")
print("written to examples/data/")
