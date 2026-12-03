"""Download NOAA Global Summary of the Day (GSOD) station data for a set of world cities.

GSOD (NOAA NCEI) is derived from synoptic/hourly reports in the Integrated Surface Database; no account needed.
Converted to: pr (mm), tmax, tmin, tmean, dewp (degC), rh (daily-mean relative humidity from tmean and dewp).
Missing codes (9999.9, 99.99) -> NaN. Precipitation with flag 'I' (no precipitation report for the day)
is set to NaN rather than 0, since the station simply did not report.

Usage: python -m hazardbasket.io_gsod 1991 2024   -> data/cities/<city>_daily.csv (+ stations_used.csv)
"""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{y}/{sid}.csv"
CITIES = {  # city: (GSOD station id, station name); chosen for >= 79 % precipitation completeness 1991-2024
    "tokyo": ("47662099999", "Tokyo"),
    "singapore": ("48698099999", "Singapore Changi"),
    "hongkong": ("45007099999", "Hong Kong International Airport"),
    "phoenix": ("72278023183", "Phoenix Sky Harbor"),
    "madrid": ("08221099999", "Madrid Barajas"),
    "london": ("03772099999", "London Heathrow"),
    "newyork": ("72503014732", "New York LaGuardia"),
    "sydney": ("94768099999", "Sydney Observatory Hill"),
}


def _f2c(x):
    return (x - 32.0) * 5.0 / 9.0


def _year(sid: str, y: int, cache: Path) -> pd.DataFrame | None:
    f = cache / f"{sid}_{y}.csv"
    if not f.exists():
        r = requests.get(URL.format(y=y, sid=sid), timeout=120)
        if r.status_code == 404:
            return None
        r.raise_for_status(); f.write_text(r.text)
    return pd.read_csv(f, dtype={"STATION": str, "PRCP_ATTRIBUTES": str})


def fetch_city(city: str, y0: int, y1: int, cache: Path) -> pd.DataFrame:
    sid = CITIES[city][0]
    with ThreadPoolExecutor(6) as ex:
        parts = [p for p in ex.map(lambda y: _year(sid, y, cache), range(y0, y1 + 1)) if p is not None]
    d = pd.concat(parts)
    d.index = pd.to_datetime(d.DATE)
    out = pd.DataFrame(index=d.index)
    out["tmax"] = _f2c(d.MAX.where(d.MAX < 9999))
    out["tmin"] = _f2c(d.MIN.where(d.MIN < 9999))
    out["tmean"] = _f2c(d.TEMP.where(d.TEMP < 9999))
    out["dewp"] = _f2c(d.DEWP.where(d.DEWP < 9999))
    flag = d.PRCP_ATTRIBUTES.astype(str).str.strip()
    out["pr"] = (d.PRCP.where((d.PRCP < 99) & (flag != "I")) * 25.4)
    out["rh"] = 100 * np.exp(17.625 * out.dewp / (243.04 + out.dewp) - 17.625 * out.tmean / (243.04 + out.tmean))
    out = out.reindex(pd.date_range(f"{y0}-01-01", f"{y1}-12-31")); out.index.name = "date"
    return out


def fetch_all(y0: int, y1: int, out_dir: str | Path = "data/cities") -> pd.DataFrame:
    out = Path(out_dir); cache = out / "raw"; cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for city, (sid, name) in CITIES.items():
        df = fetch_city(city, y0, y1, cache)
        df.round(2).to_csv(out / f"{city}_daily.csv")
        c = df[["pr", "tmax", "tmin", "rh"]].notna().mean()
        rows.append(dict(city=city, gsod_id=sid, name=name, **{f"complete_{k}": round(v, 3) for k, v in c.items()},
                         **{f"complete_test_{k}": round(v, 3) for k, v in
                            df.loc[f"2016":, ["pr", "tmax", "tmin"]].notna().mean().items()}))
        print(rows[-1], flush=True)
    S = pd.DataFrame(rows); S.to_csv(out / "stations_used.csv", index=False)
    return S


if __name__ == "__main__":
    import sys
    fetch_all(int(sys.argv[1]), int(sys.argv[2]))
