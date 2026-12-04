"""Step 3 · Define hazards: calendar-day percentile thresholds and the 0/1 hazard arrays.

One builder, `build_hazards`, for every kind of data: a station table (DataFrame, one row per day) or a grid (a
dictionary of (time, cell) arrays). It makes the hazards that the given variables allow:

    tmax -> WARMDAY            tmin -> WARMNIGHT, COLDNIGHT       precip (pr) -> HEAVYRAIN, WET5, DRY30
    rh -> HUMID                rhmin -> DRYAIR                    rad (sun) -> LOWSUN
    pr1h -> INTENSE1H          gust -> GUST

`build_grid_items` (grid) is the name used in the paper's notebooks; it calls `build_hazards`.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .prepare import _doy365

# variable -> its hazards, in the order of the builder's output (the paper's eight first)
HAZARDS_OF = [("tmax", ["WARMDAY"]), ("tmin", ["WARMNIGHT", "COLDNIGHT"]), ("precip", ["HEAVYRAIN", "WET5", "DRY30"]),
              ("rh", ["HUMID"]), ("rhmin", ["DRYAIR"]), ("rad", ["LOWSUN"]), ("pr1h", ["INTENSE1H"]), ("gust", ["GUST"])]
ORDER = [h for _, hs in HAZARDS_OF for h in hs]             # every hazard the builder can make
GROUP = {"WARMDAY": "heat", "WARMNIGHT": "heat", "COLDNIGHT": "cold", "HEAVYRAIN": "storm", "WET5": "storm",
         "DRY30": "dry", "HUMID": "storm", "DRYAIR": "dry", "LOWSUN": "storm", "INTENSE1H": "storm", "GUST": "storm"}


@dataclass
class Thresholds:
    """Percentile levels. `upper` is used for 'high' hazards, `lower` = 100 - upper for 'low' ones,
    `rain` for wet-day precipitation and `gust` for wind."""
    upper: float = 90.0
    rain: float = 95.0
    gust: float = 95.0
    base: tuple[int, int] = (1981, 2010)
    window: int = 15            # +- days for calendar-day percentiles
    dry_days: int = 30          # accumulation for DRY30

    @property
    def lower(self) -> float:
        return 100.0 - self.upper


def seasonal_threshold(x: np.ndarray, doy: np.ndarray, in_base: np.ndarray,
                       q: float, window: int) -> np.ndarray:
    """Calendar-day percentile from a +-window day pool over the base period, mapped back to each day."""
    thr = np.full(366, np.nan)
    for d in range(1, 366):
        dist = np.minimum(abs(doy - d), 365 - abs(doy - d))
        sel = (dist <= window) & in_base & np.isfinite(x)
        if sel.any():
            thr[d] = np.percentile(x[sel], q)
    return thr[doy]


STATION_COLUMNS = {"pr": "daily precipitation (mm)", "tmax": "daily maximum temperature",
                   "tmin": "daily minimum temperature", "rh": "daily mean relative humidity (%)",
                   "rhmin": "daily minimum relative humidity (%)", "sun": "sunshine duration (or solar radiation)",
                   "pr1h": "maximum hourly precipitation (mm)", "gust": "maximum gust"}
VARIABLE_OF_COLUMN = {"pr": "precip", "sun": "rad"}           # station column -> variable of the builder


def _base_mask(yr: np.ndarray, base_years) -> np.ndarray:
    """Days of the base years. Error if none is in the data (every threshold would be NaN and no hazard would
    occur); warning if the data cover the base years only in part."""
    y0, y1 = base_years
    base = (yr >= y0) & (yr <= y1)
    first, last = int(yr.min()), int(yr.max())
    if not base.any():
        raise ValueError(f"the base years {y0}-{y1} of the thresholds are outside the data ({first}-{last}); "
                         f"choose base years inside the data, e.g. Thresholds(base=({first}, {last}))")
    covered = np.unique(yr[base])
    if len(covered) < y1 - y0 + 1:
        warnings.warn(f"the data cover {len(covered)} of the {y1 - y0 + 1} base years {y0}-{y1} "
                      f"({covered.min()}-{covered.max()}); the thresholds come from these years only", stacklevel=3)
    return base


GRID_ORDER = ["WARMDAY", "WARMNIGHT", "COLDNIGHT", "HEAVYRAIN", "WET5", "DRY30"]


EXTRA_ORDER = ["HUMID", "DRYAIR", "LOWSUN"]


GRID_GROUP = {"WARMDAY": "heat", "WARMNIGHT": "heat", "COLDNIGHT": "cold",
              "HEAVYRAIN": "storm", "WET5": "storm", "DRY30": "dry",
              "HUMID": "storm", "DRYAIR": "dry", "LOWSUN": "storm"}


# Names of the temperature hazards. They are anomalies relative to the calendar day (ETCCDI TX90p and TN10p): a winter
# WARMDAY is an unusually warm winter day. Versions before 1.0 called them HOT and COLD; code written for those names
# can switch them back with use_legacy_names() (the package `compoundrec`, the former name, does this on import).
LEGACY_NAMES = {"WARMDAY": "HOT", "COLDNIGHT": "COLD"}
_LEGACY = False


def _names(names):
    return [LEGACY_NAMES.get(h, h) for h in names] if _LEGACY else list(names)


def use_legacy_names(on: bool = True) -> None:
    """Use the names of versions before 1.0 (HOT, COLD) instead of WARMDAY, COLDNIGHT in ORDER, GRID_ORDER, GROUP,
    GRID_GROUP and the output of build_hazards and available_items. Affects the whole process."""
    global _LEGACY
    if on == _LEGACY:
        return
    m = LEGACY_NAMES if on else {v: k for k, v in LEGACY_NAMES.items()}
    for lst in (ORDER, GRID_ORDER):
        lst[:] = [m.get(h, h) for h in lst]
    for dct in (GROUP, GRID_GROUP):
        items = [(m.get(k, k), v) for k, v in dct.items()]; dct.clear(); dct.update(items)
    _LEGACY = on


def available_items(arrs) -> list[str]:
    """Hazards that `build_hazards` makes from the variables in `arrs` (a dictionary or a list of variable names),
    in the order of its output."""
    return _names([h for v, hs in HAZARDS_OF if v in arrs for h in hs])


def nanpercentile0(x: np.ndarray, q: float) -> np.ndarray:
    """np.nanpercentile(x, q, axis=0) (linear interpolation), vectorised: much faster than numpy's
    per-column fallback when NaNs are present. Columns without valid values give NaN."""
    xs = np.sort(x, axis=0)                                   # NaNs go to the end
    n = (~np.isnan(x)).sum(0)
    pos = np.clip((n - 1) * q / 100.0, 0, None)
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
    cols = np.arange(x.shape[1])
    a, b = xs[lo, cols], xs[hi, cols]
    out = a + (b - a) * (pos - lo)
    return np.where(n > 0, out, np.nan)


def seasonal_threshold_grid(x: np.ndarray, doy: np.ndarray, base: np.ndarray, q: float,
                            window: int = 15) -> np.ndarray:
    """(time, cell) -> (time, cell) calendar-day percentile thresholds from the base period."""
    # thresholds keep the precision of the input, so that ties (value == threshold) compare as in the station builder
    thr = np.full((366, x.shape[1]), np.nan, dtype=x.dtype if x.dtype.kind == "f" else "float64")
    for d in range(1, 366):
        dist = np.minimum(abs(doy - d), 365 - abs(doy - d))
        sel = x[(dist <= window) & base]
        thr[d] = nanpercentile0(sel, q) if np.isnan(sel).any() else np.percentile(sel, q, axis=0)
    return thr[doy]


def _rolling_sum(x: np.ndarray, n: int, max_missing: float = .2) -> np.ndarray:
    """n-day trailing sum along time. Windows with more than `max_missing` missing days are NaN;
    otherwise the sum of the available days is scaled to n days (so gaps do not mimic dry spells)."""
    miss = np.isnan(x)
    c = np.vstack([np.zeros((1, x.shape[1])), np.nancumsum(x, axis=0)])
    m = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(miss, axis=0)])
    out = np.full(x.shape, np.nan, dtype="float64")
    s, k = c[n:] - c[:-n], m[n:] - m[:-n]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[n - 1:] = np.where(k <= max_missing * n, s * n / (n - k), np.nan)
    return out.astype(x.dtype if x.dtype.kind == "f" else "float64")


def rolling_sum(x: np.ndarray, n: int, max_missing: float = .2) -> np.ndarray:
    """Public name of the trailing n-day sum with gap handling used for WET5 and DRY30 (see `_rolling_sum`)."""
    return _rolling_sum(x, n, max_missing)


def _build(t: pd.DatetimeIndex, arrs: dict, th: Thresholds, base_mask=None) -> np.ndarray:
    """(time, cell, hazard) bool array, hazards in `available_items(arrs)` order."""
    doy = _doy365(t); yr = t.year.values
    base = np.asarray(base_mask, bool) if base_mask is not None else _base_mask(yr, th.base)
    upper, lower = th.upper, th.lower

    def sq(x, q):
        return seasonal_threshold_grid(x, doy, base, q, th.window)

    H = []
    if "tmax" in arrs:
        tx = arrs["tmax"]; H.append(tx > sq(tx, upper))
    if "tmin" in arrs:
        tn = arrs["tmin"]; H += [tn > sq(tn, upper), tn < sq(tn, lower)]
    if "precip" in arrs:
        pr = arrs["precip"]
        rain_thr = nanpercentile0(np.where(pr >= 1, pr, np.nan)[base], th.rain)     # per cell, wet days
        pr5, prN = _rolling_sum(pr, 5), _rolling_sum(pr, th.dry_days)
        H += [pr >= rain_thr[None, :], pr5 > sq(pr5, th.rain), prN < sq(prN, lower)]
    if "rh" in arrs:
        H.append(arrs["rh"] > sq(arrs["rh"], upper))
    if "rhmin" in arrs:
        H.append(arrs["rhmin"] < sq(arrs["rhmin"], lower))
    if "rad" in arrs:
        H.append(arrs["rad"] < sq(arrs["rad"], lower) + 1e-9)
    if "pr1h" in arrs:
        p1 = arrs["pr1h"]
        wet = (arrs["precip"] >= 1) if "precip" in arrs else (p1 >= 1)                 # wet days, as for HEAVYRAIN
        H.append(p1 >= nanpercentile0(np.where(wet, p1, np.nan)[base], th.rain)[None, :])
    if "gust" in arrs:
        H.append(arrs["gust"] > sq(arrs["gust"], th.gust))
    return np.stack(H, axis=-1)


def _variables(names) -> dict:
    """{name in the data: variable of the builder} for the names that the builder knows (first one wins)."""
    out, seen = {}, set()
    for c in names:
        v = VARIABLE_OF_COLUMN.get(c, c)
        if v in dict(HAZARDS_OF) and v not in seen:
            out[c] = v; seen.add(v)
    return out


def _warn_left(arrs: dict) -> None:
    left = [f"{h} (no '{c}')" for c in STATION_COLUMNS for h in dict(HAZARDS_OF)[VARIABLE_OF_COLUMN.get(c, c)]
            if VARIABLE_OF_COLUMN.get(c, c) not in arrs]
    if left:
        warnings.warn("hazards not built: " + ", ".join(left), stacklevel=3)


def _no_29feb(t: pd.DatetimeIndex) -> np.ndarray:
    return ~((t.month == 2) & (t.day == 29))


def build_hazards(data, th: Thresholds | None = None, *, time=None, base_mask: np.ndarray | None = None):
    """The hazards of a station or a grid, from whatever variables the data hold.

    Read the data with pandas or xarray and give them here; this function does the standard preparation (29 February
    dropped, variables found by name, empty grid cells skipped) and builds the hazards.

    * Station: a pandas DataFrame with one row per day, indexed by date, with any of the columns
      `tmax, tmin, pr, rh, rhmin, sun, pr1h, gust` (`precip` and `rad` are accepted for `pr` and `sun`).
      Returns a day × hazard 0/1 DataFrame.
    * Grid: an xarray Dataset with a `time` dimension and any spatial dimensions (e.g. lat, lon), whose variables have
      the same names. Returns an xarray DataArray (time, <spatial dims>, hazard) of 0/1 (int8); cells without data
      are 0. `H.stack(cell=("lat", "lon")).transpose("time", "cell", "hazard").values` gives the (time, cell, hazard)
      array of the per-cell functions.
    * Arrays: a dictionary of (time, cell) arrays with keys among `precip, tmax, tmin, rh, rhmin, rad, pr1h, gust`,
      and `time=` its dates (without 29 February). Returns a (time, cell, hazard) bool array.

    Precipitation must be in mm (a wet day has pr >= 1). Each variable gives its hazards (module docstring); a missing
    variable, or one that holds only NaN, gives none, and the hazards left out are named in a warning. The thresholds
    come from the base years of `th` (default 1981–2010), which must lie in the data, or from the days where
    `base_mask` is True. The hazards are in the order of `available_items`."""
    th = th or Thresholds()
    if isinstance(data, pd.DataFrame):
        df = data
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("build_hazards: index the DataFrame by date, "
                            "e.g. pd.read_csv(f, index_col='date', parse_dates=True)")
        keep = _no_29feb(df.index)
        df = df[keep]
        bm = None if base_mask is None else np.asarray(base_mask, bool)[keep]
        arrs = {v: pd.to_numeric(df[c], errors="coerce").to_numpy(dtype="float64")[:, None]
                for c, v in _variables(df.columns).items() if df[c].notna().any()}
        if not arrs:
            raise ValueError("build_hazards: none of the columns " + ", ".join(STATION_COLUMNS)
                             + " holds data; rename your columns to these names (MANUAL.md, Sect. 3.1)")
        _warn_left(arrs)
        H = _build(df.index, arrs, th, bm)[:, 0, :]
        return pd.DataFrame(H.astype(int), index=df.index, columns=available_items(arrs))
    if hasattr(data, "data_vars"):                                      # an xarray Dataset
        import xarray as xr
        ds = data
        if "time" not in ds.dims:
            raise ValueError("build_hazards: the Dataset needs a 'time' dimension")
        t = pd.DatetimeIndex(ds["time"].values); keep = _no_29feb(t)
        ds = ds.isel(time=np.flatnonzero(keep)); t = t[keep]
        bm = None if base_mask is None else np.asarray(base_mask, bool)[keep]
        names = _variables(ds.data_vars)
        if not names:
            raise ValueError("build_hazards: none of the variables " + ", ".join(STATION_COLUMNS)
                             + " is in the Dataset; rename them, e.g. ds.rename({'t2max': 'tmax'})")
        space = [d for d in ds[next(iter(names))].dims if d != "time"]
        shape = tuple(ds.sizes[d] for d in space)
        arrs = {v: ds[c].transpose("time", *space).values.reshape(len(t), -1) for c, v in names.items()}
        arrs = {v: a for v, a in arrs.items() if np.isfinite(a).any()}
        _warn_left(arrs)
        valid = np.any([np.isfinite(a).any(0) for a in arrs.values()], axis=0)          # cells with data (land)
        Hv = _build(t, {v: a[:, valid] for v, a in arrs.items()}, th, bm)
        H = np.zeros((len(t), valid.size, Hv.shape[-1]), "int8"); H[:, valid] = Hv
        coords = {"time": t, "hazard": available_items(arrs)}
        coords.update({d: ds[d].values for d in space if d in ds.coords})
        return xr.DataArray(H.reshape(len(t), *shape, -1), dims=("time", *space, "hazard"), coords=coords,
                            name="hazards")
    if time is None:
        raise TypeError("build_hazards: give a pandas DataFrame, an xarray Dataset, or a dictionary of arrays "
                        "with time=...")
    if not any(v in data for v in dict(HAZARDS_OF)):
        raise ValueError("build_hazards: the dictionary has none of the keys " + ", ".join(dict(HAZARDS_OF)))
    return _build(pd.DatetimeIndex(time), data, th, base_mask)


def build_grid_items(t: pd.DatetimeIndex, arrs: dict, base_years=(1981, 2010), upper=90.0,
                     rain_q=95.0, base_mask: np.ndarray | None = None) -> np.ndarray:
    """Grid hazards: the same as `build_hazards(arrs, Thresholds(upper, rain=rain_q, base=base_years), time=t,
    base_mask=base_mask)` (name of earlier versions). Returns a (time, cell, hazard) bool array."""
    return build_hazards(arrs, Thresholds(upper=upper, rain=rain_q, base=tuple(base_years)), time=t, base_mask=base_mask)
