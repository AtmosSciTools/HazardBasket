"""Step 3 · Define hazards: calendar-day percentile thresholds and the 0/1 hazard arrays.

* `build_grid_items` is the main builder: it works for a grid (time, cell) and for a station given as one cell, and
  makes the eight core hazards used at every location in the paper (plus LOWSUN where radiation exists).
* `build_items` makes the ten-hazard set of JMA staffed stations (with hourly rain, gusts and sunshine).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .prepare import _doy365

ORDER = ["WARMDAY", "WARMNIGHT", "DRYAIR", "DRY30", "COLDNIGHT", "GUST",
         "HEAVYRAIN", "INTENSE1H", "HUMID", "LOWSUN"]


GROUP = {"WARMDAY": "heat", "WARMNIGHT": "heat", "DRYAIR": "dry", "DRY30": "dry", "COLDNIGHT": "cold",
         "GUST": "storm", "HEAVYRAIN": "storm", "INTENSE1H": "storm", "HUMID": "storm", "LOWSUN": "storm"}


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


STATION_COLUMNS = {"pr": "daily precipitation (mm)", "pr1h": "maximum hourly precipitation (mm)",
                   "tmax": "daily maximum temperature", "tmin": "daily minimum temperature",
                   "rh": "daily mean relative humidity (%)", "rhmin": "daily minimum relative humidity (%)",
                   "gust": "maximum gust", "sun": "sunshine duration"}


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


def build_items(df: pd.DataFrame, th: Thresholds | None = None) -> pd.DataFrame:
    """Return a day x hazard 0/1 DataFrame (columns in ORDER).

    `df`: one row per day, indexed by date (DatetimeIndex) without 29 February, with the columns of
    STATION_COLUMNS (precipitation in mm: a wet day has pr >= 1). A variable that is not observed can be a column of
    NaN; its hazard is then never on. The base years of `th` must lie in the data."""
    th = th or Thresholds()
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("build_items needs a DataFrame indexed by date (DatetimeIndex)")
    missing = [c for c in STATION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("build_items: missing columns " + ", ".join(f"'{c}' ({STATION_COLUMNS[c]})" for c in missing)
                         + "; rename your columns to these names, or add a column of NaN for a variable you do not have")
    if ((df.index.month == 2) & (df.index.day == 29)).any():
        raise ValueError("build_items: drop 29 February first, e.g. df = df[~((df.index.month == 2) & (df.index.day == 29))]")
    doy = _doy365(df.index)
    yr = df.index.year.values
    base = _base_mask(yr, th.base)

    def sq(col, q):
        return seasonal_threshold(np.asarray(col, float), doy, base, q, th.window)

    wet = (df.pr >= 1).values
    prN = _rolling_sum(df.pr.values[:, None].astype("float64"), th.dry_days)[:, 0]
    out = pd.DataFrame({
        "WARMDAY": df.tmax.values > sq(df.tmax, th.upper),
        "WARMNIGHT": df.tmin.values > sq(df.tmin, th.upper),
        "COLDNIGHT": df.tmin.values < sq(df.tmin, th.lower),
        "HEAVYRAIN": df.pr.values >= np.nanpercentile(df.pr.values[wet & base], th.rain),
        "INTENSE1H": df.pr1h.values >= np.nanpercentile(df.pr1h.values[wet & base], th.rain),
        "GUST": df.gust.values > sq(df.gust, th.gust),
        "DRYAIR": df.rhmin.values < sq(df.rhmin, th.lower),
        "HUMID": df.rh.values > sq(df.rh, th.upper),
        "DRY30": prN < sq(prN, th.lower),
        "LOWSUN": df.sun.values < sq(df.sun, th.lower) + 1e-9,
    }, index=df.index).astype(int)
    out.columns = _names(out.columns)
    return out[ORDER]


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
    GRID_GROUP and the output of build_items and available_items. Affects the whole process."""
    global _LEGACY
    if on == _LEGACY:
        return
    m = LEGACY_NAMES if on else {v: k for k, v in LEGACY_NAMES.items()}
    for lst in (ORDER, GRID_ORDER):
        lst[:] = [m.get(h, h) for h in lst]
    for dct in (GROUP, GRID_GROUP):
        items = [(m.get(k, k), v) for k, v in dct.items()]; dct.clear(); dct.update(items)
    _LEGACY = on


def available_items(arrs: dict) -> list[str]:
    """Hazards that can be built from the variables in `arrs` (order used by build_grid_items)."""
    need = {"HUMID": "rh", "DRYAIR": "rhmin", "LOWSUN": "rad"}
    return GRID_ORDER + [h for h in EXTRA_ORDER if need[h] in arrs]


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


def build_grid_items(t: pd.DatetimeIndex, arrs: dict, base_years=(1981, 2010), upper=90.0,
                     rain_q=95.0, base_mask: np.ndarray | None = None) -> np.ndarray:
    """Return a bool array (time, cell, hazard) with hazards in `available_items(arrs)` order.
    Required keys: precip, tmax, tmin. Optional: rh (daily-mean RH), rhmin (minimum RH),
    rad (sunshine duration or surface solar radiation).
    The thresholds come from the days of `base_years` (first, last), or from the days where `base_mask` is True
    (e.g. all years except a held-out block, for cross-validation)."""
    doy = _doy365(t); yr = t.year.values
    base = np.asarray(base_mask, bool) if base_mask is not None else _base_mask(yr, base_years)
    pr, tx, tn = arrs["precip"], arrs["tmax"], arrs["tmin"]
    lower = 100 - upper
    wet = np.where(pr >= 1, pr, np.nan)
    rain_thr = nanpercentile0(wet[base], rain_q)                       # per cell, wet days
    pr5, pr30 = _rolling_sum(pr, 5), _rolling_sum(pr, 30)

    def sq(x, q):
        return seasonal_threshold_grid(x, doy, base, q)

    H = [tx > sq(tx, upper), tn > sq(tn, upper), tn < sq(tn, lower), pr >= rain_thr[None, :],
         pr5 > sq(pr5, rain_q), pr30 < sq(pr30, lower)]
    if "rh" in arrs:
        H.append(arrs["rh"] > sq(arrs["rh"], upper))
    if "rhmin" in arrs:
        H.append(arrs["rhmin"] < sq(arrs["rhmin"], lower))
    if "rad" in arrs:
        H.append(arrs["rad"] < sq(arrs["rad"], lower) + 1e-9)
    return np.stack(H, axis=-1)
