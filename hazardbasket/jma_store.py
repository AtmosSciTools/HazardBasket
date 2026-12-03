"""Canonical JMA station store (Parquet): one cleaned file per station for hourly and daily data, built once from
the raw downloads, read by every paper.

Layers
    raw      data/jma_hourly/raw/step<k>/<pack>/<block>/<y0>_<y1>.csv.gz   obsdl hourly CSV (Shift_JIS), never edited
             data/jma_kansho/<block>.csv                                    etrn daily_s1 tables (hazardbasket.io_jma)
             data/jma_extra/<block>.csv  (optional; env JMA_EXTRA)           etrn daily psl, pr10m, snow, weather text
    store    data/jma_store/                                                built by `build()`; this module reads it
             hourly/<block>.parquet   daily/<block>.parquet   meta/stations.csv  meta/rh_eras.csv
             meta/rh_rain_yearly.csv  meta/raw_files.csv  meta/manifest.json
    papers   read with load_hourly / load_daily / stations; never parse raw files themselves

Hourly file: column `time` = hour ending, JST, naive (1961-01-01 01:00 is rain from 00:00 to 01:00; the last hour of
a day is 0:00 of the next day). Complete hour grid from 1961-01-01 01:00 to the last hour downloaded. For each
element <v>: <v> (cleaned value), <v>_q (JMA quality code, int8, 0 = not observed), <v>_h (homogeneity number,
int8, -1 = none; it goes up when the station moved). wd shares ws_h.

    pr mm · tas °C · rh % · tdew °C · sun h · rad MJ/m² · pstn, psl, vp hPa · snowfall, snowdepth cm ·
    wx weather code (staffed observation hours only) · cloud tenths · vis km · ws m/s · wd degrees (from N, 16 points)

Cleaning (the same for every element): value kept when quality >= 5 (8 normal, 5 quasi-normal: a few sub-hourly
values missing, still used by JMA), else NaN; a value marked 'no phenomenon' (no rain, no sun, no snow) is 0;
cloud '0+' -> 0.5, '10-' -> 9.5; wind direction 'calm' -> NaN (ws is then 0).

Daily file: index `date` (full calendar, 29 Feb kept). Columns from jma_kansho (pr, pr1h, tmean, tmax, tmin, rh,
rhmin, ws, wsmax, gust, sun) and jma_extra (psl, pr10m, snowfall, snowdepth, wx_day, wx_night text, *_flag = etrn
quality mark ')' quasi-normal / ']' insufficient). In jma_kansho the etrn '--' (no rain) was saved as an empty cell;
on days with tmax or tmin, in years in which the variable has data, an empty pr / pr1h is set to 0 and flagged in
pr_filled / pr1h_filled. pr_hsum = sum of the 24 hourly values of that day (NaN unless all 24 are present), an
check of pr from the hourly file. From 1964 on, a zero-filled day with rain in the hourly record takes
pr = pr_hsum and pr1h = largest clock hour (flags pr_from_hourly, pr1h_from_hourly); pr_hsum is also an independent
check (it disagrees in 1961-63, when the etrn daily total used another day
boundary). Daily values are float64 (exact table decimals); hourly values float32.

Humidity sensor eras (see paper_idf/08_humidity_homogeneity): JMA hygrometers read low in near-saturated air in
roughly 2001-2013. meta/rh_eras.csv holds, per station, the two break years (b1, b2) and the mean RH in hours with
>= 2 mm of rain in the three segments (m1, m2, m3), fitted on 1990-2025 (ERA_YEARS, fixed: later years do not
change it; years after 2025 get the factor of the last era, i.e. 1). load_hourly(..., rh_correction=...) and
load_daily(..., rh_correction=...) scale RH to the latest era (factor m3/mk) and recompute tdew and vp from T and the
corrected RH: 'uniform' applies the factor at every RH, 'ramp' phases it in between 60 and 90 % RH. Raw values are
never overwritten. Hourly humidity starts in 1990-91; daily rh before 1990 is left as is (not checked).

Build (from the repository root; about 10 min on 6 cores):
    .venv/bin/python -m hazardbasket.jma_store build [--only 47646 47412] [--workers 6]
    .venv/bin/python -m hazardbasket.jma_store update           # after a download of the running year (~1-2 min)
    .venv/bin/python -m hazardbasket.jma_store daily            # daily files only (after changing daily rules)
    .venv/bin/python -m hazardbasket.jma_store check            # compare the store with the raw files
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).absolute().parents[1]   # the folder that holds the package (not resolved: the project root keeps a link to it)
DATA = Path(os.environ.get("JMA_DATA", ROOT / "data"))
STORE = Path(os.environ.get("JMA_STORE", DATA / "jma_store"))
RAW_HOURLY = DATA / "jma_hourly" / "raw"
KANSHO = DATA / "jma_kansho"
EXTRA = Path(os.environ.get("JMA_EXTRA", DATA / "jma_extra"))   # optional; days without it lack psl, pr10m, snow, wx
VERSION = "1.0"

T0 = pd.Timestamp("1961-01-01 01:00")
Q_OK = 5
NAMES = {"降水量(mm)": "pr", "気温(℃)": "tas", "相対湿度(％)": "rh", "露点温度(℃)": "tdew",
         "日照時間(時間)": "sun", "日射量(MJ/㎡)": "rad", "現地気圧(hPa)": "pstn", "海面気圧(hPa)": "psl",
         "蒸気圧(hPa)": "vp", "降雪(cm)": "snowfall", "積雪(cm)": "snowdepth", "天気": "wx",
         "雲量(10分比)": "cloud", "視程(km)": "vis", "風速(m/s)": "ws", "風向": "wd"}
SUB = {"": "", "現象なし情報": "_nophen", "品質情報": "_q", "均質番号": "_h"}
HOURLY_VARS = ["pr", "tas", "rh", "tdew", "sun", "rad", "pstn", "psl", "vp", "snowfall", "snowdepth",
               "wx", "cloud", "vis", "ws", "wd"]
PACKS = [("step1", "p"), ("step2", "thr"), ("step3", "a"), ("step3", "b"), ("current", "all")]
# "current/all": year-to-date file of the running year with all elements (paper_idf/update_current.py); its values
# fill the hours the closed-year packs do not cover
WIND16 = ["北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東",
          "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西"]
WD_DEG = {k: 22.5 * i for i, k in enumerate(WIND16)}
CLOUD = {"0+": 0.5, "10-": 9.5}
DAILY_KANSHO = ["pr", "pr1h", "tmean", "tmax", "tmin", "rh", "rhmin", "ws", "wsmax", "gust", "sun"]
RAMP = (60.0, 90.0)
ERA_YEARS = (1990, 2025)  # reference period of the humidity sensor-era fit (paper_idf notebook 08)
HSUM_FROM = 1964        # first year in which etrn daily pr = sum of the hourly values of the calendar day


# ================================================================ raw hourly -> tidy
def read_chunk(path: Path) -> tuple[pd.DatetimeIndex, dict[str, list[str]]]:
    """One obsdl CSV chunk -> (hour-ending times, {column key: raw strings}). The header is the row starting with
    '年月日時' plus all rows down to the first data row; the element name is the deepest non-empty label above the
    last row (so the wind direction under '風速' becomes 'wd'), the last row gives the sub-column (flag, quality,
    homogeneity)."""
    rows = list(csv.reader(io.StringIO(gzip.decompress(path.read_bytes()).decode("cp932"))))
    h = next(i for i, r in enumerate(rows) if r and r[0] == "年月日時")
    k = h + 1
    while k < len(rows) and not (rows[k] and rows[k][0][:4].isdigit()):
        k += 1
    head, data = rows[h:k], [r for r in rows[k:] if r and r[0][:4].isdigit()]
    t = pd.to_datetime([r[0] for r in data], format="%Y/%m/%d %H:%M:%S")
    cols = {}
    for j in range(1, len(head[0])):
        labels = [r[j] if j < len(r) else "" for r in head]
        name = next(lab for lab in reversed(labels[:-1]) if lab) if any(labels[:-1]) else labels[0]
        key = NAMES.get(name, name) + SUB.get(labels[-1], "_" + labels[-1])
        if key in cols:
            raise ValueError(f"{path}: duplicate column {key}")
        cols[key] = [r[j] if j < len(r) else "" for r in data]
    return t, cols


def _clean(key: str, raw: np.ndarray, q: np.ndarray, nophen: np.ndarray | None) -> np.ndarray:
    if key == "wd":
        v = pd.Series(raw).map(WD_DEG).to_numpy(np.float32)
    else:
        s = pd.Series(raw)
        if key == "cloud":
            s = s.replace(CLOUD)
        v = pd.to_numeric(s, errors="coerce").to_numpy(np.float32)
    if nophen is not None:
        v[(nophen == "1") & np.isnan(v)] = 0
    v[q < Q_OK] = np.nan
    return v


def parse_pack(block: str, step: str, pack: str) -> pd.DataFrame | None:
    """All chunks of one station and download pack -> DataFrame on the hour-ending index (cleaned values, _q, _h)."""
    files = sorted((RAW_HOURLY / step / pack / block).glob("*.csv.gz"))
    if not files:
        return None
    parts = [read_chunk(f) for f in files]
    keys = list(parts[0][1])
    if any(list(p[1]) != keys for p in parts):
        raise ValueError(f"{block} {step}/{pack}: header differs between chunks")
    t = parts[0][0].append([p[0] for p in parts[1:]])
    if t.has_duplicates or not t.is_monotonic_increasing:
        raise ValueError(f"{block} {step}/{pack}: chunks overlap or are out of order")
    cat = {k: np.concatenate([p[1][k] for p in parts]) for k in keys}
    out = {}
    for k in keys:
        if k.endswith(("_q", "_h", "_nophen")):
            continue
        q = pd.to_numeric(pd.Series(cat[k + "_q"]), errors="coerce").fillna(0).to_numpy(np.int8)
        out[k] = _clean(k, cat[k], q, cat.get(k + "_nophen"))
        out[k + "_q"] = q
        if k + "_h" in cat:
            out[k + "_h"] = pd.to_numeric(pd.Series(cat[k + "_h"]), errors="coerce").fillna(-1).to_numpy(np.int8)
    return pd.DataFrame(out, index=t)


def hourly_frame(block: str) -> pd.DataFrame:
    """All packs of one station on the complete hour grid, columns in HOURLY_VARS order."""
    frames = [f for s, p in PACKS if (f := parse_pack(block, s, p)) is not None]
    if not frames:
        raise FileNotFoundError(f"no hourly raw files for {block}")
    end = max(f.index[-1] for f in frames)
    grid = pd.date_range(T0, end, freq="h", name="time")
    x = pd.DataFrame(index=grid)
    for f in frames:                                   # closed years first; later packs only fill gaps
        f = f.reindex(grid)
        for c in f:
            x[c] = f[c] if c not in x else x[c].combine_first(f[c])
    order = []
    for v in HOURLY_VARS:
        order += [c for c in (v, v + "_q", v + "_h") if c in x]
    x = x[order]
    for c in x:
        if c.endswith("_q"):
            x[c] = x[c].fillna(0).astype(np.int8)
        elif c.endswith("_h"):
            x[c] = x[c].fillna(-1).astype(np.int8)
        else:
            x[c] = x[c].astype(np.float32)
    return x


# ================================================================ daily
def daily_frame(block: str, hourly: pd.DataFrame | None = None) -> pd.DataFrame:
    d = pd.read_csv(KANSHO / f"{block}.csv", index_col=0, parse_dates=True)[DAILY_KANSHO]
    cal = pd.date_range(d.index[0], d.index[-1], freq="D", name="date")
    d = d.reindex(cal)
    yr = d.index.year
    observed_day = d[["tmax", "tmin"]].notna().any(axis=1)
    for c in ("pr", "pr1h"):
        has_year = d[c].notna().groupby(yr).transform("sum") > 0
        fill = d[c].isna() & observed_day & has_year
        d[c] = d[c].mask(fill, 0.0)
        d[c + "_filled"] = fill
    f = EXTRA / f"{block}.csv"
    if f.exists():
        e = pd.read_csv(f, index_col=0, parse_dates=True, low_memory=False)
        for c in ("psl", "pr10m", "snowfall", "snowdepth"):
            d[c] = e[c].reindex(cal).astype(float)
        for c in ("snowfall_flag", "snowdepth_flag", "wx_day", "wx_night"):
            d[c] = e[c].reindex(cal).astype("string")
    if hourly is not None and "pr" in hourly:
        pr = hourly["pr"]
        day = (pr.index - pd.Timedelta(hours=1)).normalize()
        g = pr.groupby(day)
        d["pr_hsum"] = g.sum(min_count=24).where(g.count() == 24).reindex(cal).astype(float).round(1)
        hmax = g.max().where(g.count() == 24).reindex(cal).astype(float).round(1)
        # zero-filled days that the hourly record shows were wet: take the hourly values (from HSUM_FROM on, when
        # daily and hourly totals use the same day). pr1h gets the largest clock hour, a lower bound of the
        # sliding 60-min maximum.
        ok = (d.index.year >= HSUM_FROM) & d.pr_hsum.gt(0)
        d["pr_from_hourly"] = d.pr_filled & ok
        d.loc[d.pr_from_hourly, "pr"] = d.pr_hsum
        d["pr1h_from_hourly"] = d.pr1h_filled & ok & hmax.gt(0)
        d.loc[d.pr1h_from_hourly, "pr1h"] = hmax
    return d          # float64 kept: values are exact decimals from the tables, running sums stay reproducible


# ================================================================ humidity eras
def rh_rain_yearly(x: pd.DataFrame, thr: float = 2.0, y0: int = 1990) -> pd.DataFrame:
    """Per year: median / mean RH in hours with rain >= thr mm, their number, share reading >= 99 %, yearly max RH."""
    x = x[x.index.year >= y0]
    y = pd.Index((x.index - pd.Timedelta(hours=1)).year, name="year")
    rain = x.pr >= thr
    rr = x.rh.where(rain)
    return pd.DataFrame({"rh_rain": rr.groupby(y).median(), "rh_rain_mean": rr.groupby(y).mean(),
                         "n_rain": rain.groupby(y).sum(),
                         "sat_rain": (rr >= 99).groupby(y).sum() / rain.groupby(y).sum(),
                         "rh_max": x.rh.groupby(y).max()})


def two_breaks(s: pd.Series, min_seg: int = 3) -> dict:
    """Best piecewise-constant least-squares fit with two breaks (three segments of >= min_seg values).
    Returns first years of segments 2 and 3 (b1, b2), segment means (m1..m3) and the SSE gain over one constant."""
    s = s.dropna()
    x, v = s.index.to_numpy(), s.to_numpy(float)
    n, best = len(v), (np.inf, None, None)
    cs, cs2 = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(v * v)]
    sse = lambda a, b: cs2[b] - cs2[a] - (cs[b] - cs[a]) ** 2 / (b - a)  # noqa: E731
    for i in range(min_seg, n - 2 * min_seg + 1):
        for j in range(i + min_seg, n - min_seg + 1):
            e = sse(0, i) + sse(i, j) + sse(j, n)
            if e < best[0]:
                best = (e, i, j)
    e, i, j = best
    if i is None:
        return {"b1": np.nan, "b2": np.nan, "m1": np.nan, "m2": np.nan, "m3": np.nan, "gain": np.nan}
    return {"b1": int(x[i]), "b2": int(x[j]), "m1": v[:i].mean(), "m2": v[i:j].mean(), "m3": v[j:].mean(),
            "gain": 1 - e / sse(0, n)}


def magnus_es(t):
    """Saturation vapour pressure over water (hPa), Magnus (a = 17.62, b = 243.12, c = 6.112)."""
    return 6.112 * np.exp(17.62 * t / (243.12 + t))


def magnus_td(tas, rh):
    """Dew point (°C) from temperature (°C) and relative humidity (%), Magnus formula."""
    a, b = 17.62, 243.12
    g = np.log(np.clip(rh, 1, 100) / 100) + a * tas / (b + tas)
    return b * g / (a - g)


def rh_factor(years, rh, era: dict, kind: str, ramp=RAMP, y0: int | None = 1990) -> np.ndarray:
    """Multiplicative RH correction to the latest sensor era. years: hour-start or calendar years of each value."""
    years, rh = np.asarray(years), np.asarray(rh, float)
    f = np.ones(len(years))
    if not np.isfinite(era.get("b1", np.nan)):
        return f
    f[years < era["b1"]] = era["m3"] / era["m1"]
    f[(years >= era["b1"]) & (years < era["b2"])] = era["m3"] / era["m2"]
    if y0 is not None:
        f[years < y0] = 1.0
    if kind == "ramp":
        w = np.clip((rh - ramp[0]) / (ramp[1] - ramp[0]), 0, 1)
        f = 1 + (f - 1) * np.nan_to_num(w)
    elif kind != "uniform":
        raise ValueError("rh_correction must be None, 'uniform' or 'ramp'")
    return f


# ================================================================ readers
def stations() -> pd.DataFrame:
    """Station list (index block_no as str) with coordinates and data coverage of the store."""
    return pd.read_csv(STORE / "meta" / "stations.csv", dtype={"block_no": str}).set_index("block_no")


def rh_eras() -> pd.DataFrame:
    return pd.read_csv(STORE / "meta" / "rh_eras.csv", dtype={"block_no": str}).set_index("block_no")


def load_hourly(block: str, cols=None, flags: bool = False, rh_correction: str | None = None,
                start=None, end=None) -> pd.DataFrame:
    """Hourly data of one station, index = hour ending (JST). cols: element names (default all); flags=True adds
    <v>_q and <v>_h. rh_correction='uniform' or 'ramp' replaces rh, tdew and vp by sensor-era corrected values
    (tdew and vp recomputed from tas and corrected rh)."""
    want = None
    if cols is not None:
        want = list(dict.fromkeys(cols))
        if rh_correction:
            want = list(dict.fromkeys(want + ["tas", "rh"]))
        if flags:
            want = want + [c + s for c in want for s in ("_q", "_h")]
        want = ["time"] + want
    tab = pd.read_parquet(STORE / "hourly" / f"{block}.parquet", columns=_existing(block, want))
    x = tab.set_index("time")
    if start is not None or end is not None:
        x = x.loc[start:end]
    if rh_correction:
        era = rh_eras().loc[block].to_dict()
        yr = (x.index - pd.Timedelta(hours=1)).year
        rh = (x.rh * rh_factor(yr, x.rh, era, rh_correction, y0=None)).clip(0, 100).astype(np.float32)
        x["rh"] = rh
        if "tdew" in x or cols is None or "tdew" in cols:
            x["tdew"] = magnus_td(x.tas, rh).astype(np.float32)
        if "vp" in x:
            x["vp"] = (magnus_es(x.tas) * rh / 100).astype(np.float32)
    if cols is not None:
        keep = [c for c in tab.columns if c != "time" and (c in cols or (flags and c.rsplit("_", 1)[0] in cols))]
        x = x[keep]
    if not flags:
        x = x[[c for c in x if not c.endswith(("_q", "_h"))]]
    return x


def _existing(block: str, want):
    if want is None:
        return None
    import pyarrow.parquet as pq
    have = set(pq.read_schema(STORE / "hourly" / f"{block}.parquet").names)
    return [c for c in want if c in have]


def load_daily(block: str, cols=None, rh_correction: str | None = None) -> pd.DataFrame:
    """Daily data of one station, index = date. rh_correction scales rh and rhmin from 1990 on (see module doc)."""
    x = pd.read_parquet(STORE / "daily" / f"{block}.parquet").set_index("date")
    if rh_correction:
        era = rh_eras().loc[block].to_dict()
        for c in ("rh", "rhmin"):
            x[c] = (x[c] * rh_factor(x.index.year, x[c], era, rh_correction)).clip(0, 100)
    return x if cols is None else x[list(cols)]


# ================================================================ build
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_daily_station(block: str) -> str:
    """Rewrite daily/<block>.parquet only, reading pr from the existing hourly file."""
    hf = STORE / "hourly" / f"{block}.parquet"
    hx = load_hourly(block, cols=["pr"]) if hf.exists() else None
    daily_frame(block, hx).reset_index().to_parquet(STORE / "daily" / f"{block}.parquet", compression="zstd",
                                                    index=False)
    return block


def incremental_hourly(block: str) -> pd.DataFrame:
    """Hourly frame from the existing hourly/<block>.parquet (closed years kept as they are) plus the year-to-date
    file parsed again. Same result as hourly_frame() as long as the closed-year raw files did not change."""
    old = pd.read_parquet(STORE / "hourly" / f"{block}.parquet").set_index("time")
    cur = parse_pack(block, "current", "all")
    if cur is None:
        return old
    cut = cur.index[0]
    keep = old[old.index < cut]
    grid = pd.date_range(cut, cur.index[-1], freq="h", name="time")
    cur = cur.reindex(grid)
    new = pd.DataFrame(index=grid)
    for c in old.columns:
        if c.endswith("_q"):
            new[c] = cur[c].fillna(0).astype(np.int8) if c in cur else np.int8(0)
        elif c.endswith("_h"):
            new[c] = cur[c].fillna(-1).astype(np.int8) if c in cur else np.int8(-1)
        else:
            new[c] = cur[c].astype(np.float32) if c in cur else np.float32(np.nan)
    return pd.concat([keep, new.astype(keep.dtypes.to_dict())])


def build_station(block: str, incremental: bool = False) -> dict:
    """Write hourly/<block>.parquet and daily/<block>.parquet; return a summary row (or an error).
    incremental=True re-reads only the year-to-date raw file (see incremental_hourly)."""
    try:
        row = {"block_no": block}
        hx = None
        try:
            hx = (incremental_hourly(block) if incremental and (STORE / "hourly" / f"{block}.parquet").exists()
                  else hourly_frame(block))
        except FileNotFoundError:
            pass
        if hx is not None:
            (STORE / "hourly").mkdir(parents=True, exist_ok=True)
            hx.reset_index().to_parquet(STORE / "hourly" / f"{block}.parquet", compression="zstd", index=False)
            row.update(hourly_first=str(hx.index[0]), hourly_last=str(hx.index[-1]), hourly_rows=len(hx))
            for v in HOURLY_VARS:
                if v in hx:
                    ok = hx[v].notna()
                    row[f"h_{v}_frac"] = round(float(ok.mean()), 4)
                    row[f"h_{v}_from"] = int(hx.index[ok.argmax()].year) if ok.any() else None
            if {"pr", "rh"} <= set(hx):
                ry = rh_rain_yearly(hx).assign(block_no=block)
                row["_rh_yearly"] = ry.reset_index().to_dict("list")
        if (KANSHO / f"{block}.csv").exists():
            dx = daily_frame(block, hx)
            (STORE / "daily").mkdir(parents=True, exist_ok=True)
            dx.reset_index().to_parquet(STORE / "daily" / f"{block}.parquet", compression="zstd", index=False)
            row.update(daily_first=str(dx.index[0].date()), daily_last=str(dx.index[-1].date()), daily_rows=len(dx))
        row["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        row = {"block_no": block, "status": f"{type(e).__name__}: {e}"}
    return row


def raw_file_table(workers: int = 6, old: pd.DataFrame | None = None) -> pd.DataFrame:
    """Path, size and sha256 of every raw file. With `old` (a previous table), files of closed years whose size did
    not change keep their checksum; the year-to-date and daily files are always hashed again."""
    files = sorted(RAW_HOURLY.rglob("*.csv.gz")) + sorted(KANSHO.glob("*.csv")) + sorted(EXTRA.glob("*.csv"))
    rel = [str(f.relative_to(ROOT if f.is_relative_to(ROOT) else DATA)) for f in files]
    size = [f.stat().st_size for f in files]
    known = {} if old is None else {r.path: (r.bytes, r.sha256) for r in old.itertuples()}
    redo = [i for i, (r, n) in enumerate(zip(rel, size))
            if "/current/" in r or not r.endswith(".csv.gz") or known.get(r, (None,))[0] != n]
    with Pool(workers) as pool:
        new = dict(zip(redo, pool.map(_sha256, [files[i] for i in redo], chunksize=16)))
    sums = [new[i] if i in new else known[r][1] for i, r in enumerate(rel)]
    return pd.DataFrame({"path": rel, "bytes": size, "sha256": sums})


def build(only=None, workers: int = 6, incremental: bool = False) -> None:
    blocks = sorted({p.name for s, k in PACKS if (RAW_HOURLY / s / k).exists()
                     for p in (RAW_HOURLY / s / k).iterdir() if p.is_dir()}
                    | {p.stem for p in KANSHO.glob("4*.csv")})
    if only:
        blocks = [b for b in blocks if b in only]
    with Pool(workers) as pool:
        from functools import partial
        rows = list(pool.imap_unordered(partial(build_station, incremental=incremental), blocks))
    bad = {r["block_no"]: r["status"] for r in rows if r["status"] != "ok"}
    meta = STORE / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    ry = pd.concat([pd.DataFrame(r.pop("_rh_yearly")) for r in rows if "_rh_yearly" in r], ignore_index=True)
    summ = pd.DataFrame(rows).set_index("block_no").sort_index()
    st = pd.read_csv(KANSHO / "stations.csv", dtype={"block_no": str}).set_index("block_no")
    if only and (meta / "stations.csv").exists():                     # partial rebuild: update rows in place
        old = pd.read_csv(meta / "stations.csv", dtype={"block_no": str}).set_index("block_no")
        summ = st.join(summ, how="right").combine_first(old)
        oldry = pd.read_csv(meta / "rh_rain_yearly.csv", dtype={"block_no": str})
        ry = pd.concat([oldry[~oldry.block_no.isin(only)], ry], ignore_index=True)
    else:
        summ = st.join(summ, how="right")
    summ.drop(columns="status").to_csv(meta / "stations.csv")
    ry = ry.sort_values(["block_no", "year"])
    ry.to_csv(meta / "rh_rain_yearly.csv", index=False)
    ref = ry[ry.year.between(*ERA_YEARS)]                  # fixed period: new years must not move the correction
    eras = pd.DataFrame({b: two_breaks(g.set_index("year").rh_rain_mean) for b, g in ref.groupby("block_no")}).T
    eras.index.name = "block_no"
    eras.to_csv(meta / "rh_eras.csv")
    old_files = meta / "raw_files.csv"
    files = raw_file_table(workers, pd.read_csv(old_files) if incremental and old_files.exists() else None)
    files.to_csv(meta / "raw_files.csv", index=False)
    import pyarrow
    man = {"version": VERSION, "built": pd.Timestamp.now().isoformat(timespec="seconds"), "mode": "update" if incremental else "full",
           "pandas": pd.__version__, "pyarrow": pyarrow.__version__, "stations": int(len(summ)),
           "hourly_files": len(list((STORE / "hourly").glob("*.parquet"))),
           "daily_files": len(list((STORE / "daily").glob("*.parquet"))),
           "raw_files": int(len(files)), "raw_bytes": int(files.bytes.sum()),
           "raw_digest": hashlib.sha256("".join(files.sha256).encode()).hexdigest(),
           "quality_min": Q_OK, "rh_ramp": list(RAMP), "problems": bad}
    (meta / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(f"built {len(rows) - len(bad)}/{len(rows)} stations ->", STORE, "problems:" if bad else "", bad or "")


def check(workers: int = 6) -> None:
    """Raw files unchanged since the build (sha256 per file)?"""
    old = pd.read_csv(STORE / "meta" / "raw_files.csv")
    new = raw_file_table(workers)
    m = old.merge(new, on="path", how="outer", suffixes=("_build", "_now"), indicator=True)
    diff = m[(m._merge != "both") | (m.sha256_build != m.sha256_now)]
    print(f"{len(new)} raw files, {len(diff)} added / removed / changed since the build")
    if len(diff):
        print(diff[["path", "_merge"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build or check the canonical JMA store.")
    ap.add_argument("cmd", choices=["build", "update", "daily", "check"])
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.only, a.workers)
    elif a.cmd == "update":                      # after paper_idf/update_current.py: re-read only the running year
        build(a.only, a.workers, incremental=True)
    elif a.cmd == "daily":                       # daily files only (hourly files must exist)
        blocks = a.only or sorted(p.stem for p in (STORE / "daily").glob("*.parquet"))
        with Pool(a.workers) as pool:
            print(len(pool.map(build_daily_station, blocks)), "daily files rewritten")
    else:
        check(a.workers)
    sys.exit(0)
