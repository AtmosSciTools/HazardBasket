"""Download daily observations from the JMA 'etrn' historical tables (staffed stations, daily_s1).

    python tools/io_jma.py 40:47646 1981 2020 --out data/jma_kansho/47646.csv   # one station (prec_no:block_no)
    python tools/io_jma.py stations                                           # the list of staffed stations
    python tools/io_jma.py kansho 1981 2020                                   # every staffed station
"""
from __future__ import annotations

import io
import re
import time
from pathlib import Path

import pandas as pd
import requests

URL = ("https://www.data.jma.go.jp/stats/etrn/view/daily_s1.php"
       "?prec_no={prec}&block_no={block}&year={y}&month={m}&day=&view=")
# column index in the etrn table -> variable name
COLS = {0: "day", 3: "pr", 4: "pr1h", 6: "tmean", 7: "tmax", 8: "tmin",
        9: "rh", 10: "rhmin", 11: "ws", 12: "wsmax", 14: "gust", 16: "sun"}

# A few staffed stations used in the paper (prec_no, block_no)
STATIONS = {
    "sapporo": (14, 47412),
    "tsukuba": (40, 47646),
    "fukuoka": (82, 47807),
    "naha":    (91, 47936),
}


def _num(x) -> float:
    """Parse a JMA cell; strips quality marks such as ')' or ']'. '--' (phenomenon absent, e.g. no rain) -> 0;
    '///', '×' and empty cells (not observed / missing) -> NaN."""
    sx = str(x).strip()
    if sx.startswith("--"):
        return 0.0
    m = re.search(r"-?\d+(\.\d+)?", sx)
    return float(m.group()) if m else float("nan")


def fetch_month(prec: int, block: int, year: int, month: int, session=None) -> pd.DataFrame:
    s = session or requests
    r = s.get(URL.format(prec=prec, block=block, y=year, m=month), timeout=30)
    r.encoding = "utf-8"
    t = pd.read_html(io.StringIO(r.text), attrs={"id": "tablefix1"})[0]
    t = t.iloc[:, list(COLS)]
    t.columns = list(COLS.values())
    t = t.apply(lambda c: c.map(_num))
    t["date"] = pd.to_datetime(dict(year=year, month=month, day=t.day.astype(int)))
    return t.drop(columns="day")


def fetch_station(prec: int, block: int, y0: int, y1: int, out: str | Path,
                  pause: float = 0.3, verbose: bool = True) -> pd.DataFrame:
    """Fetch all months y0..y1 and write a CSV indexed by date."""
    frames = []
    with requests.Session() as s:
        for y in range(y0, y1 + 1):
            for m in range(1, 13):
                frames.append(fetch_month(prec, block, y, m, s))
                time.sleep(pause)
            if verbose:
                print(block, y, flush=True)
    df = pd.concat(frames).set_index("date")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out)
    return df


SELECT = "https://www.data.jma.go.jp/stats/etrn/select/prefecture.php?prec_no={prec}&block_no=&year=&month=&day=&view="
PREC_NOS = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 31, 32, 33, 34, 35, 36, 40, 41, 42, 43, 44, 45,
            46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 73, 74, 81,
            82, 83, 84, 85, 86, 87, 88, 91]          # all prefectures / Hokkaido regions (99 = Antarctica excluded)


def list_kansho(active_only: bool = True) -> pd.DataFrame:
    """All staffed JMA stations (kansho, type 's' in the etrn station pages) with coordinates."""
    rows = []
    with requests.Session() as s:
        for prec in PREC_NOS:
            r = s.get(SELECT.format(prec=prec), timeout=30); r.encoding = "utf-8"
            for m in re.findall(r"viewPoint\(([^)]*)\)", r.text):
                f = [x.strip().strip("'") for x in m.split(",")]
                if f[0] != "s":
                    continue
                rows.append(dict(prec_no=prec, block_no=int(f[1]), name=f[2], kana=f[3],
                                 lat=int(f[4]) + float(f[5]) / 60, lon=int(f[6]) + float(f[7]) / 60,
                                 height=float(f[8]), end_year=int(f[15])))
            time.sleep(.3)
    S = pd.DataFrame(rows).drop_duplicates("block_no").reset_index(drop=True)
    return S[S.end_year == 9999].reset_index(drop=True) if active_only else S


def _safe_month(prec, block, y, m, session):
    for k in range(4):
        try:
            return fetch_month(prec, block, y, m, session)
        except ValueError:                      # no table: no data for this month
            return None
        except requests.RequestException:
            time.sleep(10 * 2 ** k)
    return None


def fetch_station_cached(prec: int, block: int, y0: int, y1: int, out_dir: str | Path, pause: float = 0.3) -> Path:
    """Like fetch_station, but caches one CSV per year in <out_dir>/parts/<block>/ so the download resumes,
    and skips years without any data. Writes <out_dir>/<block>.csv."""
    out_dir = Path(out_dir); cache = out_dir / "parts" / str(block); cache.mkdir(parents=True, exist_ok=True)
    with requests.Session() as s:
        for y in range(y0, y1 + 1):
            f = cache / f"{y}.csv"
            if f.exists():
                continue
            frames = [d for m in range(1, 13) if (d := _safe_month(prec, block, y, m, s)) is not None
                      and not time.sleep(pause)]
            empty = pd.DataFrame(columns=list(COLS.values())[1:] + ["date"])
            (pd.concat(frames) if frames else empty).to_csv(f, index=False)
    parts = [pd.read_csv(f) for f in sorted(cache.glob("*.csv"))]
    df = pd.concat([p for p in parts if len(p)]).set_index("date").sort_index()
    out = out_dir / f"{block}.csv"; df.to_csv(out)
    return out


def fetch_kansho(y0: int, y1: int, out_dir: str | Path = "data/jma_kansho", workers: int = 3) -> None:
    """Download all active staffed stations, `workers` stations at a time (each pausing between pages)."""
    from concurrent.futures import ThreadPoolExecutor
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    lst = out_dir / "stations.csv"
    S = pd.read_csv(lst) if lst.exists() else list_kansho()
    S.to_csv(lst, index=False)
    print(len(S), "staffed stations", flush=True)

    def one(row):
        try:
            fetch_station_cached(int(row.prec_no), int(row.block_no), y0, y1, out_dir)
            print("done", row.block_no, row.name, flush=True)
        except Exception as e:  # noqa: BLE001
            print("FAILED", row.block_no, row.name, type(e).__name__, e, flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, S.itertuples()))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "stations":                 # the list of staffed stations, with coordinates
        out = Path(sys.argv[2] if len(sys.argv) > 2 else "data/jma_kansho/stations.csv")
        out.parent.mkdir(parents=True, exist_ok=True); list_kansho().to_csv(out, index=False)
        print("wrote", out); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "kansho":
        fetch_kansho(int(sys.argv[2]), int(sys.argv[3]))
        sys.exit()
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("station", help="name in STATIONS, or 'prec_no:block_no'")
    ap.add_argument("y0", type=int); ap.add_argument("y1", type=int)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    prec, block = STATIONS[a.station] if a.station in STATIONS else map(int, a.station.split(":"))
    fetch_station(prec, block, a.y0, a.y1, a.out or f"data/raw/{a.station}_daily.csv")
