"""Shared setup of the notebooks that reproduce the GMD paper (paper/README.md: which notebook makes what).

Every notebook starts with `from common import *`. The notebooks are made of blocks that each correspond to one step
of the workflow; a block starts with `RES = step("group", "NN_name")`, which sets the results folder of its group
(results/station, results/grid, results/tsukuba) and the prefix of the files it writes. Study design (Sect. 5):
1981-2020 without 29 February; thresholds, discovery and training on 1981-2010, test 2011-2020; 500 year-shuffle
surrogates; 4-day horizon. All formulas come from the package `hazardbasket`; the functions here only run them on
many grid cells at once, reduce the results, read and write them, and draw maps.
"""
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import patheffects as pe
from matplotlib.colors import TwoSlopeNorm, Normalize, LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import FuncFormatter, NullFormatter
from scipy.optimize import minimize
from scipy.stats import rankdata, false_discovery_control, spearmanr, poisson
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from IPython.display import Markdown, display

import hazardbasket as hb

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))   # the readers of the paper's inputs
from readers import load_era5land, load_jma  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 24)

# --- folders (the notebooks run in paper/)
DATA = "../data/era5land"                         # ERA5-Land Japan box, 1981-2020 (python tools/io_era5land.py)
JMA = "../data/jma_kansho/47646.csv"              # Tateno (Tsukuba), JMA daily table
TSUKUBA = "results/station"                       # the station results the grid code must reproduce (Sect. 4, Appendix A3)
FIGURES = "figures"                               # the figures of the paper (Fig01.png ... FigC09.png)
NB = TAB = FIG = RES = GROUP = None
FIGNO = {}
FIG0 = 0


def step(group, notebook, fig0=0):
    """Start a block: results go to results/<group>/<NN>_*, its figures (only those of the paper) to
    figures/work/<group>/<NN>_<kk>_*.png. Returns the results folder."""
    global NB, TAB, FIG, RES, GROUP, FIG0
    GROUP, NB, FIG0 = group, notebook, fig0
    RES = TAB = f"results/{group}"; FIG = f"figures/work/{group}"
    FIGNO.clear()
    for d_ in (RES, FIG, FIGURES):
        os.makedirs(d_, exist_ok=True)
    return RES


def save(fig, name):
    # figures/work/<group>/<NN>_<kk>_<name>.png, kk = order of the figure in the block
    k_ = FIGNO.setdefault(name, FIG0 + len(FIGNO) + 1)
    fig.savefig(f"{FIG}/{NB[:2]}_{k_:02d}_{name}.png", dpi=200, bbox_inches="tight")


# --- arrays between blocks: NetCDF for the grid (labelled dimensions), one labelled CSV per array for single series
def save_nc(step_, name, coords=None, **vars_):
    """vars_: name = (dims, array). Writes results/<group>/<NN>_<name>.nc with zlib compression."""
    ds = xr.Dataset({k: (d, np.asarray(v)) for k, (d, v) in vars_.items()}, coords=coords)
    for c, v in (("hazard", HAZ), ("hazard2", HAZ), ("pair", PAIRS)):
        if c in ds.dims:
            ds = ds.assign_coords({c: v})
    path = f"{RES}/{step_[:2]}_{name}.nc"
    ds.to_netcdf(path, encoding={k: {"zlib": True, "complevel": 4} for k in ds.data_vars})
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB):", ", ".join(ds.data_vars))


def load_nc(step_, name):
    path = f"{RES}/{step_[:2]}_{name}.nc"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: run the block {step_} first")
    with xr.open_dataset(path) as ds:
        return ds.load()


def _path(step_, key):
    return f"{RES}/{step_[:2]}_{key}.csv"


# --- study design (Sect. 5), shared by every notebook
Y0, Y1, TEST0 = 1981, 2020, 2011
BASE = (Y0, TEST0 - 1)
NPERM, NBOOT, HORIZON = 500, 1000, 4
HAZ = ["WARMDAY", "WARMNIGHT", "COLDNIGHT", "HEAVYRAIN", "WET5", "DRY30", "HUMID", "DRYAIR"]   # = hb.available_items order
TATENO = (36.056666666666665, 140.125)            # JMA 47646 (Tateno, Tsukuba)
IU = np.triu_indices(len(HAZ), 1)
PAIRS = [f"{HAZ[a]}–{HAZ[b]}" for a, b in zip(*IU)]


def calendar():
    # the 14 600-day calendar without 29 February, and what every step derives from it
    CAL = pd.date_range(f"{Y0}-01-01", f"{Y1}-12-31", freq="D"); CAL = CAL[~((CAL.month == 2) & (CAL.day == 29))]
    yr, mon = CAL.year.values, CAL.month.values
    return CAL, yr, mon, yr < TEST0, yr >= TEST0, hb.doy365(CAL)   # CAL, yr, mon, TR, TE, DOY


def japan_cells(lat, lon):
    """Land cells of the analysis domain inside the 24–46N, 127–146E box: drops the cells of the Asian mainland, the
    cells north of 45.6N, and the cells east of 145.35E and north of 43.55N (purely geometric rules)."""
    mainland_sw = ((lon < 129.0) & (lat > 33.9)) | ((lon < 130.0) & (lat > 34.75))
    mainland_n = ((lat > 40.5) & (lon < 139.3)) | (lat > 45.6) | ((lon > 145.35) & (lat > 43.55))
    return ~(mainland_sw | mainland_n)


def nearest_cell(cells, lat, lon):
    # index of the grid cell nearest to (lat, lon), and its distance in km
    d = np.hypot(cells.lat - lat, (cells.lon - lon) * np.cos(np.deg2rad(lat))) * 111.2
    return int(np.argmin(d.values)), float(d.min())


# --- year shuffle on the whole grid
def year_perms(seed, years, nperm, n):
    """(nperm, n, years) permuted years of every surrogate and hazard column, drawn exactly as hb.permutation_pvalues
    with this seed draws them (hb.year_shuffle: one rng.permutation of the years per column, in column order).
    Applied to every cell, all cells get the same permutation: the surrogate keeps the spatial dependence between
    cells (needed for field significance), and each cell gets the p-values hb.permutation_pvalues would give it."""
    rng = np.random.default_rng(seed); uy = np.unique(years)
    return np.array([[rng.permutation(uy) for _ in range(n)] for _ in range(nperm)])


def time_order(perm_years, years):
    # time indices of a surrogate column: the 365-day blocks of the permuted years, one after the other
    uy = np.unique(years); first = {y: np.flatnonzero(years == y)[0] for y in uy}
    return np.concatenate([np.arange(first[y], first[y] + 365) for y in perm_years])


def surrogate(Hc, perms_k, years):
    # one year-shuffle surrogate of a (time, cell, hazard) block: column j takes the years perms_k[j], every cell alike
    Hs = np.empty_like(Hc)
    for j, py in enumerate(perms_k):
        Hs[:, :, j] = Hc[time_order(py, years), :, j]
    return Hs


def null_stats(Hc, perms, years):
    """Year-shuffle surrogates of a (time, cell, hazard) 0/1 block. Returns, per surrogate, the same-day joint counts
    n*_ij and the lagged lift* (i today, j within 1–3 days), both (surrogate, cell, hazard, hazard2), float64.
    n_i is the same in every surrogate, so 'same-day lift* >= lift' is 'n*_ij >= n_ij' (exact integer comparison)."""
    K = len(perms); T, c, n = Hc.shape
    nsame = np.empty((K, c, n, n)); llag = np.empty((K, c, n, n))
    for k in range(K):
        Hs = surrogate(Hc, perms[k], years)
        Ls = hb.lagged(Hs.reshape(T, -1)).reshape(Hs.shape)
        nsame[k] = counts(Hs, Hs)
        llag[k] = lift_from_counts(counts(Hs, Ls), Hs.sum(0).astype(float), Ls.sum(0).astype(float), T)
    return nsame, llag


def chunks(n_cells, size=400):
    return [slice(a, min(a + size, n_cells)) for a in range(0, n_cells, size)]


def counts(A, B):
    """(time, cell, i) and (time, cell, j) 0/1 arrays -> (cell, i, j) joint counts (float64, exact)."""
    a = np.ascontiguousarray(np.transpose(A, (1, 2, 0)), dtype=np.float32)   # (cell, i, time)
    b = np.ascontiguousarray(np.transpose(B, (1, 0, 2)), dtype=np.float32)   # (cell, time, j)
    return np.matmul(a, b).astype(np.float64)                                  # integers < 2^24: exact in float32


def lift_from_counts(nij, ni, nj, T):
    # lift = T n_ij / (n_i n_j) (= hb.lift_matrix); NaN where a hazard never occurs
    with np.errstate(divide="ignore", invalid="ignore"):
        return T * nij / (ni[..., :, None] * nj[..., None, :])


def bh_rows(P):
    # Benjamini–Hochberg along the last axis, row by row (one family of tests per cell)
    P2 = P.reshape(P.shape[0], -1)
    return np.array([hb.bh_fdr(r) for r in P2]).reshape(P.shape)


def compare(rows):
    # rows: (quantity, should be, grid code gives[, tolerance]); shows a table and stops if any row differs
    out = []
    for r in rows:
        name, a, b = r[:3]; tol = r[3] if len(r) > 3 else 1e-9
        if isinstance(a, (bool, np.bool_, str)) or isinstance(b, (bool, np.bool_, str)):
            ok = a == b
        else:
            a_, b_ = np.asarray(a, float), np.asarray(b, float)
            ok = bool(np.array_equal(np.isnan(a_), np.isnan(b_)) and np.all(np.abs(a_ - b_)[~np.isnan(a_)] <= tol))
        f = lambda v: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v) if np.ndim(v) == 0 else f"array{np.shape(v)}")
        out.append((name, f(a), f(b), "✓" if ok else "✗ differs"))
    T = pd.DataFrame(out, columns=["quantity", "should be", "computed", ""])
    display(T)
    assert (T[""] == "✓").all(), "a value differs"


# --- tier B: the next-day model of one location, reduced to sums per test year
MODELS = ["climatology", "persistence", "full"]


def auc_pairs(p, y, yi, ny):
    """Mann–Whitney pieces of the AUC by test year: C[y1, y2] = number of (positive day of year y1, negative day of
    year y2) pairs ranked right, ties counting 1/2. The AUC of any set of years (a bootstrap resample) is
    sum_{y1, y2} w1 w2 C / (sum w npos)(sum w nneg), exactly roc_auc_score on the concatenated days."""
    C = np.zeros((ny, ny))
    neg = [np.sort(p[(yi == b) & (y == 0)]) for b in range(ny)]
    for a in range(ny):
        pa = p[(yi == a) & (y == 1)]
        if len(pa) == 0:
            continue
        for b in range(ny):
            lo = np.searchsorted(neg[b], pa, "left"); hi = np.searchsorted(neg[b], pa, "right")
            C[a, b] = lo.sum() + .5 * (hi - lo).sum()
    return C


def nextday_cell(Xc, mon, TR, TE, yr):
    """One location (time, hazard): fit the three nested next-day models (block 06.1 of 1_station_checks) on the training days (hb.NextDayModel),
    score the test days with a known next day, and return everything per test year so that any statistic of blocks 07.1–07.3
    on any resample of years is a ratio of sums. Also the weights of the full model (target, lag, hazard)."""
    X = np.asarray(Xc, float); n = X.shape[1]; Yn = np.roll(X, -1, axis=0)
    mk = TE.copy(); mk[-1] = False
    years = np.unique(yr[mk]); yi = yr[mk] - years[0]; ny = len(years)
    fits = {m: hb.NextDayModel(mode=m).fit(X, mon, TR) for m in MODELS}
    PR = {m: f.predict_proba(X, mon) for m, f in fits.items()}
    out = {k: np.zeros((len(MODELS), n, ny)) for k in ("brier_sum", "logloss_sum", "p_sum")}
    out["auc_pairs"] = np.zeros((len(MODELS), n, ny, ny))
    out["n_pos"] = np.array([np.bincount(yi, Yn[mk, h], minlength=ny) for h in range(n)])
    out["n_day"] = np.bincount(yi, minlength=ny).astype(float)
    for a, m in enumerate(MODELS):
        for h in range(n):
            p, y = PR[m][mk, h], Yn[mk, h]
            out["brier_sum"][a, h] = np.bincount(yi, (p - y) ** 2, minlength=ny)
            pc = np.clip(p, 1e-12, 1 - 1e-12)
            out["logloss_sum"][a, h] = np.bincount(yi, -(y * np.log(pc) + (1 - y) * np.log(1 - pc)), minlength=ny)
            out["p_sum"][a, h] = np.bincount(yi, p, minlength=ny)
            out["auc_pairs"][a, h] = auc_pairs(p, y, yi, ny)
    out["beta"] = np.array([m.coef_[0][12:].reshape(3, n) if not isinstance(m, float) else np.full((3, n), np.nan)
                            for m in fits["full"].models_])
    out["constant"] = np.array([[isinstance(mm, float) for mm in fits[m].models_] for m in MODELS])
    return out


def nextday_block(Hb, mon, TR, TE, yr):
    return [nextday_cell(Hb[:, k, :], mon, TR, TE, yr) for k in range(Hb.shape[1])]


def year_weights(nboot, years, seed=0):
    """(nboot, years) multiplicity of each year in each resample, drawn exactly as hb.block_bootstrap_ci draws them."""
    rng = np.random.default_rng(seed); ug = np.unique(years)
    return np.array([np.bincount(np.searchsorted(ug, rng.choice(ug, len(ug), replace=True)), minlength=len(ug))
                     for _ in range(nboot)], float)


# --- tier C: odds ratios with year-block intervals, surprise, triples
def or_picks(nboot, train_years, seed=2):
    """(nboot, years) training years drawn with replacement, exactly as 1_station_checks, block 06.2 draws them (seed 2)."""
    rng = np.random.default_rng(seed); ytr = np.unique(train_years)
    return np.array([rng.choice(ytr, len(ytr), replace=True) for _ in range(nboot)])


def or_cell(Xc, mon, TR, TE, yr, picks):
    """One location: adjusted odds ratios i today -> j tomorrow (hb.odds_ratio_matrix: month + today's hazards, C = 1e4)
    on the training years, on the test years and on the two halves of the training years; and the 95 % year-block
    interval of the training ORs, refitting every target on each resample of training years (as 1_station_checks, block 05)."""
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(Xc, float); n = X.shape[1]
    out = {"OR": hb.odds_ratio_matrix(X, mon, TR), "OR_test": hb.odds_ratio_matrix(X, mon, TE),
           "OR_h1": hb.odds_ratio_matrix(X, mon, TR & (yr <= 1995)), "OR_h2": hb.odds_ratio_matrix(X, mon, TR & (yr > 1995))}
    F1d = np.hstack([np.eye(12)[mon - 1], X]); Yn = np.roll(X, -1, axis=0)
    okr = TR & np.roll(TR, -1); okr[-1] = False
    rows_y = {y: np.where(okr & (yr == y))[0] for y in np.unique(yr[TR])}
    B = np.full((len(picks), n, n), np.nan)
    for r, pick in enumerate(picks):
        rows_ = np.concatenate([rows_y[y] for y in pick])
        for t in range(n):
            y_ = Yn[rows_, t]
            if np.unique(y_).size < 2:
                continue                                  # target absent (or always present) in this resample
            lr = LogisticRegression(C=1e4, max_iter=10000, tol=1e-8).fit(F1d[rows_], y_)
            B[r, :, t] = np.exp(lr.coef_[0, 12:])
    out["OR_lo"], out["OR_hi"] = np.nanpercentile(B, [2.5, 97.5], axis=0)
    out["n_boot_ok"] = np.isfinite(B).sum(0)
    return out


OR_KEYS = ["OR", "OR_test", "OR_h1", "OR_h2", "OR_lo", "OR_hi", "n_boot_ok"]


def or_block_cached(path, Hb, mon, TR, TE, yr, picks):
    """Run or_cell on a block of cells and write it to `path` (.npz); a block already on disk is not recomputed, so an
    interrupted run resumes where it stopped. One thread per process (the processes already use every core)."""
    import warnings
    from threadpoolctl import threadpool_limits
    if os.path.exists(path):
        return path
    warnings.filterwarnings("ignore")
    with threadpool_limits(1):
        res = [or_cell(Hb[:, k, :], mon, TR, TE, yr, picks) for k in range(Hb.shape[1])]
    np.savez(path + ".part.npz", **{k: np.array([r[k] for r in res]) for k in OR_KEYS})
    os.replace(path + ".part.npz", path)                  # complete files only
    return path


def surprise_cell(Xc, train_basket, yr, perms):
    """One location: the surprise (block 05.3) of every 5-day basket with >= 3 hazards (NaN otherwise), from the recommender
    fitted on the training baskets; and the mean surprise of baskets cut from year-shuffle surrogates (same years
    for every cell; seed 1 and 30 surrogates as 1_station_checks, block 05)."""
    X = np.asarray(Xc, float); n = X.shape[1]
    B5 = X[:len(X) // 5 * 5].reshape(-1, 5, n).max(1)
    rec = hb.BasketRecommender().fit(B5[train_basket])
    real = np.array([rec.surprise(b) for b in B5])
    null = []
    for pk in perms:
        Xs = surrogate(X[:, None, :], pk, yr)[:, 0, :]
        s_ = np.array([rec.surprise(b) for b in Xs.reshape(-1, 5, n).max(1)]); null.append(s_[np.isfinite(s_)])
    null = np.concatenate(null)
    q90 = np.nanquantile(real[train_basket], .9) if np.isfinite(real[train_basket]).any() else np.nan
    return real, np.array([null.mean() if len(null) else np.nan, (null > np.nanquantile(real, .9)).mean() if len(null) else np.nan,
                           len(null) / len(perms), q90])


def surprise_block(Hb, train_basket, yr, perms):
    return [surprise_cell(Hb[:, k, :], train_basket, yr, perms) for k in range(Hb.shape[1])]


def pairs_only_expected(T, iters=200):
    """IPF over the last three axes (2 x 2 x 2 tables, any leading dimensions): the table closest to T with the same
    three 2-way margins and no three-way interaction (as 1_station_checks, block 03.4)."""
    F_ = np.broadcast_to(T.sum((-3, -2, -1), keepdims=True) / 8.0, T.shape).copy()
    for _ in range(iters):
        for ax_ in (-1, -2, -3):
            m_obs, m_fit = T.sum(ax_), F_.sum(ax_)
            F_ *= np.expand_dims(np.divide(m_obs, m_fit, out=np.zeros_like(m_fit), where=m_fit > 0), ax_)
    return F_


# --- common look of the maps: the analysis cells on a white background, no frame, ticks or coordinates
MAP_EXTENT = (127.2, 146.0, 25.7, 45.9)             # lon0, lon1, lat0, lat1: the cells with a small margin (not drawn)


def japan_axes(ax, labels=False):
    """common look of the maps: MAP_EXTENT at the aspect of 36 N, white background, no frame, ticks or labels.
    labels=True (one panel of the first map figure of the paper only, as a reference for the others): a light
    graticule every 5 degrees, labelled, under the cells; no frame."""
    ax.set_xlim(*MAP_EXTENT[:2]); ax.set_ylim(*MAP_EXTENT[2:]); ax.set_aspect(1 / np.cos(np.deg2rad(36)))
    ax.set_facecolor("white")
    if labels is not True:
        ax.axis("off")
        return
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([130, 135, 140, 145]); ax.set_yticks([30, 35, 40, 45])
    ax.set_xticklabels([f"{v}°E" for v in (130, 135, 140, 145)]); ax.set_yticklabels([f"{v}°N" for v in (30, 35, 40, 45)])
    ax.tick_params(labelsize=6, length=0, labelcolor="#6e6e73")
    ax.set_axisbelow(True); ax.grid(True, color="#d0d0d0", lw=.5, ls=(0, (3, 3)))

def grid2d(cells, values):
    """Per-cell values -> 2-D array on the ERA5-Land rows and columns (NaN at sea), and its imshow extent."""
    r0, c0 = cells.row.min(), cells.col.min()
    G = np.full((cells.row.max() - r0 + 1, cells.col.max() - c0 + 1), np.nan)
    G[cells.row - r0, cells.col - c0] = values
    d = .1                                                                    # ERA5-Land spacing (degrees)
    ext = [cells.lon.min() - d / 2, cells.lon.max() + d / 2, cells.lat.min() - d / 2, cells.lat.max() + d / 2]
    return G, ext


class Timer:
    def __init__(self, what): self.what = what
    def __enter__(self): self.t = time.time(); return self
    def __exit__(self, *a): print(f"{self.what}: {time.time() - self.t:.0f} s")


# --- single series (station, Tsukuba cell)
def _labels(n_, axis):
    # readable labels for a dimension of length n_: dates for days and 5-day baskets, hazard names, pair names, k
    cal = calendar()[0]
    if n_ == len(cal):
        return pd.Index(cal.strftime("%Y-%m-%d"), name="date")
    if n_ == len(cal) // 5 and axis == 0:
        return pd.Index(cal[::5].strftime("%Y-%m-%d"), name="basket_start")
    if n_ == len(HAZ):
        return pd.Index(HAZ, name="hazard")
    if n_ == len(HAZ) * (len(HAZ) - 1) // 2 and axis == 0:
        iu = np.triu_indices(len(HAZ), 1)
        return pd.Index([f"{HAZ[a]}–{HAZ[b]}" for a, b in zip(*iu)], name="pair")
    if n_ == 6 and axis == 1:
        return pd.Index([f"k{k}" for k in range(1, 7)], name="k")
    return pd.RangeIndex(n_, name="row")


def save_data(step, **arrays):
    # write each array a later notebook needs to output/data/<NN>_<key>.csv, with dates / hazard names as labels
    
    for k, v in arrays.items():
        v = np.asarray(v)
        if v.ndim == 1:
            df = pd.DataFrame({k: v}, index=_labels(len(v), 0))
        else:
            df = pd.DataFrame(v, index=_labels(v.shape[0], 0), columns=_labels(v.shape[1], 1))
        df.to_csv(_path(step, k))                    # floats are written with full precision, so a reload is exact
    print(f"wrote {RES}/:", ", ".join(f"{step[:2]}_{k}.csv" for k in arrays))


def load(step, *keys):
    # read arrays written by an earlier notebook (run that notebook first)
    out = []
    for k in keys:
        path = _path(step, k)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing: run {step}.ipynb first")
        df = pd.read_csv(path, index_col=0, keep_default_na=True)
        out.append(df.iloc[:, 0].values if df.shape[1] == 1 and df.columns[0] == k else df.values)
    return out[0] if len(out) == 1 else out



# --- figure style
GREY, RED, BLUE, ORANGE, GREEN, PURPLE = "#8a8a8a", "#c0392b", "#2c6fbb", "#e08a1e", "#3a9a5b", "#7b4fa0"
HCOL = {"WARMDAY": "#c0392b", "WARMNIGHT": "#e08a1e", "COLDNIGHT": "#2c6fbb", "HEAVYRAIN": "#1f4e79", "WET5": "#4aa3df",
        "DRY30": "#a07040", "HUMID": "#3a9a5b", "DRYAIR": "#b0a030"}
MCOL = {"random": GREY, "popularity": "#555555", "arm": BLUE, "cf": ORANGE,
        "climatology": GREY, "persistence": PURPLE, "full": RED}



def plainlog(ax, axis="x"):
    # log axis with plain tick labels (1, 2, 5, 10 instead of 10^0, 2×10^0, ...)
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a.set_minor_formatter(NullFormatter())


def heat(ax, Mx, title, log=True, fmt="{:.1f}", vmax=None, labels=None):
    # lift-type matrix on a log2 colour scale centred at 1 (red = more often together than by chance)
    labels = labels or (list(range(len(Mx))),) * 2
    V = np.log2(np.clip(Mx, 1e-3, None)) if log else Mx
    lim = vmax or np.nanmax(np.abs(V[np.isfinite(V)]))
    im = ax.imshow(V, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim))
    for a in range(Mx.shape[0]):
        for b in range(Mx.shape[1]):
            if np.isfinite(Mx[a, b]):                                   # white text on dark cells, none on blank cells
                ax.text(b, a, fmt.format(Mx[a, b]), ha="center", va="center", fontsize=5.5,
                        color="white" if abs(V[a, b]) > .6 * lim else "black")
    ax.set_xticks(range(len(labels[1])), labels[1], rotation=60, fontsize=6); ax.set_yticks(range(len(labels[0])), labels[0], fontsize=6)
    ax.set_title(title, fontsize=8)
    return im
