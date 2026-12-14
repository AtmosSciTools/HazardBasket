# HazardBasket v1.0 — User manual

HazardBasket finds and tests relationships among daily weather hazards with the tools of market-basket analysis and
recommender systems: hazards are items, a day or a short window is a basket, and a grid cell is a customer. Every
pattern is judged against explicit references, a year-shuffle null that keeps each hazard's season and persistence,
and climatology and persistence forecasts in unseen years. The method and its application to Japan are described in
a paper in review; this manual explains how to use the package.

*Quang-Van Doan, [Atmospheric Informatics Laboratory](https://atmospheric-informatics.github.io/), [Center for Computational Sciences (CCS)](https://www.ccs.tsukuba.ac.jp/eng/),
University of Tsukuba, Japan.*

**Using your own data?** The hazards are computed automatically from a daily table, so the one thing to get right is
that table: read it with pandas (station) or xarray (grid); Sect. 3.1 lists the three conditions and the variable names.

Contents

1. Installation
2. Quick start (no download needed)
3. The workflow, step by step
4. User choices and their defaults
5. Using your own data
6. Reproducing the paper
7. Function reference

---

## 1 Installation

HazardBasket is a pure-Python package (Python ≥ 3.10) built on NumPy, pandas, SciPy and scikit-learn, with xarray for
gridded input.

```bash
git clone https://github.com/AtmosSciTools/HazardBasket.git
cd HazardBasket
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"            # the package, pytest and xarray
.venv/bin/pip install -e ".[paper]"           # also xarray, netCDF4 and Jupyter, for grids and the notebooks
.venv/bin/python -m pytest                    # unit tests, a few seconds, no data needed
```

Only the package, without a clone: `pip install git+https://github.com/AtmosSciTools/HazardBasket`. To run the
notebooks of `tests/` and `paper/`, register the environment as a Jupyter kernel:

```bash
.venv/bin/python -m ipykernel install --user --name hazardbasket
```

## 2 Quick start: one station from start to end

`tests/end_to_end_tsukuba.ipynb` runs every step of the workflow on the weather station Tsukuba, Japan, 1991–2020, and
draws a figure at each step: hazards, baskets, lift and lagged lift, the year-shuffle test, the hazard networks, the
ranking of the next hazards and surprise, the next-day model and the evaluation in the test years (2011–2020). The
data come with the repository (`tests/sample/`), so nothing has to be downloaded. It runs in about 10 s:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace tests/end_to_end_tsukuba.ipynb   # or open it in Jupyter
```

Without installing anything, the *Open in Colab* button of the README runs it in the browser.

Each step has a compute cell, which reads the files of the earlier steps and writes its own tables to
`tests/output/`, and a plot cell, which reads those tables and saves its figure to `tests/output/figures/`. The last
cell checks that every step gives possible values; `pytest` runs the same notebook (`tests/test_end_to_end.py`). The
sensitivity to user choices (Sect. 4) is not run there. To run it on your own station, replace the file of step 1 and
bring it to the form of Sect. 3.1. The figure at the top of the README is a fixed copy (`assets/`), so running the
notebook on other data does not change it.

## 3 The workflow, step by step

The package follows the steps of the paper (Sects. 3 and 5); each step is one module (Table A2 of the paper). All
public functions are also available at the top level (`import hazardbasket as hb`).

### 3.1 The input: read with pandas or xarray, then `build_hazards` (`hazards`)

There are two kinds of input, and both are read with the usual tools: a **CSV table of a station**, read with pandas,
and a **NetCDF grid** (time × lat × lon), read with xarray. Either goes as it is to **one function,
`hb.build_hazards`**, which does the standard preparation (29 February dropped, variables found by their names, cells
without data skipped) and computes the hazards automatically, with thresholds taken from the data themselves.

```python
import pandas as pd, xarray as xr
import hazardbasket as hb
th = hb.Thresholds(base=(1991, 2020))                                   # base years inside the data

# a station: one row per day
df = pd.read_csv("tests/sample/tsukuba_daily_1991-2020.csv", index_col="date", parse_dates=True)
items = hb.build_hazards(df, th)              # DataFrame: day × hazard, 0/1

# a grid: one variable per name, dimensions time × lat × lon (one file or several)
ds = xr.open_mfdataset(["pr.nc", "tmax.nc", "tmin.nc"]).rename({"t2m_max": "tmax"})
H = hb.build_hazards(ds, th)                  # DataArray: time × lat × lon × hazard, 0/1 (cells without data: 0)
```

The data must satisfy three conditions.

| # | Condition | If it is not met |
|---|---|---|
| 1 | **Daily values indexed by date**: the DataFrame index (`index_col=..., parse_dates=True`), or the `time` dimension of the Dataset | `TypeError` / `ValueError` |
| 2 | **Precipitation in mm** (a wet day is `pr >= 1`: HEAVYRAIN, INTENSE1H) | no error: wrong hazards. Other variables use percentiles, so their units do not matter |
| 3 | **The base years of the thresholds inside the data** (`Thresholds(base=...)`, default 1981–2010) | `ValueError` if none is in the data; a warning if only some are |

**The names.** Columns (station) or variables (grid) are found by these names; rename yours with `df.rename(columns=…)`
or `ds.rename(…)`. **Any subset will do**: each variable gives its hazards, and a warning names those left out.

| Name | Variable | Hazards built from it |
|---|---|---|
| `tmax` | daily maximum temperature | WARMDAY |
| `tmin` | daily minimum temperature | WARMNIGHT, COLDNIGHT |
| `pr` (or `precip`) | daily precipitation (mm) | HEAVYRAIN, WET5, DRY30 |
| `rh` | daily mean relative humidity (%) | HUMID |
| `rhmin` | daily minimum relative humidity (%) | DRYAIR |
| `sun` (or `rad`) | sunshine duration, or surface solar radiation | LOWSUN |
| `pr1h` | maximum hourly precipitation (mm) | INTENSE1H |
| `gust` | maximum gust | GUST |

With only `pr`, `tmax` and `tmin`, six hazards are made (WARMDAY, WARMNIGHT, COLDNIGHT, HEAVYRAIN, WET5, DRY30), and
every later step runs on them. The variables must be daily: aggregate hourly data first (e.g.
`ds.resample(time="1D").max()` for Tmax). Relative humidity from dew point: `hb.rel_humidity(t, td)`.

For the tests against the year-shuffle reference (Sect. 3.2 of the paper), use **complete calendar years** (1 January to
31 December): `year_shuffle` exchanges whole years and stops on a partial one, so cut the data to whole years first,
e.g. `df.loc["1991":"2020"]`. About 30 years are advisable: the percentiles and the year-shuffle reference both rest
on the years.

**Getting from the grid to the per-cell functions.** `H.stack(cell=("lat", "lon")).transpose("time", "cell",
"hazard").values` is the (time, cell, hazard) array that `lift_per_cell` and `windows_grid` take. A station is a grid
with one cell and gives the same hazards. `build_hazards` also takes a dictionary of (time, cell) arrays with
`time=`, as the paper's notebooks do.

### 3.2 Define hazards (`hazards`)

A hazard is a 0/1 series. Temperature and humidity hazards use calendar-day percentiles: the threshold of a calendar day
is a percentile of the values within ±`window` days of that date over the base years, so that a hazard is about equally
likely in every month (Eq. 1 of the paper).

```python
th = hb.Thresholds(upper=90, rain=95, base=(1991, 2020), window=15)
items = hb.build_hazards(df, th)
```

| Hazard | A day has it when | Threshold |
|---|---|---|
| WARMDAY, WARMNIGHT | Tmax, Tmin above | `upper` percentile of the calendar day |
| COLDNIGHT | Tmin below | 100 − `upper` percentile of the calendar day |
| HEAVYRAIN, INTENSE1H | daily, maximum hourly precipitation at or above | `rain` percentile of wet days (≥ 1 mm) |
| WET5 | 5-day precipitation total above | `rain` percentile of the calendar day |
| DRY30 | `dry_days`-day precipitation total below | 100 − `upper` percentile of the calendar day |
| HUMID / DRYAIR | mean RH above / minimum RH below | `upper` / 100 − `upper` percentile of the calendar day |
| LOWSUN | sunshine (or radiation) below | 100 − `upper` percentile of the calendar day |
| GUST | maximum gust above | `gust` percentile of the calendar day |

`hb.ORDER` lists every hazard in the order of the output, `hb.GROUP` its family (heat, cold, dry, storm). The paper
uses the eight hazards of ERA5-Land (Table 2 of the paper). Lower-level functions (`seasonal_threshold`,
`rolling_sum`) build other hazards.

### 3.3 Build baskets (`baskets`)

```python
B1 = items                                  # 1-day baskets: the daily matrix itself
B5 = hb.fixed_windows(items, 5)             # 5-day baskets (non-overlapping windows)
E = hb.declustered_events(items, gap=1)     # episodes: runs of hazard days, merged across 1 quiet day
```

A hazard is in a basket if it occurs on any of its days. The basket width sets the timescale: same-day and next-day
questions use days, unusual combinations use 5-day baskets (Sect. 6.1 of the paper). The basket tables carry the
columns `year` and `month` besides the hazards.

### 3.4 Which hazards occur together? (`cooccurrence`)

```python
train = items.loc["1981":"2010"]
X = train.values.astype(float)
years = train.index.year.values
pairs = hb.pair_table(X, list(items.columns), years, nperm=500)
```

`pair_table` gives, for every pair, the number of joint days, the lift (the empirical likelihood multiplication
factor), both confidences, the permutation p-value against the year-shuffle reference (`year_shuffle`: whole years
permuted independently for each hazard) and the Benjamini–Hochberg q-value. A pair is coupled when its lift exceeds
its own range under the reference, not when it exceeds 1. `permutation_pvalues(stat_fn, X, years)` applies the same
reference to any statistic, for example the lagged lift.

### 3.5 What follows what? (`cooccurrence`, `anticipation`)

```python
import numpy as np
L3 = hb.lift_matrix(X, hb.lagged(X, 1, 3))           # lagged lift: j on any of the next 3 days after i
months = items.index.month.values
train_mask = items.index.year.values <= 2010
OR = hb.odds_ratio_matrix(items.values.astype(float), months, train_mask)   # adjusted odds ratios (Eq. 11)
```

Whether i tends to come before j, rather than the two simply occurring close together, is tested on the asymmetry
A_ij = lift(i → j) − lift(j → i) against the same year-shuffled surrogates (two-sided, Benjamini–Hochberg over the
unordered pairs; step 5 of `tests/end_to_end_tsukuba.ipynb`, Table C1 of the paper):

```python
lag = lambda Z: hb.lift_matrix(Z, hb.lagged(Z, 1, 3))
obs, p = hb.permutation_pvalues(lambda Z: np.abs(lag(Z) - lag(Z).T), X, years, nperm=500)   # p of |A_ij|
```

`OR[i, j]` is the multiplicative change in the odds of hazard j tomorrow when hazard i occurs today, with the month and
the other hazards of the day held fixed. Intervals come from refitting on year-block resamples (Sect. 3.3 of the
paper; `paper/` shows how).

### 3.6 Does knowing the other hazards help? (`anticipation`, `evaluate`)

```python
Xall = items.values.astype(float)
Y = np.roll(Xall, -1, axis=0)                        # tomorrow
test = ~train_mask & np.roll(~train_mask, -1)
auc = {m: hb.auc_by_hazard(Y, hb.NextDayModel(mode=m).fit(Xall, months, train_mask)
                           .predict_proba(Xall, months), test)
       for m in ("climatology", "persistence", "full")}
```

The three nested models are the month alone, plus the hazard's own last three days (persistence), plus the last three
days of all hazards (full). The gain of the full model over persistence, in years not used for fitting, is the value
of the other hazards for anticipation. `block_bootstrap_ci(values, years)` gives its interval by resampling whole
years. Rankings of the hazards that may newly occur (`BasketRecommender`, `onset_recall_curves`, `onset_baselines`)
follow Sects. 3.4–3.5 of the paper. Rules learned from the daily sequence (ARM-lag, Eq. 9) are
`conf = hb.arm_lag_rules(X, train_days, horizon=4)`, where `train_days` are training days whose next four days are
also training days; pass `hb.arm_lag_scorer(X, conf)` to `onset_recall_curves` as `scorers={"arm_lag": ...}`.

### 3.7 Unusual combinations (`anticipation`)

```python
names = list(items.columns)
rec = hb.BasketRecommender().fit(B5[names].values[B5.year.values <= 2010])
surprise = [rec.surprise(b) for b in B5[names].values]   # NaN for baskets with fewer than three hazards
```

The surprise of a basket (Eq. 12) is high when its hazards rarely occur together in the training years. A basket is
called unusual when its surprise exceeds the 90th percentile of the training scores of all baskets with at least
three hazards (Sect. 3.3 of the paper):

```python
s = np.array(surprise); is_train = (B5.year.values <= 2010)
unusual = (s > np.nanpercentile(s[is_train], 90)) & ~is_train      # unusual baskets in the test years
```

Comparing the scores with those of baskets built from year-shuffled hazards shows that the score reflects how the
hazards are linked, not only how often each occurs (Sect. 6.3.3 and Appendix C6 of the paper).

## 4 User choices and their defaults

| Choice | Where | Paper | Effect |
|---|---|---|---|
| Training / test years | your masks | 1981–2010 / 2011–2020 | test years are used only to evaluate forecasts |
| Percentile of the hazards | `Thresholds(upper=…)` | 90 (lower tail 10) | rarer hazards: fewer events, wider intervals |
| Heavy rain | `Thresholds(rain=…)` | 95th percentile of wet days (≥ 1 mm) | |
| Calendar window | `Thresholds(window=…)` | ±15 days | |
| Base years of the thresholds | `Thresholds(base=…)`, `base_years=` | 1981–2010 (the default) | set it to the training years, so that the test years do not enter the thresholds |
| Basket | `fixed_windows(width)`, `declustered_events(gap)` | 1 day; 5 days | sets the timescale of a coupling |
| Surrogates of the reference | `nperm` | 500 | smallest p is 1/(nperm + 1) |
| History of the next-day model | `NextDayModel(lags=…)` | 3 days | |
| Penalty | `NextDayModel(C=…)`, `odds_ratio_matrix(C=…)` | 1 for forecasts, 10⁴ for odds ratios | |
| Horizon of the rankings | `onset_recall_curves(horizon=…)` | 4 days | |
| Year-block resamples | `block_bootstrap_ci(nboot=…)` | 1000 (500 for AUC, 200 for odds ratios) | |

Appendix C7 of the paper shows how the results at one cell change with these choices.

## 5 Using your own data

Every analysis function takes plain arrays, so any data set can be used:

- **Your own hazards.** Build a day × hazard 0/1 DataFrame indexed by date (29 February removed, see `hb.doy365`), with
  any definitions (absolute thresholds, impacts, indices). Steps 3.3–3.7 then apply unchanged.
- **A station table.** Read it with pandas, rename its columns to the names of Sect. 3.1, give it to `build_hazards`.
- **A grid.** Read it with xarray, rename its variables, give the Dataset to `build_hazards` (Sect. 3.1). Per-cell statistics: `lift_per_cell`, `windows_grid`; the notebooks in
  `paper/` (`common.py`) show how to run the year-shuffle reference and the models on many cells at once.

The year-shuffle reference needs several complete years (the paper uses 30) and treats years as exchangeable: trends
and interannual modes can inflate lift (Sect. 7 of the paper).

### Messages you may meet

| Message | Cause | What to do |
|---|---|---|
| warning `hazards not built: GUST (no 'gust'), ...` | the table lacks a column of Sect. 3.1, or it holds only NaN | nothing, if you do not have that variable; otherwise rename the column |
| `build_hazards: none of the columns (variables) ...` | no column or variable has a name of Sect. 3.1 | `df.rename(columns=…)`, `ds.rename(…)` |
| `build_hazards: index the DataFrame by date` | the CSV was read without a date index | `pd.read_csv(f, index_col="date", parse_dates=True)` |
| `the base years ... of the thresholds are outside the data` | `Thresholds(base=…)` (default 1981–2010) has no year in the data | choose base years inside the data |
| warning `the data cover 20 of the 30 base years` | the base years lie partly outside the data | the thresholds use the years present; set `base` to silence it |
| `year_shuffle needs complete, equal-length years` | a partial year (or 29 February) in the tested rows | cut the table to whole calendar years |
| a hazard that is never on | its variable is NaN, or its percentile is reached by no day | check the column and its units (precipitation in mm) |

## 6 Reproducing the paper

`paper/` holds six notebooks that produce every number, table and figure of the paper (the sixth lists the numbers),
and `verify_oracles.ipynb`, which checks their results against independent computations;
`paper/README.md` gives the order, the run times (about 2 h on eight cores, plus about 3 h for the odds-ratio
intervals) and which notebook makes which result. Results are written to `paper/results/` and figures to
`paper/figures/`. Each notebook stops if a value differs from an independent calculation.

The paper's inputs, ERA5-Land over Japan and JMA station tables, are downloaded and read by scripts in `tools/`,
outside the package. The commands, the CDS account, the `cdsapi` package and the one-time acceptance of the ERA5-Land
licence are given in the top-level README (*Data of the paper*) and in `paper/README.md` (*Input data*); other data are read with pandas or xarray
(Sect. 3.1).

| Script | Functions | Purpose |
|---|---|---|
| `tools/io_era5land.py` | `fetch`, `fetch_3h`, `merge` | download ERA5-Land from the Copernicus Climate Data Store |
| `tools/io_jma.py` | `fetch_station`, `fetch_kansho`, `list_kansho` | download JMA daily tables |
| `tools/readers.py` | `load_jma`, `load_cpc` | read the JMA tables ('--' as 0) and the CPC files; the ERA5-Land files are read with xarray in `paper/2_grid.ipynb` |
| `tools/io_cpc.py`, `tools/io_gsod.py`, `tools/jma_store.py` | | other downloaders and a JMA station store (not used by the paper) |

## 7 Function reference

| Module | Function | Purpose |
|---|---|---|
| `prepare` | `rel_humidity`, `doy365` | relative humidity from dew point (Magnus); calendar day without 29 February |
| `hazards` | `build_hazards`, `Thresholds` | the hazards of a station (DataFrame) or a grid (Dataset): the one builder |
| | `available_items`, `STATION_COLUMNS`, `ORDER`, `GROUP` | hazards made from given variables; the columns read |
| | `seasonal_threshold`, `seasonal_threshold_grid`, `rolling_sum` | building blocks of other hazards |
| `baskets` | `fixed_windows`, `declustered_events`, `windows_grid` | baskets from days, for a station or a grid |
| `cooccurrence` | `lift_matrix`, `lagged`, `lift_per_cell` | lift and lagged lift |
| | `year_shuffle`, `permutation_pvalues`, `bh_fdr` | year-shuffle reference, p- and q-values |
| | `pair_table`, `triple_table` | all pairs or triples with their statistics |
| `anticipation` | `NextDayModel`, `design` | next-day logistic model (climatology, persistence, full) |
| | `odds_ratio_matrix` | adjusted odds ratios of next-day links |
| | `BasketRecommender` | popularity and ARM rankings, surprise of a basket |
| `evaluate` | `auc_by_hazard`, `onset_recall_curves`, `onset_baselines`, `arm_lag_rules`, `arm_lag_scorer` | scores in the test years and their references |
| | `block_bootstrap_ci` | intervals from resampled whole years |

Most functions have a docstring (`help(hb.pair_table)`). `tests/end_to_end_tsukuba.ipynb` calls the functions of
every step in order on one station.
