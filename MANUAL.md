# HazardBasket v1.0 — User manual

HazardBasket finds and tests relationships among daily weather hazards with the tools of market-basket analysis and
recommender systems: hazards are items, a day or a short window is a basket, and a grid cell is a customer. Every
pattern is judged against explicit references, a year-shuffle null that keeps each hazard's season and persistence,
and climatology and persistence forecasts in unseen years. The method and its application to Japan are described in
the GMD paper (see `CITATION.cff`); this manual explains how to use the package.

**Using your own data?** The hazards are computed automatically from a daily table, so the one thing to get right is
that table: Sect. 3.1 lists its five conditions and shows how to bring any station file into that form.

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
.venv/bin/pip install -e ".[test]"            # the package and pytest
.venv/bin/pip install -e ".[paper]"           # also xarray, netCDF4 and Jupyter, for grids and the notebooks
.venv/bin/python -m pytest                    # unit tests, a few seconds, no data needed
```

To run the notebooks of `tests/` and `paper/`, register the environment as a Jupyter kernel:

```bash
.venv/bin/python -m ipykernel install --user --name hazardbasket
```

## 2 Quick start: one station from start to end

`tests/end_to_end_tsukuba.ipynb` runs every step of the workflow on the JMA station Tsukuba (Tateno), 1991–2020, and
draws a figure at each step: hazards, baskets, lift and lagged lift, the year-shuffle test, the hazard network, the
ranking of the next hazards and surprise, the next-day model and the evaluation in the test years (2011–2020). The
data come with the repository (`tests/sample/`), so nothing has to be downloaded. It runs in about 10 s:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace tests/end_to_end_tsukuba.ipynb   # or open it in Jupyter
```

Each step has a compute cell, which reads the files of the earlier steps and writes its own tables to
`tests/output/`, and a plot cell, which reads those tables and saves its figure to `tests/output/figures/`. The last
cell checks that every step gives possible values; `pytest` runs the same notebook (`tests/test_end_to_end.py`). The
sensitivity to user choices (Sect. 4) is not run there. To run it on your own station, replace the file of step 1 and
bring it to the form of Sect. 3.1. The figure at the top of the README is a fixed copy (`assets/`), so running the
notebook on other data does not change it.

## 3 The workflow, step by step

The package follows the steps of the paper (Sects. 3 and 5); each step is one module (Table A2 of the paper). All
public functions are also available at the top level (`import hazardbasket as hb`).

### 3.1 The input table: read this first (`prepare`, `io_jma`, `io_era5land`)

Everything starts from one table, and the hazards are computed from it automatically: give `build_items` a table in
the form below and it returns the ten 0/1 hazards, with thresholds taken from the data themselves. The table must
satisfy five conditions.

| # | Condition | Why | If it is not met |
|---|---|---|---|
| 1 | A pandas DataFrame, **one row per day, indexed by date** (`DatetimeIndex`) | thresholds are per calendar day | `TypeError` |
| 2 | **29 February removed** (every year has 365 days) | calendar days and the year shuffle need equal years | `ValueError` with the line that drops it |
| 3 | **The eight columns below, with these names** | `build_items` finds the variables by name | `ValueError` naming the missing columns |
| 4 | **Precipitation in mm** | a wet day is `pr >= 1` (HEAVYRAIN, INTENSE1H) | no error: wrong hazards. Other variables use percentiles, so their units do not matter |
| 5 | **The base years of the thresholds inside the data** (`Thresholds(base=...)`, default 1981–2010) | the percentiles come from these years | `ValueError` if none is in the data; a warning if only some are |

| Column | Variable | Hazards built from it |
|---|---|---|
| `pr` | daily precipitation (mm) | HEAVYRAIN, DRY30 |
| `pr1h` | maximum hourly precipitation (mm) | INTENSE1H |
| `tmax` | daily maximum temperature | WARMDAY |
| `tmin` | daily minimum temperature | WARMNIGHT, COLDNIGHT |
| `rh` | daily mean relative humidity (%) | HUMID |
| `rhmin` | daily minimum relative humidity (%) | DRYAIR |
| `gust` | maximum gust | GUST |
| `sun` | sunshine duration | LOWSUN |

A variable you do not have can be a **column of NaN**: its hazard is then never on and the others are unaffected.
Missing days (NaN) count as days without the hazard. About 30 complete years are advisable: the percentiles and the
year-shuffle reference both rest on the years.

**JMA tables.** `load_jma` reads a table written by `io_jma` (columns `pr, pr1h, tmean, tmax, tmin, rh, rhmin, ws,
wsmax, gust, sun`), drops 29 February and turns the JMA '--' (phenomenon absent, e.g. no rain) into 0:

```python
import hazardbasket as hb
df = hb.load_jma("data/jma_kansho/47646.csv").loc["1981":"2020"]
```

**Any other station table.** Read it with pandas, rename the columns, drop 29 February:

```python
import numpy as np, pandas as pd
df = pd.read_csv("my_station.csv", index_col="date", parse_dates=True)
df = df.rename(columns={"Precip_mm": "pr", "Tmax_C": "tmax", "Tmin_C": "tmin", "RH_mean": "rh", "RH_min": "rhmin"})
for c in ("pr1h", "gust", "sun"):                    # not observed at this station
    df[c] = np.nan
df = df[~((df.index.month == 2) & (df.index.day == 29))]
items = hb.build_items(df, hb.Thresholds(base=(1991, 2020)))     # base years inside the data
```

`tests/end_to_end_tsukuba.ipynb` (step 1) starts from such a table. For grids, `load_era5land(paths)` reads the files
written by `io_era5land` and returns the time index, a dictionary of (time, cell) arrays (`precip, tmax, tmin, rh,
rhmin`), the latitudes and longitudes of the land cells and the land mask; `build_grid_items` needs at least
`precip`, `tmax` and `tmin`, and checks the base years in the same way. Downloads: see the top-level README (*Data*).

### 3.2 Define hazards (`hazards`)

A hazard is a 0/1 series. Temperature and humidity hazards use calendar-day percentiles: the threshold of a calendar day
is a percentile of the values within ±`window` days of that date over the base years, so that a hazard is about equally
likely in every month (Eq. 1 of the paper).

```python
th = hb.Thresholds(upper=90, rain=95, base=(1981, 2010), window=15)
items = hb.build_items(df, th)          # day × hazard 0/1 DataFrame
```

For a station, `build_items` returns ten hazards (`hb.ORDER`): WARMDAY, WARMNIGHT, DRYAIR, DRY30, COLDNIGHT, GUST,
HEAVYRAIN, INTENSE1H, HUMID, LOWSUN. For a grid, `build_grid_items(t, arrs, base_years=(1981, 2010))` returns a
(time, cell, hazard) array with the hazards of `hb.available_items(arrs)`: WARMDAY, WARMNIGHT, COLDNIGHT, HEAVYRAIN,
WET5, DRY30, and HUMID, DRYAIR when humidity is given. The definitions are listed in Table 3 of the paper. Lower-level
functions (`seasonal_threshold`, `rolling_sum`) build other hazards.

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
OR = hb.odds_ratio_matrix(items.values.astype(float), months, train_mask)   # adjusted odds ratios (Eq. 14)
```

`OR[i, j]` is the multiplicative change in the odds of hazard j tomorrow when hazard i occurs today, with the month and
the other hazards of the day held fixed. Intervals come from refitting on year-block resamples (Sect. 3.4 of the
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
follow Sects. 3.4–3.5 of the paper. Rules learned from the daily sequence (ARM-lag, Eq. 12) are
`conf = hb.arm_lag_rules(X, train_days, horizon=4)`, where `train_days` are training days whose next four days are
also training days; pass `hb.arm_lag_scorer(X, conf)` to `onset_recall_curves` as `scorers={"arm_lag": ...}`.

### 3.7 Unusual combinations (`anticipation`)

```python
names = list(items.columns)
rec = hb.BasketRecommender().fit(B5[names].values[B5.year.values <= 2010])
surprise = [rec.surprise(b) for b in B5[names].values]   # NaN for baskets with fewer than three hazards
```

The surprise of a basket (Eq. 7) is high when its hazards rarely occur together in the training years. Compare it with
baskets of year-shuffled hazards before calling a basket unusual (Sect. 3.2 of the paper).

## 4 User choices and their defaults

| Choice | Where | Paper | Effect |
|---|---|---|---|
| Training / test years | your masks | 1981–2010 / 2011–2020 | test years are used only to evaluate forecasts |
| Percentile of the hazards | `Thresholds(upper=…)`, `build_grid_items(upper=…)` | 90 (lower tail 10) | rarer hazards: fewer events, wider intervals |
| Heavy rain | `Thresholds(rain=…)` | 95th percentile of wet days (≥ 1 mm) | |
| Calendar window | `Thresholds(window=…)` | ±15 days | |
| Base years of the thresholds | `Thresholds(base=…)`, `base_years=` | 1981–2010 (the default) | set it to the training years, so that the test years do not enter the thresholds |
| Basket | `fixed_windows(width)`, `declustered_events(gap)` | 1 day; 5 days | sets the timescale of a coupling |
| Surrogates of the reference | `nperm` | 500 | smallest p is 1/(nperm + 1) |
| History of the next-day model | `NextDayModel(lags=…)` | 3 days | |
| Penalty | `NextDayModel(C=…)`, `odds_ratio_matrix(C=…)` | 1 for forecasts, 10⁴ for odds ratios | |
| Horizon of the rankings | `onset_recall_curves(horizon=…)` | 4 days | |
| Year-block resamples | `block_bootstrap_ci(nboot=…)` | 1000 (500 for AUC, 200 for odds ratios) | |

Appendix C6 of the paper shows how the results at one cell change with these choices.

## 5 Using your own data

Every analysis function takes plain arrays, so any data set can be used:

- **Your own hazards.** Build a day × hazard 0/1 DataFrame indexed by date (29 February removed, see `hb.doy365`), with
  any definitions (absolute thresholds, impacts, indices). Steps 3.3–3.7 then apply unchanged. The quick start builds
  such a table from synthetic series.
- **A station table.** Bring it to the form of Sect. 3.1 (date index without 29 February, the eight column names,
  precipitation in mm, base years inside the data) and give it to `build_items`; Sect. 3.1 shows how.
- **A grid.** Give `build_grid_items` a dictionary of (time, cell) arrays with at least `precip`, `tmax` and `tmin`
  (`rh`, `rhmin` add HUMID and DRYAIR). Per-cell statistics: `lift_per_cell`, `windows_grid`; the notebooks in
  `paper/` (`common.py`) show how to run the year-shuffle reference and the models on many cells at once.

The year-shuffle reference needs several complete years (the paper uses 30) and treats years as exchangeable: trends
and interannual modes can inflate lift (Sect. 7 of the paper).

## 6 Reproducing the paper

`paper/` holds six notebooks that produce every number, table and figure of the paper (the sixth lists the numbers); `paper/README.md` gives the
order, the run times (about 2 h on eight cores, plus about 3 h for the odds-ratio intervals) and which notebook makes
which result. Inputs are downloaded as described in the top-level README; results are written to `paper/results/` and
figures to `paper/figures/`. Each notebook stops if a value differs from an independent calculation.

## 7 Function reference

| Module | Function | Purpose |
|---|---|---|
| `prepare` | `load_jma`, `load_era5land`, `load_cpc` | read a station table or a grid |
| | `rel_humidity`, `doy365` | relative humidity (Magnus); calendar day without 29 February |
| `io_jma` | `fetch_station`, `fetch_kansho`, `list_kansho` | download JMA daily tables |
| `io_era5land` | `fetch`, `fetch_3h`, `merge` | download ERA5-Land from the Copernicus Climate Data Store |
| `hazards` | `Thresholds`, `build_items` | station hazards |
| | `build_grid_items`, `available_items` | grid hazards |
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
