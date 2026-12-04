# HazardBasket v1.0 — User manual

HazardBasket finds and tests relationships among daily weather hazards with the tools of market-basket analysis and
recommender systems: hazards are items, a day or a short window is a basket, and a grid cell is a customer. Every
pattern is judged against explicit references, a year-shuffle null that keeps each hazard's season and persistence,
and climatology and persistence forecasts in unseen years. The method and its application to Japan are described in
the GMD paper (see `CITATION.cff`); this manual explains how to use the package.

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

To run the notebooks of `examples/` and `paper/`, register the environment as a Jupyter kernel:

```bash
.venv/bin/python -m ipykernel install --user --name hazardbasket
```

## 2 Quick start (no download needed)

`examples/quickstart.py` runs the whole workflow on a synthetic climate whose links are known, in about 10 s:

```bash
python examples/quickstart.py
```

Four hazards H1–H4 occur on about 10 % of the days, come in spells (day-to-day persistence) and share one seasonal
cycle, so that even unrelated hazards meet more often than independence predicts. Two links are planted: H2 is switched
on with H1 on the same day, and H4 on the day after H3. Forty years are simulated; 1981–2010 are the training years and
2011–2020 the test years. The script prints:

```
Same-day pairs (q < 0.05: coupled beyond season and persistence)
hazard with  lift     q
    H1   H2 3.101 0.015
    H3   H4 2.304 0.015
    H2   H4 1.252 0.854
    H2   H3 1.237 0.854
    H1   H4 1.222 0.854
    H1   H3 1.039 0.985

Lagged lift, H3 -> H4: 2.54   H4 -> H3: 1.61
Adjusted odds ratio, H3 -> H4: 4.04   H1 -> H4: 1.16

Next-day AUC in the test years
    climatology  persistence   full
H1        0.676        0.866  0.860
H2        0.669        0.839  0.847
H3        0.609        0.835  0.828
H4        0.653        0.824  0.870

Baskets with at least three hazards: 356 ; the most surprising:
  1981-03-02 0.74 H1+H3+H4
  1984-09-18 0.74 H1+H3+H4
  1985-07-10 0.74 H1+H3+H4
```

How to read it:

- **Same-day pairs.** Every pair has a lift above 1, because the hazards share a season, but only the two linked pairs
  pass the year-shuffle reference (q < 0.05). H3 and H4 also share days, since H4 follows H3 and both persist.
- **Order.** The lagged lift of H3 → H4 is larger than that of H4 → H3, and the adjusted odds ratio of H3 → H4 (4.04)
  is far above that of an unrelated pair (H1 → H4, 1.16).
- **Anticipation.** The full next-day model gains over persistence only for the hazards that receive a link (H2, H4);
  for the others it adds nothing or slightly less.
- **Unusual baskets.** The most surprising baskets join hazards that are rarely together in the training years.

The results depend on the random seed, but the conclusions do not.

## 3 The workflow, step by step

The package follows the steps of the paper (Sects. 3 and 5); each step is one module (Table A2 of the paper). All
public functions are also available at the top level (`import hazardbasket as hb`).

### 3.1 Read the data (`prepare`, `io_jma`, `io_era5land`)

```python
import hazardbasket as hb
df = hb.load_jma("data/jma_kansho/47646.csv").loc["1981":"2020"]    # a JMA daily table, 29 February removed
```

`load_jma` reads a station table with the columns `pr, pr1h, tmean, tmax, tmin, rh, rhmin, ws, wsmax, gust, sun`
(the format written by `io_jma`). For grids, `load_era5land(paths)` reads the files written by `io_era5land` and returns
the time index, a dictionary of (time, cell) arrays (`precip, tmax, tmin, rh, rhmin`), the latitudes and longitudes of
the land cells and the land mask. Downloads: see the top-level README (section *Data*).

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
- **A station table.** Give a DataFrame with the columns of Sect. 3.1 to `build_items`; missing columns can be filled
  with NaN, and the hazards built from them are then never on.
- **A grid.** Give `build_grid_items` a dictionary of (time, cell) arrays with at least `precip`, `tmax` and `tmin`
  (`rh`, `rhmin` add HUMID and DRYAIR). Per-cell statistics: `lift_per_cell`, `windows_grid`; the notebooks in
  `paper/` (`common.py`) show how to run the year-shuffle reference and the models on many cells at once.

The year-shuffle reference needs several complete years (the paper uses 30) and treats years as exchangeable: trends
and interannual modes can inflate lift (Sect. 7 of the paper).

## 6 Reproducing the paper

`paper/` holds five notebooks that produce every number, table and figure of the paper; `paper/README.md` gives the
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

Most functions have a docstring (`help(hb.pair_table)`). The notebooks in `examples/` work through every step on real
data, one notebook per step, next to values computed by hand.
