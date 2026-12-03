# HazardBasket v1.0

Market-basket and recommender-system tools for discovering and testing compound and cascading weather hazards:
daily hazards are items, days or short windows are baskets. Every pattern is judged against an explicit reference: a
year-shuffle null that keeps each hazard's season and persistence, and climatology and persistence forecasts in
unseen years. This repository holds the package, its tests, toy examples, and the notebooks that reproduce the GMD paper (a *Model
description paper*).

## Install and quick use

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test,paper]"
.venv/bin/python -m ipykernel install --user --name hazardbasket   # kernel of the notebooks
```

```python
import hazardbasket as hb
df = hb.load_jma("data/jma_kansho/47646.csv")                # a JMA daily table (hazardbasket.io_jma)
items = hb.build_items(df, hb.Thresholds(upper=90))         # 0/1 hazard days
B = hb.fixed_windows(items, 5)                               # 5-day baskets
L = hb.lift_matrix(B[hb.ORDER].values)                       # lift of every pair (the empirical LMF)
```

Modules, in the order of the workflow: `prepare` (read station tables and grids), `hazards` (calendar-day percentile
thresholds, 0/1 hazards for stations and grids), `baskets` (fixed windows, declustered events), `cooccurrence` (lift,
lagged lift, year-shuffle null, permutation p-values, Benjamini–Hochberg), `anticipation` (rankings, next-day model,
odds ratios, surprise), `evaluate` (recall@k, AUC, year-block bootstrap); data readers `io_era5land`, `io_jma`.

## Layout

```
hazardbasket/ (this repository)
  hazardbasket/      the package (v1.0.0)
  tests/             pytest
  paper/             the notebooks that reproduce the paper (paper/README.md: order, run times, what makes what)
    results/         their results          figures/   the figures of the paper (Fig01.png ... FigC09.png)
  data/              inputs (not distributed): ERA5-Land (python -m hazardbasket.io_era5land), JMA station tables
  examples/          one toy notebook per workflow step (the user manual; data from examples/make_toy_data.py)
```

## Data

ERA5-Land (Copernicus Climate Change Service, https://doi.org/10.24381/cds.e2161bac) is downloaded with
`python -m hazardbasket.io_era5land`; the daily data of the JMA station Tateno (47646) are from
https://www.data.jma.go.jp/stats/etrn/ (JMA terms of use, with attribution). Neither is redistributed.

## Licence

MIT (see LICENSE).
