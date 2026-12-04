# HazardBasket v1.0

[![tests](https://github.com/AtmosSciTools/HazardBasket/actions/workflows/tests.yml/badge.svg)](https://github.com/AtmosSciTools/HazardBasket/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AtmosSciTools/HazardBasket/blob/main/tests/end_to_end_tsukuba.ipynb)

Market-basket and recommender-system tools for discovering and testing compound and cascading weather hazards:
daily hazards are items, days or short windows are baskets. Every pattern is judged against an explicit reference: a
year-shuffle null that keeps each hazard's season and persistence, and climatology and persistence forecasts in
unseen years. This repository holds the package, its tests and the notebooks that reproduce the GMD paper (a *Model
description paper*).

![Hazard networks at Tsukuba](assets/tsukuba_networks.png)

*Hazards at Tsukuba, Japan (1991–2010) that occur together on the same day (a, compound) or follow one another within
three days (b, cascade) more often than a year-shuffle reference allows; red arrows: the order is significant.*

## Try it

[`tests/end_to_end_tsukuba.ipynb`](tests/end_to_end_tsukuba.ipynb) runs the whole workflow on one station (Tsukuba,
sample data included) with a figure at each step: hazards, baskets, lift, the year-shuffle test, the hazard networks
above, the ranking of the next hazards, unusual combinations, the next-day model and its evaluation. Read it on
GitHub, run it in the browser with the Colab button (about 10 s), or locally. `pytest` runs the same notebook.

## Install and quick use

The user manual is `MANUAL.md`.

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
odds ratios, surprise), `evaluate` (recall@k, AUC, year-block resampling); data readers `io_era5land`, `io_jma`.

## Layout

```
hazardbasket/ (this repository)
  hazardbasket/      the package (v1.0.0)
  tests/             unit tests (pytest) and end_to_end_tsukuba.ipynb, the whole workflow on one station (data in tests/sample/)
  assets/            the figure of this README (made by tests/end_to_end_tsukuba.ipynb)
  .github/workflows/ tests.yml: pytest on every push (the badge above)
  paper/             the notebooks that reproduce the paper (paper/README.md: order, run times, what makes what)
    results/         their results          figures/   the figures of the paper (Fig01.png ... FigC09.png)
  data/              inputs (not distributed): ERA5-Land (python -m hazardbasket.io_era5land), JMA station tables
```

## Data

Neither input is redistributed; both are downloaded into `data/` (from the repository root):

```bash
# ERA5-Land over Japan, 1981-2020 (Copernicus Climate Change Service, https://doi.org/10.24381/cds.e2161bac);
# needs a CDS account and ~/.cdsapirc
python -m hazardbasket.io_era5land 1981 2020 pr ssrd      # -> data/era5land/era5land_japan_{pr,ssrd}_1981-2020.nc
python -m hazardbasket.io_era5land t3h 1981 2020          # -> tmax3h, tmin3h, tmean3h, d2m3h
# JMA daily table of Tateno (Tsukuba, 47646), https://www.data.jma.go.jp/stats/etrn/ (JMA terms of use, with attribution)
mkdir -p data/jma_kansho
python -m hazardbasket.io_jma 40:47646 1981 2020 --out data/jma_kansho/47646.csv
```

The notebooks of `paper/` read these files.

## Licence

MIT (see LICENSE).
