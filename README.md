# HazardBasket v1.0

[![tests](https://github.com/AtmosSciTools/HazardBasket/actions/workflows/tests.yml/badge.svg)](https://github.com/AtmosSciTools/HazardBasket/actions/workflows/tests.yml)
[![docs](https://github.com/AtmosSciTools/HazardBasket/actions/workflows/docs.yml/badge.svg)](https://atmosscitools.github.io/HazardBasket/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AtmosSciTools/HazardBasket/blob/main/tests/end_to_end_tsukuba.ipynb)

Market-basket and recommender-system tools for discovering and testing compound weather hazards and their temporal
associations: daily hazards are items, days or short windows are baskets. Every pattern is judged against an explicit reference: a
year-shuffle null that keeps each hazard's season and persistence, and climatology and persistence forecasts in
unseen years. This repository holds the package, its tests and the notebooks that reproduce every result of the paper
that describes the method (in review).

**Developed by [Quang-Van Doan](https://atmospheric-informatics.github.io/)**, [Atmospheric Informatics Laboratory](https://atmospheric-informatics.github.io/),
[Center for Computational Sciences (CCS)](https://www.ccs.tsukuba.ac.jp/eng/), University of Tsukuba, Japan.

![HazardBasket at a glance](assets/hazardbasket_overview.png)

*The idea in one picture (Fig. 1 of the paper; illustrative sequences, not data). Two climates in which each hazard
occurs on the same number of days, but the hazards are related differently: together on the same day in A, one after
the other in B. HazardBasket finds such relationships (lift, lagged lift), tests them against a year-shuffled reference
that keeps each year's structure but breaks the alignment between hazards, and asks what they add: forecast skill
beyond a benchmark that uses each hazard alone, and how expected or unexpected a combination is.*

## Try it

[`tests/end_to_end_tsukuba.ipynb`](tests/end_to_end_tsukuba.ipynb) runs the whole workflow on one station (Tsukuba,
sample data included) with a figure at each step: hazards, baskets, lift, the year-shuffle test, the hazard networks,
the ranking of the next hazards, unusual combinations, the next-day model and its evaluation. Read it on GitHub, run it
in the browser with the Colab button (about 10 s), or locally. `pytest` runs the same notebook.

## Install and quick use

Python 3.10 or later (tested on 3.10, 3.12 and 3.13). The user manual is [`MANUAL.md`](MANUAL.md); the
documentation website, https://atmosscitools.github.io/HazardBasket/, holds this overview, the manual and the API
reference (every function with an example that runs). It is built from these files by `docs/make_docs.py` on every
push; `python docs/make_docs.py` builds it locally as `docs/index.html`.

```bash
pip install git+https://github.com/AtmosSciTools/HazardBasket           # the package only
```

or, to run the tests and the notebooks, from a clone of this repository:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[test,paper]"
.venv/bin/python -m ipykernel install --user --name hazardbasket   # kernel of the notebooks
```

Read the data with pandas (a station CSV) or xarray (a NetCDF grid) and give them to `hb.build_hazards`, the one
function that turns them into hazards. From the repository root, with the sample data:

```python
import pandas as pd
import hazardbasket as hb
df = pd.read_csv("tests/sample/tsukuba_daily_1991-2020.csv", index_col="date", parse_dates=True)
items = hb.build_hazards(df, hb.Thresholds(base=(1991, 2020)))  # 0/1 days of eleven hazards
B = hb.fixed_windows(items, 5)                                   # 5-day baskets
names = list(items.columns)
L = hb.lift_matrix(B[names].values)                              # lift of every pair (the empirical LMF)
pairs = hb.pair_table(items.values, names, items.index.year.values, nperm=200)   # tested against shuffled years
```

A grid works the same way: `H = hb.build_hazards(xr.open_mfdataset(files), th)` gives a (time, lat, lon, hazard)
array.

**Your own data.** The columns (or variables) are found by name: any of `tmax, tmin, pr, rh, rhmin, sun, pr1h, gust`
(precipitation in mm; three of them, `pr, tmax, tmin`, already give six hazards), with base years for the
thresholds inside the data. [`MANUAL.md`](MANUAL.md), Sect. 3.1, lists the conditions and the hazard of each
variable. Hazards defined in another way enter directly as a day × hazard 0/1 table.

Modules, in the order of the workflow: `hazards` (`build_hazards`: calendar-day percentile thresholds, 0/1 hazards
for stations and grids), `baskets` (fixed windows, declustered events), `cooccurrence` (lift, lagged lift,
year-shuffle null, permutation p-values, Benjamini–Hochberg), `anticipation` (rankings, next-day model, odds ratios,
surprise), `evaluate` (recall@k, AUC, year-block resampling). The downloaders and readers of the paper's inputs are
not part of the package; they are in `tools/`.

## Layout

```
hazardbasket/ (this repository)
  hazardbasket/      the package (v1.0.0)
  tests/             unit tests (pytest) and end_to_end_tsukuba.ipynb, the whole workflow on one station (data in tests/sample/)
  CHANGELOG.md       what changed in each version
  docs/              make_docs.py: builds the documentation website (overview, manual, API reference)
  assets/            the figure of this README (a copy of paper/figures/Fig01.png)
  .github/workflows/ tests.yml: pytest on every push; docs.yml: the documentation website (badges above)
  tools/             downloaders and readers of the paper's inputs (ERA5-Land, JMA); not part of the package
  paper/             the notebooks that reproduce the paper (paper/README.md: order, run times, what makes what)
    results/         their results          figures/   the figures of the paper (Fig01.png ... FigC11.png)
  data/              the paper's inputs (not distributed; see Data of the paper)
```

## Data of the paper

Needed only to reproduce the paper; your own data are read with pandas or xarray (*Install and quick use*).

**Intermediate results.** The results written by the notebooks of `paper/` (hazards per cell and day, statistics,
model outputs; about 150 MB) are available as the zip file `HazardBasket-1.0.0-paper-results.zip` of the release
[v1.0.0](https://github.com/AtmosSciTools/HazardBasket/releases/tag/v1.0.0). Unzipped into `paper/`, they let `5_figures.ipynb` and `6_paper_numbers.ipynb` reproduce every figure and
number of the paper without downloading any data.

**Input data.** Neither input of the paper is redistributed; both are downloaded into `data/` (from the repository
root):

```bash
# ERA5-Land over Japan, 1981-2020 (Copernicus Climate Change Service, https://doi.org/10.24381/cds.e2161bac);
# needs a CDS account, ~/.cdsapirc, the cdsapi package (pip install cdsapi) and the ERA5-Land licence accepted once
# on the dataset page of the Climate Data Store (tab "Download", "Terms of use")
python tools/io_era5land.py 1981 2020 pr ssrd            # -> data/era5land/era5land_japan_{pr,ssrd}_1981-2020.nc
python tools/io_era5land.py t3h 1981 2020                # -> tmax3h, tmin3h, tmean3h, d2m3h
# JMA daily table of Tateno (Tsukuba, 47646), https://www.data.jma.go.jp/stats/etrn/ (JMA terms of use, with attribution)
mkdir -p data/jma_kansho
python tools/io_jma.py 40:47646 1981 2020 --out data/jma_kansho/47646.csv
python tools/io_jma.py stations                          # -> data/jma_kansho/stations.csv (station coordinates)
```

The notebooks of `paper/` read the ERA5-Land files with xarray, as any NetCDF data (`paper/2_grid.ipynb`), and the JMA
table with `tools/readers.py`.

## How to cite

If you use HazardBasket, please cite the software version you used:

- Doan, Q.-V.: HazardBasket: a framework for relational climate diagnostics (v1.0.0), Zenodo [code],
  https://doi.org/10.5281/zenodo.25218914, 2026.

A paper that describes the method is in review; its reference will be added here. `CITATION.cff` holds the same
information (GitHub: *Cite this repository*).

## Author

**Quang-Van Doan**, [Atmospheric Informatics Laboratory](https://atmospheric-informatics.github.io/), [Center for Computational Sciences
(CCS)](https://www.ccs.tsukuba.ac.jp/eng/), University of Tsukuba, Japan. The laboratory explores atmospheric science with AI, data mining and
numerical modelling; its other tools are at [github.com/AtmosSciTools](https://github.com/AtmosSciTools).

## Questions and bug reports

Please open an issue at https://github.com/AtmosSciTools/HazardBasket/issues.

## Licence

MIT (see LICENSE).
