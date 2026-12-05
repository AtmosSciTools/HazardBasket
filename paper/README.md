# Reproducing the paper

These notebooks produce every number, table and figure of the paper "HazardBasket v1.0" and its appendices, and
nothing else. Each notebook is a sequence of blocks; a block computes one step and writes its results to `results/`
(`results/station/`, `results/grid/`, `results/tsukuba/`, `results/synthetic/`). Only the figures of the paper are
drawn; `figures/` holds them as Fig01.png ... Fig11.png and FigC01.png ... FigC09.png. The appendix files keep an
earlier numbering: FigC05–FigC09.png are Figs. C3–C7 of the paper, and FigA01, FigC03 and FigC04.png are no longer
in it.

Run from this folder, in this order (`./run_all.sh` does it):

| # | Notebook | What it computes | Run time (Apple M1, 8 cores) |
|---|---|---|---|
| 1 | `1_station_checks.ipynb` | every formula by hand at the JMA station Tateno, against the package (Sect. 4); the reference for the grid code | ~2 min |
| 2 | `2_grid.ipynb` | the hazards at the 3769 land cells of Japan and every statistic of the paper at every cell (Sects. 5, 6.2–6.5, Appendices B, C) | ~1.5 h, plus ~3 h for the odds-ratio intervals unless `results/grid/cache/08_or/` is present |
| 3 | `3_tsukuba.ipynb` | the worked example, the Tsukuba cell (Sect. 6, Tables 3, C1–C3), and the sensitivity to the user choices (Appendix C6) | ~15 min |
| 4 | `4_synthetic.ipynb` | the synthetic verification (Sect. 4) and the run times (Table A3) | ~23 min |
| 5 | `5_figures.ipynb` | the maps drawn from saved results, Fig. 1, and the collection of all figures in `figures/` | ~2 min |
| 6 | `6_paper_numbers.ipynb` | every number quoted in the paper, read from the files in `results/`, with its place in the paper and its source file (`results/paper_numbers.csv`) | < 1 min |

`common.py` holds the study design (years, thresholds, surrogates, horizon), the reading and writing of `results/`,
the functions that run the package on many grid cells at once, and the map style. `fig01/` draws Fig. 1. Inputs are
read from `../data/` (not distributed; see *Input data* below).

## Input data: download and preparation

The inputs go to `data/` at the repository root (`../data/` from here); none is distributed with the repository.

**1. Download** (from the repository root; the scripts are in `tools/`, outside the package):

| File in `data/` | Content | Command |
|---|---|---|
| `era5land/era5land_japan_pr_1981-2020.nc` | ERA5-Land daily precipitation (mm), the 00 UTC accumulation assigned to the previous UTC day (09–09 JST) | `python tools/io_era5land.py 1981 2020 pr ssrd` |
| `era5land/era5land_japan_{tmax3h,tmin3h,tmean3h,d2m3h}_1981-2020.nc` | daily maximum, minimum and mean 2 m temperature and mean dew point (°C) of the eight 3-hourly values of each JST day | `python tools/io_era5land.py t3h 1981 2020` |
| `jma_kansho/47646.csv` | JMA daily table of Tateno (Tsukuba) | `python tools/io_jma.py 40:47646 1981 2020 --out data/jma_kansho/47646.csv` |
| `jma_kansho/stations.csv` | JMA staffed stations with their coordinates | `python tools/io_jma.py stations` |

ERA5-Land (Copernicus Climate Change Service, https://doi.org/10.24381/cds.e2161bac) covers 24–46° N, 127–146° E
at 0.1°; the download needs a CDS account and `~/.cdsapirc`. The solar radiation (`ssrd`) fetched by the first
command is not used by the paper. JMA data are from https://www.data.jma.go.jp/stats/etrn/ (JMA terms of use, with
attribution).

**2. Preparation**, done by the notebooks, so that the files above are the only inputs:

- *ERA5-Land* (`2_grid`, section 01; the Tsukuba cell in `3_tsukuba`): the files are read with xarray. Land cells
  are the cells with data (the sea is missing in ERA5-Land); `japan_cells` in `common.py` removes the cells of the
  Asian mainland, north of 45.6° N, and east of 145.35° E and north of 43.55° N; cells with 5 % or more of their
  days missing in a variable are dropped. Relative humidity is computed with `hb.rel_humidity` (Magnus formula):
  `rh` from the daily mean temperature and dew point, `rhmin` from the daily maximum temperature and the mean dew
  point. The Dataset then goes to `hb.build_hazards`, which drops 29 February and builds the hazards with thresholds
  from 1981–2010.
- *JMA* (`1_station_checks`): `tools/readers.py` (`load_jma`) drops 29 February and reads the JMA mark '--'
  (phenomenon absent, e.g. no rain) as 0 for precipitation and sunshine on days when the station reports other
  variables, in the years in which that variable is observed. The hazards are then built by hand from the formulas of the paper and by the package, and compared.

## Where each result comes from

| Paper item | Notebook, section |
|---|---|
| Fig. 1 | 5, Fig. 1 (`fig01/fig01_framework.py`) |
| Fig. 2, Sect. 4; Table A3 | 4 |
| Sect. 4, code checks | 1 (and the check cells of 2) |
| Sect. 4, station against cell | 2, section 10 |
| Figs. 3–5, Sect. 6.1; Fig. C6 | 3, section 09 |
| Sects. 6.2–6.3 at Tsukuba; Tables C1, C2 | 3, sections 03, 04, 06 |
| Fig. 6, Fig. 10 | 2 (sections 02, 03, 05, 10), drawn in 5 (section 17) |
| Fig. 7, Figs. C3, C4 | 2 (sections 08, 09), drawn in 5 (section 15) |
| Fig. 8, Fig. C2, Table B1 | 2 (sections 03, 08), computed and drawn in 5 (section 16) |
| Fig. 9, Sect. 6.4 at Tsukuba | 3, sections 05, 06, 07, 10 |
| Fig. 11, Sect. 6.5 | 2, sections 09, 11 |
| Sect. 6.4, hazard frequencies across Japan | 2, section 01 |
| Fig. C1 | 2 (section 03), drawn in 5 (section 13) |
| Fig. C5, Table C3, Appendix C6 | 3, section 08 |
| Fig. C7 | 2, section 12 |

Sections are numbered in the order they run, and their number is the prefix of the files they write (`results/grid/08_*`
comes from section 08). The grid steps continue from `2_grid` (01–12) into `5_figures` (13–17). Inside
`1_station_checks` and `3_tsukuba`, blocks are numbered section.block (e.g. 03.2); a markdown cell above each block
gives the equation of the paper it computes and its assumptions.

## Rules kept by every notebook

- Discovery and every descriptive statistic use the training years 1981–2010; the test decade 2011–2020 is used only
  to evaluate forecasts.
- A block stops (`compare`) if a value differs from what an independent calculation gives.
- Every number quoted in the paper is written to a file in `results/` by the block that computes it; the computing
  notebooks do not print reports. `6_paper_numbers` reads these files and lists each number with its source.
