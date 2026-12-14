# Changelog

All notable changes to HazardBasket. Versions follow [semantic versioning](https://semver.org/): a change of the
first number breaks code written for the previous version.

## 1.0.0

The version described in the accompanying paper (HazardBasket (v1.0): a framework for relational climate
diagnostics).

### The package

- `build_hazards`: one function turns daily data into 0/1 hazards, for a station (pandas DataFrame), a grid
  (xarray Dataset) or a dictionary of (time, cell) arrays. Variables are found by name; the hazards that the given
  variables allow are made, and the others are named in a warning. The base years of the thresholds are checked.
- Eleven hazards: WARMDAY, WARMNIGHT, COLDNIGHT, HEAVYRAIN, WET5, DRY30, HUMID, DRYAIR, LOWSUN, INTENSE1H, GUST,
  from calendar-day percentile thresholds (`Thresholds`).
- Baskets: fixed windows and declustered episodes (`fixed_windows`, `declustered_events`, `windows_grid`).
- Co-occurrence: lift, lagged lift, the year-shuffle reference with permutation p-values and Benjamini–Hochberg
  q-values (`lift_matrix`, `lagged`, `year_shuffle`, `permutation_pvalues`, `bh_fdr`, `pair_table`,
  `triple_table`), item cosine and the hazard map, per station or per grid cell.
- Anticipation: the onset recommender (popularity, ARM, item-CF) with its surprise score, ARM-lag rules, the
  next-day logistic model and month-adjusted odds ratios (`BasketRecommender`, `arm_lag_rules`, `NextDayModel`,
  `odds_ratio_matrix`).
- Learning across locations: compound regimes, cold-start coupling, lagged links between regions (`spatial`).
- Evaluation in unseen years: recall@k against climatology and persistence, basket completion, ROC-AUC, year-block
  bootstrap intervals (`evaluate`).

### Around the package

- `tests/end_to_end_tsukuba.ipynb`: the whole workflow on one station, with the sample data included; run by
  `pytest` on Python 3.10, 3.12 and 3.13 (GitHub Actions) and in a browser through Google Colab.
- Documentation website (https://atmosscitools.github.io/HazardBasket/): overview, user manual and the API
  reference, every function with an example that is run when the site is built.
- `paper/`: the notebooks that make every number, table and figure of the paper; `tools/`: the downloaders of the
  paper's inputs (ERA5-Land, JMA).

### Changes from the development versions (package `compoundrec`)

- The temperature hazards HOT and COLD are now WARMDAY and COLDNIGHT; `use_legacy_names()` restores the old names.
- `build_hazards` replaces `build_items` (stations) and `build_grid_items` (grids); the results are identical.
- The readers and downloaders of the paper's inputs (`io_era5land`, `io_jma`, `load_jma`, …) moved from the
  package to `tools/`.
