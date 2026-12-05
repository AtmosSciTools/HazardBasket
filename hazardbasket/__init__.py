"""HazardBasket: market-basket and recommender-system tools for compound weather hazards and their temporal
associations.

Modules follow the workflow, one step each:

1. read the data with pandas (a station CSV) or xarray (a NetCDF grid)
2. ``prepare``       small helpers: relative humidity from dew point, calendar day without 29 February
3. ``hazards``       build_hazards: calendar-day thresholds and 0/1 hazard arrays
4. ``baskets``       fixed windows and declustered episodes
5. ``cooccurrence``  lift, year-shuffle null, p-values, BH, cosine, hazard map   (modules A, B)
6. ``anticipation``  onset recommender, surprise, next-day model, odds ratios     (modules C, D, E)
7. ``spatial``       regimes, cold start, lagged links between regions, maps      (module F)
8. ``evaluate``      out-of-sample scores and year-block bootstrap intervals

All public functions are also available at the top level, e.g. ``hazardbasket.lift_matrix``. The downloaders and
readers of the paper's inputs (JMA, ERA5-Land) are in ``tools/`` of the repository, not in the package.
"""
__version__ = "1.0.0"

from .prepare import rel_humidity, doy365  # noqa: F401
from .hazards import (build_hazards, available_items, STATION_COLUMNS, Thresholds,  # noqa: F401
                      ORDER, GROUP, GRID_ORDER, EXTRA_ORDER, GRID_GROUP, LEGACY_NAMES, use_legacy_names,
                      seasonal_threshold, seasonal_threshold_grid, nanpercentile0, rolling_sum)
from .baskets import fixed_windows, declustered_events, hazard_cols, windows_grid  # noqa: F401
from .cooccurrence import (lift_matrix, lagged, year_shuffle, permutation_pvalues, bh_fdr, pair_table,  # noqa: F401
                           triple_table, lift_per_cell, cosine_per_cell, embedding_mds, cosine_by_period)
from .anticipation import BasketRecommender, design, NextDayModel, odds_ratio_matrix  # noqa: F401
from .spatial import (to_map, pair_vectors, compound_regimes, basket_cosine, cold_start_coupling,  # noqa: F401
                      regional_items, regional_lagged_lift)
from .evaluate import (onset_baselines, arm_lag_rules, arm_lag_scorer, onset_recall_curves, basket_completion,  # noqa: F401
                       block_bootstrap_ci, auc_by_hazard)
