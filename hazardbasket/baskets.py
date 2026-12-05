"""Step 4 · Build baskets: group hazard days into transactions (fixed windows, declustered episodes), for a
station (DataFrame) or for every cell of a grid (array)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def fixed_windows(items: pd.DataFrame, width: int = 5) -> pd.DataFrame:
    """Non-overlapping windows of `width` days; a hazard is in the basket if it occurs on any day.
    Index = window start date; extra columns: 'year', 'month' (modal month)."""
    gid = np.arange(len(items)) // width
    B = items.groupby(gid).max()
    B.index = items.index[::width][:len(B)]
    B["year"] = B.index.year
    B["month"] = items.index.month.to_series().groupby(gid).agg(lambda s: s.mode()[0]).values
    return B


def declustered_events(items: pd.DataFrame, gap: int = 1) -> pd.DataFrame:
    """Episodes = runs of days with at least one hazard, merged when separated by <= `gap` quiet days.
    Each episode becomes one basket (union of hazards). Removes the dependence created by long
    multi-day events being split across fixed windows."""
    active = items.values.any(1)
    starts, ends, cur_s, quiet = [], [], None, 0
    for i, a in enumerate(active):
        if a:
            if cur_s is None:
                cur_s = i
            quiet, last = 0, i
        elif cur_s is not None:
            quiet += 1
            if quiet > gap:
                starts.append(cur_s); ends.append(last); cur_s = None
    if cur_s is not None:
        starts.append(cur_s); ends.append(last)
    rows = [items.values[s:e + 1].max(0) for s, e in zip(starts, ends)]
    B = pd.DataFrame(rows, columns=items.columns, index=items.index[starts])
    B["length"] = np.array(ends) - np.array(starts) + 1
    B["year"] = B.index.year
    B["month"] = B.index.month
    return B


def hazard_cols(B: pd.DataFrame, names) -> np.ndarray:
    """The hazard columns `names` of a basket table (e.g. from `fixed_windows`) as a float array."""
    return B[list(names)].values.astype(float)


def windows_grid(H: np.ndarray, width: int = 5) -> np.ndarray:
    """(time, cell, item) -> (window, cell, item) union over non-overlapping windows."""
    nw = H.shape[0] // width
    return H[:nw * width].reshape(nw, width, H.shape[1], H.shape[2]).max(1)
