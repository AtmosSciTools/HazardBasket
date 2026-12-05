"""Step 4 · Build baskets: group hazard days into transactions (fixed windows, declustered episodes), for a
station (DataFrame) or for every cell of a grid (array)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def fixed_windows(items: pd.DataFrame, width: int = 5) -> pd.DataFrame:
    """Fixed baskets: non-overlapping windows of `width` days.

    A hazard is in a basket if it occurs on any of its days.

    Parameters
    ----------
    items : pandas.DataFrame
        Day × hazard 0/1 table, indexed by date (e.g. from `build_hazards`).
    width : int, default 5
        Days per basket; the last incomplete window is kept.

    Returns
    -------
    pandas.DataFrame
        Basket × hazard 0/1 table indexed by the first date of each window, with the columns 'year' and 'month' (the
        most frequent month of the window)."""
    gid = np.arange(len(items)) // width
    B = items.groupby(gid).max()
    B.index = items.index[::width][:len(B)]
    B["year"] = B.index.year
    B["month"] = items.index.month.to_series().groupby(gid).agg(lambda s: s.mode()[0]).values
    return B


def declustered_events(items: pd.DataFrame, gap: int = 1) -> pd.DataFrame:
    """Episode baskets: runs of hazard days, merged when separated by at most `gap` quiet days.

    Each episode becomes one basket (the union of its hazards). Unlike fixed windows, a long multi-day event is not
    split into several baskets.

    Parameters
    ----------
    items : pandas.DataFrame
        Day × hazard 0/1 table, indexed by date.
    gap : int, default 1
        Largest number of days without hazards inside one episode.

    Returns
    -------
    pandas.DataFrame
        Episode × hazard 0/1 table indexed by the first date, with the columns 'length' (days), 'year' and 'month'."""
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
    """The hazard columns of a basket table as a float array.

    Parameters
    ----------
    B : pandas.DataFrame
        Basket table, e.g. from `fixed_windows`.
    names : list of str
        Hazard columns to keep, in this order.

    Returns
    -------
    ndarray of float, shape (basket, len(names))"""
    return B[list(names)].values.astype(float)


def windows_grid(H: np.ndarray, width: int = 5) -> np.ndarray:
    """Fixed baskets for every cell of a grid: the union over non-overlapping windows.

    Parameters
    ----------
    H : ndarray, shape (time, cell, hazard)
        0/1 hazards.
    width : int, default 5
        Days per basket; days after the last complete window are dropped.

    Returns
    -------
    ndarray, shape (time // width, cell, hazard)"""
    nw = H.shape[0] // width
    return H[:nw * width].reshape(nw, width, H.shape[1], H.shape[2]).max(1)
