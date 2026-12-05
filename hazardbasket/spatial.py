"""Step 7 · Learning across locations (module F): compound regimes, cold-start coupling borrowed from other cells, and
lagged links between regions with an asymmetry test; `to_map` puts per-cell values back on the 2-D grid.

These functions were first written in notebook 02 (blocks G2–G4) and moved here unchanged, with the same random seeds,
so that the grid demonstration of the paper is reproduced exactly by the package.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baskets import windows_grid
from .cooccurrence import bh_fdr, lift_matrix, permutation_pvalues


def to_map(values: np.ndarray, mask2d: np.ndarray) -> np.ndarray:
    """Put per-cell values back on the two-dimensional grid.

    Parameters
    ----------
    values : ndarray, shape (cell,)
        One value per cell, in the order of the True cells of `mask2d` (row-major).
    mask2d : ndarray of bool, shape (ny, nx)
        The cells of the analysis.

    Returns
    -------
    ndarray of float, shape (ny, nx)
        NaN outside the mask."""
    out = np.full(mask2d.shape, np.nan); out[mask2d] = values
    return out


def pair_vectors(C: np.ndarray) -> np.ndarray:
    """Upper triangles of symmetric hazard × hazard matrices, one vector per cell.

    Parameters
    ----------
    C : ndarray, shape (cell, hazard, hazard)

    Returns
    -------
    ndarray, shape (cell, hazard × (hazard − 1) / 2)
        Pairs in the order of ``np.triu_indices(hazard, 1)``."""
    iu = np.triu_indices(C.shape[-1], 1)
    return C[..., iu[0], iu[1]]


def compound_regimes(C: np.ndarray, k: int = 3, k_range=None):
    """Compound regimes: non-negative matrix factorisation of the cell × pair-coupling matrix.

    V ≈ W H (Lee and Seung, 1999), V the upper triangles of the cosine matrices of the cells. Regimes are ordered by the
    number of cells they dominate.

    Parameters
    ----------
    C : ndarray, shape (cell, hazard, hazard)
        Item cosines per cell, e.g. `cosine_per_cell` of 5-day baskets.
    k : int, default 3
        Number of regimes.
    k_range : iterable of int, optional
        Also compute the relative reconstruction error for each number of regimes in it.

    Returns
    -------
    dict
        'W' (cell, k) weights, 'H' (k, pairs) regimes, 'dominant' (cell,) regime of each cell, 'loadings' (H divided by
        its row maximum) and, with `k_range`, 'errors' {k: ||V − WH|| / ||V||}."""
    from sklearn.decomposition import NMF
    V = np.nan_to_num(pair_vectors(C))
    out = {}
    if k_range is not None:
        out["errors"] = {K: NMF(n_components=K, init="nndsvda", max_iter=3000, random_state=0).fit(V)
                         .reconstruction_err_
                         / np.linalg.norm(V) for K in k_range}
    nmf = NMF(n_components=k, init="nndsvda", max_iter=5000, random_state=0)
    W = nmf.fit_transform(V); Hc = nmf.components_
    order = np.argsort(-np.bincount(W.argmax(1), minlength=k)); W, Hc = W[:, order], Hc[order]
    out.update(W=W, H=Hc, dominant=W.argmax(1), loadings=Hc / Hc.max(1, keepdims=True))
    return out


def basket_cosine(H_cell: np.ndarray, rows: np.ndarray, width: int = 5, min_items: int = 2) -> np.ndarray:
    """Item cosine of one cell from some of its days, in fixed baskets.

    Parameters
    ----------
    H_cell : ndarray, shape (time, hazard)
        0/1 hazards of one cell.
    rows : ndarray of bool or int
        Days to use.
    width : int, default 5
        Days per basket.
    min_items : int, default 2
        Baskets with fewer hazards are left out.

    Returns
    -------
    ndarray, shape (hazard, hazard)"""
    B = windows_grid(H_cell[rows][:, None, :], width)[:, 0, :].astype(float)
    B = B[B.sum(1) >= min_items]
    nrm = B / np.maximum(np.linalg.norm(B, axis=0), 1e-9)
    return nrm.T @ nrm


def cold_start_coupling(H: np.ndarray, years: np.ndarray, test0: int, lat: np.ndarray, lon: np.ndarray,
                        lengths=(1, 2, 3, 5), n_cells: int = 600, n_donors: int = 20, seed: int = 1,
                        donor_years: int = 15) -> pd.DataFrame:
    """Coupling of cells with a short record, learned alone or borrowed from other cells (cold start).

    The training years are split in two disjoint blocks: the last `donor_years` training years
    (test0 − donor_years … test0 − 1), from which every estimate is made, and the earlier training years, which give
    the 'truth' and are used by no estimate. For `n_cells` random cells and each record length L, the cell keeps only
    its last L training years. Its cosine matrix is estimated from those years ('own'), as the mean matrix of the
    `n_donors` cells whose donor-block coupling is closest to the own estimate ('CF, similar cells'), of the `n_donors`
    nearest cells ('CF, nearby cells'), of all other cells ('pooled'), or as the average of own and CF-similar
    ('own + CF'). The split matters: if the donors were computed on the truth years, neighbouring cells would share the
    weather of those years and borrowing would win artificially.

    Parameters
    ----------
    H : ndarray, shape (time, cell, hazard)
        0/1 hazards.
    years : ndarray of int, shape (time,)
        Year of each day.
    test0 : int
        First test year; the training years are before it.
    lat, lon : ndarray, shape (cell,)
        Coordinates of the cells (for the nearby donors).
    lengths : tuple of int, default (1, 2, 3, 5)
        Record lengths L (years) to test; each must be ≤ `donor_years`.
    n_cells : int, default 600
        Number of cells tested, drawn at random.
    n_donors : int, default 20
        Number of donor cells.
    seed : int, default 1
        Seed of the draw of the cells.
    donor_years : int, default 15
        Length of the donor block.

    Returns
    -------
    pandas.DataFrame
        One row per (years, method, cell) with 'mae', the mean absolute error of the estimate over the pairs.

    Raises
    ------
    ValueError
        If a record length is longer than the donor block, or no training year is left for the truth."""
    H = np.asarray(H); nc, nh = H.shape[1], H.shape[2]
    iu = np.triu_indices(nh, 1)
    if max(lengths) > donor_years:
        raise ValueError("every record length must fit in the donor block (max(lengths) <= donor_years)")
    donor = (years >= test0 - donor_years) & (years < test0)                    # all estimates come from here
    rest = years < test0 - donor_years                                         # truth only, never seen by an estimate
    if not rest.any():
        raise ValueError("no training years left for the truth: lower donor_years")
    COSf = np.stack([basket_cosine(H[:, c], donor) for c in range(nc)]); vec_f = COSf[:, iu[0], iu[1]]
    rng = np.random.default_rng(seed); cells = rng.choice(nc, min(n_cells, nc), replace=False)
    xy = np.column_stack([lat, lon * np.cos(np.deg2rad(36))])
    truths = {c: basket_cosine(H[:, c], rest) for c in cells}
    rows = []
    for L_ in lengths:
        short = (years >= test0 - L_) & (years < test0)
        for c in cells:
            own = basket_cosine(H[:, c], short); truth = truths[c]
            d_geo = np.hypot(*(xy - xy[c]).T); d_geo[c] = np.inf
            dv = np.linalg.norm(vec_f - own[iu], axis=1); dv[c] = np.inf
            sim = COSf[np.argsort(dv)[:n_donors]].mean(0)
            est = {"own": own, "CF, similar cells": sim, "CF, nearby cells": COSf[np.argsort(d_geo)[:n_donors]].mean(0),
                   "pooled": COSf[np.arange(nc) != c].mean(0), "own + CF": (own + sim) / 2}
            for k, M in est.items():
                rows.append(dict(years=L_, method=k, cell=c, mae=np.mean(np.abs(M[iu] - truth[iu]))))
    return pd.DataFrame(rows)


def regional_items(H_hazard: np.ndarray, lat: np.ndarray, lon: np.ndarray, regions: dict,
                   frac: float = .25) -> np.ndarray:
    """Regional items 'hazard@region': on when at least `frac` of the region's cells have the hazard.

    Parameters
    ----------
    H_hazard : ndarray, shape (time, cell)
        0/1 values of one hazard.
    lat, lon : ndarray, shape (cell,)
        Coordinates of the cells.
    regions : dict
        {name: (lat0, lat1, lon0, lon1)}; a cell belongs to a region if lat0 ≤ lat < lat1 and lon0 ≤ lon < lon1.
    frac : float, default 0.25
        Share of the region's cells needed.

    Returns
    -------
    ndarray of float, shape (time, region)"""
    return np.column_stack([(H_hazard[:, (lat >= a) & (lat < b) & (lon >= c) & (lon < d)].mean(1) >= frac)
                            for a, b, c, d in regions.values()]).astype(float)


def regional_lagged_lift(R: np.ndarray, years: np.ndarray, nperm: int = 500, seed: int = 3, nboot: int = 1000,
                      boot_seed: int = 11) -> dict:
    """Lagged links between regions: lag-1 lift with the year-shuffle reference, and its asymmetry.

    lift[i, j] = lift(R_i(t), R_j(t+1)); p from `permutation_pvalues`, q by Benjamini–Hochberg over the off-diagonal
    links; asymmetry A = lift − lift.T with a 95 % interval from resampling years (day pairs taken within years).

    Parameters
    ----------
    R : ndarray, shape (time, region)
        0/1 regional items, e.g. from `regional_items`.
    years : ndarray of int, shape (time,)
        Year of each day.
    nperm : int, default 500
        Number of year-shuffle surrogates.
    seed : int, default 3
        Seed of the surrogates.
    nboot : int, default 1000
        Number of bootstrap resamples of the years.
    boot_seed : int, default 11
        Seed of the bootstrap.

    Returns
    -------
    dict
        'lift', 'p', 'q', 'asym', 'asym_lo', 'asym_hi' (region, region) and 'directional' (bool: the interval of the
        asymmetry lies above zero)."""
    nr = R.shape[1]; off = ~np.eye(nr, dtype=bool)
    Ll, p = permutation_pvalues(lambda Z: lift_matrix(Z[:-1], Z[1:]), R, years, nperm, seed=seed)
    q = np.full_like(p, np.nan); q[off] = bh_fdr(p[off])
    pairs_t = np.where(years[:-1] == years[1:])[0]
    by_year = {y_: pairs_t[years[pairs_t] == y_] for y_ in np.unique(years)}
    A0 = Ll - Ll.T
    rng = np.random.default_rng(boot_seed); Ab = []
    for _ in range(nboot):
        tt = np.concatenate([by_year[y_] for y_ in rng.choice(list(by_year), len(by_year), replace=True)])
        Lb = lift_matrix(R[tt], R[tt + 1]); Ab.append(Lb - Lb.T)
    Ab = np.array(Ab)
    lo, hi = np.nanpercentile(Ab, 2.5, axis=0), np.nanpercentile(Ab, 97.5, axis=0)
    return dict(lift=Ll, p=p, q=q, asym=A0, asym_lo=lo, asym_hi=hi, directional=(lo > 0) & off)
