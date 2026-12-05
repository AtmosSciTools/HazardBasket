"""Step 7 · Learning across locations (module F): compound regimes, cold-start coupling borrowed from other cells, and
region-to-region cascades with an asymmetry test; `to_map` puts per-cell values back on the 2-D grid.

These functions were first written in notebook 02 (blocks G2–G4) and moved here unchanged, with the same random seeds,
so that the grid demonstration of the paper is reproduced exactly by the package.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baskets import windows_grid
from .cooccurrence import bh_fdr, lift_matrix, permutation_pvalues


def to_map(values: np.ndarray, mask2d: np.ndarray) -> np.ndarray:
    """Put per-cell values back on the 2-D grid: the cells where `mask2d` is True, NaN elsewhere."""
    out = np.full(mask2d.shape, np.nan); out[mask2d] = values
    return out


def pair_vectors(C: np.ndarray) -> np.ndarray:
    """(cell, H, H) symmetric matrices -> (cell, H(H-1)/2) upper-triangle vectors (pair order of np.triu_indices)."""
    iu = np.triu_indices(C.shape[-1], 1)
    return C[..., iu[0], iu[1]]


def compound_regimes(C: np.ndarray, k: int = 3, k_range=None):
    """Non-negative matrix factorisation of the cell x pair-coupling matrix V ~ W H (Lee and Seung, 1999).

    C: (cell, H, H) item cosines per cell (e.g. `cosine_per_cell` of 5-day baskets). Regimes are ordered by the number
    of cells they dominate. Returns dict with W (cell, k), H (k, pairs), dominant (cell,), loadings (H normalised by
    its row maximum) and, if `k_range` is given, the relative reconstruction error ||V - WH|| / ||V|| for each K."""
    from sklearn.decomposition import NMF
    V = np.nan_to_num(pair_vectors(C))
    out = {}
    if k_range is not None:
        out["errors"] = {K: NMF(n_components=K, init="nndsvda", max_iter=3000, random_state=0).fit(V).reconstruction_err_
                         / np.linalg.norm(V) for K in k_range}
    nmf = NMF(n_components=k, init="nndsvda", max_iter=5000, random_state=0)
    W = nmf.fit_transform(V); Hc = nmf.components_
    order = np.argsort(-np.bincount(W.argmax(1), minlength=k)); W, Hc = W[:, order], Hc[order]
    out.update(W=W, H=Hc, dominant=W.argmax(1), loadings=Hc / Hc.max(1, keepdims=True))
    return out


def basket_cosine(H_cell: np.ndarray, rows: np.ndarray, width: int = 5, min_items: int = 2) -> np.ndarray:
    """Item cosine of one cell from the days in `rows`: fixed windows of `width` days, baskets with >= min_items."""
    B = windows_grid(H_cell[rows][:, None, :], width)[:, 0, :].astype(float)
    B = B[B.sum(1) >= min_items]
    nrm = B / np.maximum(np.linalg.norm(B, axis=0), 1e-9)
    return nrm.T @ nrm


def cold_start_coupling(H: np.ndarray, years: np.ndarray, test0: int, lat: np.ndarray, lon: np.ndarray,
                        lengths=(1, 2, 3, 5), n_cells: int = 600, n_donors: int = 20, seed: int = 1,
                        donor_years: int = 15) -> pd.DataFrame:
    """Coupling of cells with a short record, learned alone or borrowed from other cells (cold start).

    The training years are split in two disjoint blocks: the last `donor_years` training years
    (test0 - donor_years ... test0 - 1), from which every estimate is made, and the earlier training years, which
    give the 'truth' and are used by no estimate. For `n_cells` random cells and each record length L, the cell keeps
    only its last L training years. Its cosine matrix is estimated from those years ('own'), as the mean matrix of
    the `n_donors` cells whose donor-block coupling is closest to the own estimate ('CF, similar cells'), of the
    `n_donors` nearest cells ('CF, nearby cells'), of all other cells ('pooled'), or as the average of own and
    CF-similar ('own + CF'). The truth is the cell's matrix from the earlier block; the score is the mean absolute
    error over the pairs. Returns one row per (years, method, cell).

    The split matters: if the donors were computed on the truth years, neighbouring cells would share the very
    weather of those years and borrowing would win artificially (answer leakage)."""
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


def regional_items(H_hazard: np.ndarray, lat: np.ndarray, lon: np.ndarray, regions: dict, frac: float = .25) -> np.ndarray:
    """Items 'hazard@region': on when at least `frac` of the region's cells are flagged.

    H_hazard: (time, cell) 0/1 for one hazard; regions: {name: (lat0, lat1, lon0, lon1)}. Returns (time, region)."""
    return np.column_stack([(H_hazard[:, (lat >= a) & (lat < b) & (lon >= c) & (lon < d)].mean(1) >= frac)
                            for a, b, c, d in regions.values()]).astype(float)


def regional_cascades(R: np.ndarray, years: np.ndarray, nperm: int = 500, seed: int = 3, nboot: int = 1000,
                      boot_seed: int = 11) -> dict:
    """Lag-1 lift between regions with the year-shuffle null, and its asymmetry with a year-block bootstrap.

    lift[i, j] = lift(R_i(t), R_j(t+1)); p from `permutation_pvalues`, q by BH over the off-diagonal links;
    asymmetry A = lift - lift.T, with a 95 % interval from resampling years (day pairs taken within years).
    Returns dict lift, p, q, asym, asym_lo, asym_hi, directional (bool: interval above zero)."""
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
