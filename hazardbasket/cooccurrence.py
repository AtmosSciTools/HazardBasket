"""Step 5 · Co-occurrence (modules A and B): lift (the empirical likelihood multiplication factor), lagged lift,
the year-shuffle null model with permutation p-values and Benjamini–Hochberg control, item cosine and the hazard map.
Station functions take (time, hazard) arrays; the *_per_cell versions take (time, cell, hazard) arrays."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def lift_matrix(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    """Lift of every pair of items: lift[i, j] = P(A_i and B_j) / (P(A_i) P(B_j)).

    Lift is the empirical likelihood multiplication factor: how many times more often two hazards occur together than if
    they were independent (1 = independent).

    Parameters
    ----------
    A : ndarray, shape (n, i)
        0/1 rows (days or baskets) × items.
    B : ndarray, shape (n, j), optional
        Second set of items on the same rows, e.g. ``lagged(A)``; default `A`.

    Returns
    -------
    ndarray, shape (i, j)
        NaN where an item never occurs."""
    B = A if B is None else B
    pa, pb = A.mean(0), B.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (A.T @ B / len(A)) / np.outer(pa, pb)


def lagged(X: np.ndarray, lag_min: int = 1, lag_max: int = 3) -> np.ndarray:
    """Whether each hazard occurs on any day from t + `lag_min` to t + `lag_max`.

    Parameters
    ----------
    X : ndarray, shape (time, hazard)
        0/1 daily hazards.
    lag_min, lag_max : int, default 1 and 3
        First and last day ahead.

    Returns
    -------
    ndarray, shape (time, hazard)
        0/1; the last days, whose window passes the end of the record, count only the days that exist.

    See Also
    --------
    lift_matrix : ``lift_matrix(X, lagged(X))`` is the lift of 'i today, j within 3 days'."""
    fut = np.zeros_like(X)
    for l in range(lag_min, lag_max + 1):
        fut = np.maximum(fut, np.vstack([X[l:], np.zeros((l, X.shape[1]), X.dtype)]))
    return fut


def year_shuffle(X: np.ndarray, years: np.ndarray, rng) -> np.ndarray:
    """One surrogate of the year-shuffle reference: the years of each hazard permuted at random.

    Each hazard (column) gets its own permutation of whole years. This keeps the season and the within-year persistence
    of every hazard and destroys the dependence between hazards.

    Parameters
    ----------
    X : ndarray, shape (time, hazard)
        Rows sorted by time, complete years of equal length (29 February removed).
    years : ndarray of int, shape (time,)
        Year of each row.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    ndarray, shape (time, hazard)

    Raises
    ------
    ValueError
        If the rows are not sorted by time or the years differ in length."""
    uy = np.unique(years)
    if np.any(np.diff(years) < 0):
        raise ValueError("year_shuffle needs rows sorted by time")
    blocks = {y: np.where(years == y)[0] for y in uy}
    if len({len(v) for v in blocks.values()}) > 1:
        raise ValueError("year_shuffle needs complete, equal-length years (drop partial years / 29 Feb)")
    Xs = np.empty_like(X)
    for j in range(X.shape[1]):
        perm = rng.permutation(uy)
        Xs[:, j] = np.concatenate([X[blocks[y], j] for y in perm])
    return Xs


def permutation_pvalues(stat_fn, X: np.ndarray, years: np.ndarray, nperm: int = 500,
                        seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """One-sided p-values of a statistic against the year-shuffle reference.

    Parameters
    ----------
    stat_fn : callable
        ``stat_fn(X)`` returns an array, e.g. `lift_matrix`.
    X : ndarray, shape (time, hazard)
        0/1 daily hazards.
    years : ndarray of int, shape (time,)
        Year of each row.
    nperm : int, default 500
        Number of surrogates.
    seed : int, default 0
        Seed of the random generator.

    Returns
    -------
    obs : ndarray
        ``stat_fn(X)``.
    p : ndarray
        (1 + number of surrogates with a statistic ≥ obs) / (nperm + 1); NaN where `obs` is undefined (e.g. a hazard
        that never occurs), so that such pairs cannot enter a multiple-testing correction with a small p."""
    rng = np.random.default_rng(seed)
    obs = stat_fn(X)
    exceed = np.zeros_like(obs, dtype=float)
    for _ in range(nperm):
        exceed += stat_fn(year_shuffle(X, years, rng)) >= obs
    p = (exceed + 1) / (nperm + 1)
    return obs, np.where(np.isfinite(obs), p, np.nan)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg adjusted p-values (q-values).

    Parameters
    ----------
    p : array_like
        p-values, any shape; NaN (undefined tests) are ignored and do not count in the number of tests.

    Returns
    -------
    ndarray
        q-values, same shape as `p`, NaN where `p` is NaN."""
    flat = np.asarray(p, float).ravel(); out = np.full(len(flat), np.nan)
    ok = np.isfinite(flat); fv = flat[ok]; n = len(fv)
    if n:
        order = np.argsort(fv)
        q = fv[order] * n / np.arange(1, n + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        tmp = np.empty(n); tmp[order] = np.minimum(q, 1); out[ok] = tmp
    return out.reshape(np.shape(p))


def pair_table(X: np.ndarray, names, years: np.ndarray, nperm: int = 500) -> pd.DataFrame:
    """Every pair of hazards with its counts, lift, permutation p-value and q-value.

    Parameters
    ----------
    X : ndarray, shape (time, hazard)
        0/1 daily hazards (or baskets).
    names : list of str
        Hazard names, one per column.
    years : ndarray of int, shape (time,)
        Year of each row, for the year-shuffle reference.
    nperm : int, default 500
        Number of surrogates.

    Returns
    -------
    pandas.DataFrame
        One row per pair: 'A', 'B', 'n_days' (rows with both), 'lift', 'conf_AB' = P(B | A), 'conf_BA' = P(A | B),
        'p' (one-sided, lift above the reference) and 'q' (Benjamini–Hochberg); sorted by lift."""
    L, p = permutation_pvalues(lift_matrix, X, years, nperm)
    rows = []
    for i, j in combinations(range(len(names)), 2):
        both = (X[:, i] * X[:, j]).sum()
        rows.append(dict(A=names[i], B=names[j], n_days=int(both), lift=L[i, j],
                         conf_AB=both / max(X[:, i].sum(), 1), conf_BA=both / max(X[:, j].sum(), 1),
                         p=p[i, j]))
    T = pd.DataFrame(rows)
    T["q"] = bh_fdr(T.p.values)
    return T.sort_values("lift", ascending=False).reset_index(drop=True)


def triple_table(X: np.ndarray, names, min_count: int = 5) -> pd.DataFrame:
    """Hazard triples seen together on at least `min_count` rows, with their lift.

    Parameters
    ----------
    X : ndarray, shape (n, hazard)
        0/1 days or baskets.
    names : list of str
        Hazard names.
    min_count : int, default 5
        Fewest rows with all three hazards.

    Returns
    -------
    pandas.DataFrame
        Columns 'triple', 'n_days' and 'lift' = P(i, j, k) / (P(i) P(j) P(k)), sorted by lift (largest first); empty
        if no triple reaches `min_count`."""
    rows = []
    pm = X.mean(0)
    for i, j, k in combinations(range(len(names)), 3):
        c = (X[:, i] * X[:, j] * X[:, k]).sum()
        if c >= min_count:
            rows.append(dict(triple=f"{names[i]}+{names[j]}+{names[k]}", n_days=int(c),
                             lift=c / (len(X) * pm[i] * pm[j] * pm[k])))
    if not rows:                                   # no triple reaches min_count: empty table, not an error
        return pd.DataFrame(columns=["triple", "n_days", "lift"])
    return pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)


def lift_per_cell(H: np.ndarray) -> np.ndarray:
    """Same-day lift of every pair of hazards in every cell of a grid.

    Parameters
    ----------
    H : ndarray, shape (time, cell, hazard)
        0/1 hazards.

    Returns
    -------
    ndarray, shape (cell, hazard, hazard)"""
    Hf = H.astype("float32")
    p = Hf.mean(0)
    joint = np.einsum("tci,tcj->cij", Hf, Hf) / H.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return joint / (p[:, :, None] * p[:, None, :])


def cosine_per_cell(B: np.ndarray, min_items: int = 2) -> np.ndarray:
    """Item–item cosine of the baskets of every cell of a grid.

    Parameters
    ----------
    B : ndarray, shape (basket, cell, hazard)
        0/1 baskets, e.g. from `windows_grid`.
    min_items : int, default 2
        Baskets with fewer hazards are left out.

    Returns
    -------
    ndarray, shape (cell, hazard, hazard)"""
    Bf = B.astype("float32")
    act = (Bf.sum(-1) >= min_items)[..., None]
    Bf = Bf * act
    co = np.einsum("bci,bcj->cij", Bf, Bf)
    d = np.sqrt(np.maximum(np.einsum("cii->ci", co), 1e-9))
    return co / (d[:, :, None] * d[:, None, :])


def embedding_mds(cos: np.ndarray, seed: int = 3) -> np.ndarray:
    """Two-dimensional map of the hazards: metric MDS of the dissimilarity 1 − cosine.

    Parameters
    ----------
    cos : ndarray, shape (hazard, hazard)
        Item–item cosine.
    seed : int, default 3
        Random state of the MDS.

    Returns
    -------
    ndarray, shape (hazard, 2)
        Coordinates; hazards that occur together are close."""
    import inspect

    from sklearn.manifold import MDS
    D = 1 - cos.copy(); np.fill_diagonal(D, 0); D = np.clip(D, 0, None)
    if "metric_mds" in inspect.signature(MDS.__init__).parameters:      # scikit-learn >= 1.8: metric="precomputed"
        mds = MDS(n_components=2, metric="precomputed", init="random", random_state=seed, n_init=8)
    else:                                                                 # older versions: dissimilarity="precomputed"
        mds = MDS(n_components=2, dissimilarity="precomputed", random_state=seed, n_init=8)
    return mds.fit_transform(D)


def cosine_by_period(B: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, min_items: int = 2):
    """Item–item cosine of the baskets in two periods (change of coupling).

    Parameters
    ----------
    B : ndarray, shape (basket, hazard)
        0/1 baskets.
    mask_a, mask_b : ndarray of bool, shape (basket,)
        Baskets of the first and of the second period.
    min_items : int, default 2
        Baskets with fewer hazards are left out.

    Returns
    -------
    list of two ndarrays, shape (hazard, hazard)"""
    out = []
    for m in (mask_a, mask_b):
        Z = B[m & (B.sum(1) >= min_items)]
        Zn = Z / np.maximum(np.linalg.norm(Z, axis=0), 1e-12)
        out.append(Zn.T @ Zn)
    return out
