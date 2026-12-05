"""Step 5 · Co-occurrence (modules A and B): lift (the empirical likelihood multiplication factor), lagged lift,
the year-shuffle null model with permutation p-values and Benjamini–Hochberg control, item cosine and the hazard map.
Station functions take (time, hazard) arrays; the *_per_cell versions take (time, cell, hazard) arrays."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

def lift_matrix(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    """lift[i, j] = P(A_i & B_j) / (P(A_i) P(B_j)). Equals the 'likelihood multiplication factor'."""
    B = A if B is None else B
    pa, pb = A.mean(0), B.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (A.T @ B / len(A)) / np.outer(pa, pb)


def lagged(X: np.ndarray, lag_min: int = 1, lag_max: int = 3) -> np.ndarray:
    """Indicator that each hazard occurs on any day t+lag_min..t+lag_max (zeros past the end)."""
    fut = np.zeros_like(X)
    for l in range(lag_min, lag_max + 1):
        fut = np.maximum(fut, np.vstack([X[l:], np.zeros((l, X.shape[1]), X.dtype)]))
    return fut


def year_shuffle(X: np.ndarray, years: np.ndarray, rng) -> np.ndarray:
    """Null surrogate: each column gets its whole years permuted independently. Keeps seasonality
    and within-year persistence of every hazard; destroys dependence between hazards."""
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
    """One-sided p-values for stat_fn(X) being larger than under the year-shuffle null.
    Returns (observed statistic, p-values).
    Where the observed statistic is undefined (e.g. a hazard that never occurs: lift = 0/0), p is NaN, so that such
    pairs cannot enter a multiple-testing correction with an artificially small p."""
    rng = np.random.default_rng(seed)
    obs = stat_fn(X)
    exceed = np.zeros_like(obs, dtype=float)
    for _ in range(nperm):
        exceed += stat_fn(year_shuffle(X, years, rng)) >= obs
    p = (exceed + 1) / (nperm + 1)
    return obs, np.where(np.isfinite(obs), p, np.nan)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), same shape as p. NaN p-values (undefined tests) are
    ignored: they get NaN and do not count in the number of tests."""
    flat = np.asarray(p, float).ravel(); out = np.full(len(flat), np.nan)
    ok = np.isfinite(flat); fv = flat[ok]; n = len(fv)
    if n:
        order = np.argsort(fv)
        q = fv[order] * n / np.arange(1, n + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        tmp = np.empty(n); tmp[order] = np.minimum(q, 1); out[ok] = tmp
    return out.reshape(np.shape(p))


def pair_table(X: np.ndarray, names, years: np.ndarray, nperm: int = 500) -> pd.DataFrame:
    """All hazard pairs with support, confidence, lift, permutation p and BH q."""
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
    """All hazard triples seen together on at least `min_count` rows of X (time or basket × hazard), with their
    count and lift P(i, j, k) / (P(i) P(j) P(k)), sorted by lift (largest first)."""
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
    """H (time, cell, item) -> (cell, item, item) lift."""
    Hf = H.astype("float32")
    p = Hf.mean(0)
    joint = np.einsum("tci,tcj->cij", Hf, Hf) / H.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return joint / (p[:, :, None] * p[:, None, :])


def cosine_per_cell(B: np.ndarray, min_items: int = 2) -> np.ndarray:
    """B (basket, cell, item) -> (cell, item, item) item-item cosine computed in each cell."""
    Bf = B.astype("float32")
    act = (Bf.sum(-1) >= min_items)[..., None]
    Bf = Bf * act
    co = np.einsum("bci,bcj->cij", Bf, Bf)
    d = np.sqrt(np.maximum(np.einsum("cii->ci", co), 1e-9))
    return co / (d[:, :, None] * d[:, None, :])


def embedding_mds(cos: np.ndarray, seed: int = 3) -> np.ndarray:
    """2-D hazard map from 1 - cosine dissimilarity (metric MDS)."""
    from sklearn.manifold import MDS
    D = 1 - cos.copy(); np.fill_diagonal(D, 0); D = np.clip(D, 0, None)
    return MDS(n_components=2, dissimilarity="precomputed", random_state=seed, n_init=8).fit_transform(D)


def cosine_by_period(B: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, min_items: int = 2):
    """Item-item cosine of the baskets B (basket × hazard 0/1) in two periods, the rows of `mask_a` and of
    `mask_b` (coupling drift). Returns the two (hazard, hazard) matrices."""
    out = []
    for m in (mask_a, mask_b):
        Z = B[m & (B.sum(1) >= min_items)]
        Zn = Z / np.maximum(np.linalg.norm(Z, axis=0), 1e-12)
        out.append(Zn.T @ Zn)
    return out
