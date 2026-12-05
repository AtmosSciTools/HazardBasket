"""Step 8 · Evaluation: out-of-sample scores (recall@k, basket completion, ROC-AUC) and year-block bootstrap intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from .anticipation import BasketRecommender


def onset_baselines(X: np.ndarray, months: np.ndarray, train_mask: np.ndarray, pop: np.ndarray,
                    horizon: int = 4, lags: int = 3) -> dict:
    """Two baselines for the onset recommender that ignore today's co-occurrence (score functions of the day index).

    * 'climatology' (target-matched): for each month and hazard j, the share of training onset days (>= 1 hazard)
      of that month after which j appears as a NEW hazard (not on the onset day) within `horizon` days.
    * 'persistence': how many of the last `lags` days had j, ties broken by popularity (pop = rec.pop_).
    Pass the result as `scorers` to onset_recall_curves."""
    X = np.asarray(X).astype(float); n = X.shape[1]
    Y = np.zeros_like(X)
    for h in range(1, horizon + 1):                                   # hazards on days t+1..t+horizon
        Y[:-h] = np.maximum(Y[:-h], X[h:])
    new = Y * (1 - X); onset = X.any(1)
    clim = np.zeros((12, n))
    for m in range(1, 13):
        for j in range(n):
            sel = train_mask & onset & (months == m) & (X[:, j] == 0)
            clim[m - 1, j] = new[sel, j].mean() if sel.any() else 0.0
    past = np.zeros_like(X)
    for l in range(1, lags + 1):
        past[l:] += X[:-l]
    pop = np.asarray(pop, float)
    return {"climatology": lambda t: clim[months[t] - 1], "persistence": lambda t: past[t] + .01 * pop}


def arm_lag_rules(X: np.ndarray, train_mask: np.ndarray, horizon: int = 4) -> np.ndarray:
    """Association rules learned from the daily sequence (ARM-lag, Eq. 12 of the paper).

    conf[i, j] = P(j newly occurs within the next `horizon` days | i today, j not today), estimated on the days of
    `train_mask`. Pass training days whose next `horizon` days are also training days, so that no sample crosses
    the training-test partition. The diagonal is 0 (a hazard already seen is not a candidate)."""
    X = np.asarray(X).astype(float)
    Y = np.zeros_like(X)
    for h in range(1, horizon + 1):                                   # hazards on days t+1..t+horizon
        Y[:-h] = np.maximum(Y[:-h], X[h:])
    new = Y * (1 - X)                                                 # j appears within the horizon, absent today
    A, NJ = X[train_mask], new[train_mask]
    conf = (A.T @ NJ) / np.maximum(A.T @ (1 - A), 1)
    np.fill_diagonal(conf, 0.0)
    return conf


def arm_lag_scorer(X: np.ndarray, conf: np.ndarray):
    """Score function of the day index for onset_recall_curves (scorers={"arm_lag": ...}): the mean of conf[i, :]
    over the hazards i seen on day t, r_lag(j | G_t) of Eq. (12). Meant for onset days (>= 1 hazard), as in
    onset_recall_curves; a day without hazards gives NaN."""
    X = np.asarray(X)
    return lambda t: conf[np.flatnonzero(X[t])].mean(0)


def onset_recall_curves(X: np.ndarray, test_mask: np.ndarray, rec: BasketRecommender,
                        methods=("cf", "arm", "popularity", "random"), horizon: int = 4,
                        kmax: int = 6, seed: int = 0, scorers: dict | None = None):
    """For each test day with >=1 hazard ('onset'), rank the hazards not yet seen and score recall@k
    against hazards that occur on days t+1..t+horizon. Returns {method: (n_cases, kmax) array}, case_index.

    `scorers` adds rankings from score functions {name: f(day index) -> score per hazard}, e.g. onset_baselines;
    higher scores rank first, ties in hazard order."""
    rng = np.random.default_rng(seed)
    scorers = scorers or {}
    out = {m: [] for m in (*methods, *scorers)}; idx_used = []
    n = X.shape[1]
    for i in np.where(test_mask)[0]:
        if i + horizon >= len(X):
            break
        given = np.where(X[i])[0]
        if len(given) == 0:
            continue
        truth = X[i + 1:i + 1 + horizon].max(0).astype(bool); truth[given] = False
        if not truth.any():
            continue
        idx_used.append(i)
        for m in methods:
            order = (rng.permutation([j for j in range(n) if j not in given]) if m == "random"
                     else rec.rank(given, m))
            r = np.cumsum(truth[order]) / truth.sum()
            out[m].append(np.r_[r, np.ones(max(0, kmax - len(r)))][:kmax])
        for m, f in scorers.items():
            s = np.asarray(f(i), float).copy(); s[given] = -np.inf
            order = [j for j in np.argsort(-s, kind="stable") if np.isfinite(s[j])]
            r = np.cumsum(truth[order]) / truth.sum()
            out[m].append(np.r_[r, np.ones(max(0, kmax - len(r)))][:kmax])
    return {m: np.array(v) for m, v in out.items()}, np.array(idx_used)


def basket_completion(B_test: np.ndarray, rec: BasketRecommender,
                      methods=("cf", "arm", "popularity")):
    """Hide each hazard of each test basket in turn; return {method: array of ranks (1 = top)}."""
    res = {m: [] for m in methods}
    for b in B_test:
        on = np.where(b > 0)[0]
        if len(on) < 2:
            continue
        for h in on:
            given = np.array([o for o in on if o != h])
            for m in methods:
                order = rec.rank(given, m)
                res[m].append(int(np.where(order == h)[0][0]) + 1)
    return {m: np.array(v) for m, v in res.items()}


def block_bootstrap_ci(values: np.ndarray, groups: np.ndarray, stat=np.mean, nboot: int = 1000,
                       alpha: float = .05, seed: int = 0):
    """Percentile CI resampling whole groups (e.g. years) with replacement."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups); by = {g: values[groups == g] for g in ug}
    boots = []
    for _ in range(nboot):
        pick = rng.choice(ug, len(ug), replace=True)
        boots.append(stat(np.concatenate([by[g] for g in pick])))
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return stat(values), lo, hi


def auc_by_hazard(Y: np.ndarray, P: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """ROC-AUC of the probabilities P against the outcomes Y (time × hazard) on the days of `mask`, one per hazard;
    NaN for a hazard that never or always occurs on those days."""
    out = []
    for j in range(Y.shape[1]):
        y = Y[mask, j]
        out.append(roc_auc_score(y, P[mask, j]) if 0 < y.sum() < len(y) else np.nan)
    return np.array(out)
