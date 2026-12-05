"""Step 6 · Anticipation and unusual combinations (modules C, D, E): the onset recommender (popularity, ARM,
item-CF) with its surprise score, the next-day logistic model and month-adjusted odds ratios."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

class BasketRecommender:
    """Fit on a basket x hazard 0/1 matrix; score candidate hazards given observed ones."""

    def __init__(self, min_items: int = 2):
        self.min_items = min_items

    def fit(self, B: np.ndarray, months: np.ndarray | None = None):
        """Learn popularity, co-occurrence, P(j | i) and item cosine from the baskets B (basket × hazard 0/1)
        that hold at least `min_items` hazards. `months` is not used."""
        B = np.asarray(B, float)
        B = B[B.sum(1) >= self.min_items]
        self.n = B.shape[1]
        self.pop_ = B.mean(0)
        self.co_ = B.T @ B
        diag = np.maximum(np.diag(self.co_), 1)
        self.cond_ = self.co_ / diag[:, None]                       # P(j | i)
        nrm = B / np.maximum(np.linalg.norm(B, axis=0), 1e-12)
        self.cos_ = nrm.T @ nrm                                      # item-item cosine
        self.cond_smooth_ = (self.co_ + .5) / (np.diag(self.co_)[:, None] + 1)   # for surprise: (n_ih+0.5)/(n_i+1)
        return self

    def scores(self, given, method: str = "cf") -> np.ndarray:
        """Score of every hazard given the hazards `given` (indices): 'cf' sum of item cosines, 'arm' mean of
        P(j | i), 'popularity' training frequency. Hazards in `given` get -inf."""
        given = np.atleast_1d(np.asarray(given, int))
        if method == "popularity":
            s = self.pop_.copy()
        elif method == "arm":
            s = self.cond_[given].mean(0)
        elif method == "cf":
            s = self.cos_[given].sum(0)
        else:
            raise ValueError(method)
        s = s.astype(float); s[given] = -np.inf
        return s

    def rank(self, given, method: str = "cf") -> np.ndarray:
        """Indices of the hazards not in `given`, best first (see `scores`)."""
        s = self.scores(given, method)
        return np.array([j for j in np.argsort(-s) if np.isfinite(s[j])])

    def surprise(self, basket: np.ndarray, min_items: int = 3) -> float:
        """Mean over hazards h in the basket of -log P(h | other hazards) (ARM, smoothed).
        High = an unusual combination given the training history."""
        on = np.where(np.asarray(basket) > 0)[0]
        if len(on) < min_items:
            return np.nan
        return float(np.mean([-np.log(np.mean([self.cond_smooth_[o, h] for o in on if o != h]))
                              for h in on]))


def design(X: np.ndarray, months: np.ndarray, lags: int = 3, use_items: bool = True,
           own_only: int | None = None) -> np.ndarray:
    """Features at day t: month one-hot + hazards on t, t-1, ..., t-lags+1.
    own_only=j keeps only hazard j's own lags (persistence baseline)."""
    cols = [np.eye(12)[months - 1]]
    if use_items:
        for l in range(lags):
            Xl = np.roll(X, l, axis=0)
            cols.append(Xl[:, [own_only]] if own_only is not None else Xl)
    return np.hstack(cols)


class NextDayModel:
    """One logistic model per hazard: P(hazard_j on t+1 | features at t)."""

    def __init__(self, lags: int = 3, C: float = 1.0, mode: str = "full"):
        assert mode in ("climatology", "persistence", "full")
        self.lags, self.C, self.mode = lags, C, mode

    def _F(self, X, months, j):
        if self.mode == "climatology":
            return design(X, months, use_items=False)
        if self.mode == "persistence":
            return design(X, months, self.lags, own_only=j)
        return design(X, months, self.lags)

    def fit(self, X, months, train_mask):
        """tol = 1e-8: scikit-learn's default (1e-4) stops lbfgs early, which shifts probabilities by up to 0.02.
        A hazard that never (or always) occurs in the training days gets a constant probability equal to its
        training frequency, so that rare hazards at high thresholds or in dry climates do not stop the fit."""
        X = np.asarray(X); Y = np.roll(X, -1, axis=0)
        ok = train_mask & np.roll(train_mask, -1)       # the target day must be a training day too
        ok[:self.lags] = False; ok[-1] = False
        self.models_ = []
        for j in range(X.shape[1]):
            y = Y[ok, j]
            if np.unique(y).size < 2:
                self.models_.append(float(y.mean()) if y.size else 0.0)
            else:
                self.models_.append(LogisticRegression(max_iter=3000, C=self.C, tol=1e-8).fit(self._F(X, months, j)[ok], y))
        return self

    def predict_proba(self, X, months) -> np.ndarray:
        """P[t, j] = probability of hazard j on day t+1."""
        X = np.asarray(X)
        return np.column_stack([np.full(len(X), m) if isinstance(m, float) else m.predict_proba(self._F(X, months, j))[:, 1]
                                for j, m in enumerate(self.models_)])


def odds_ratio_matrix(X: np.ndarray, months: np.ndarray, train_mask: np.ndarray, C: float = 1e4) -> np.ndarray:
    """OR[i, j] = multiplicative change in odds of hazard j tomorrow when hazard i occurs today,
    controlling for month and the other hazards today. Fitted essentially without penalty (C = 1e4) so that the
    odds ratios are interpretable; the prediction model (NextDayModel) keeps C = 1."""
    n = X.shape[1]
    F = np.hstack([np.eye(12)[months - 1], X])
    Y = np.roll(X, -1, axis=0)
    ok = train_mask & np.roll(train_mask, -1); ok[-1] = False
    OR = np.zeros((n, n))
    for j in range(n):
        if np.unique(Y[ok, j]).size < 2:          # hazard absent (or always present) in training: undefined
            OR[:, j] = np.nan
            continue
        lr = LogisticRegression(max_iter=10000, C=C, tol=1e-8).fit(F[ok], Y[ok, j])
        OR[:, j] = np.exp(lr.coef_[0, 12:])
    return OR
