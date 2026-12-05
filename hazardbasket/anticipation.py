"""Step 6 · Anticipation and unusual combinations (modules C, D, E): the onset recommender (popularity, ARM,
item-CF) with its surprise score, the next-day logistic model and month-adjusted odds ratios."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class BasketRecommender:
    """Recommender of hazards from baskets: scores the hazards that may join the hazards seen.

    Parameters
    ----------
    min_items : int, default 2
        Baskets with fewer hazards are left out of the fit.

    Attributes
    ----------
    pop_ : ndarray, shape (hazard,)
        Share of the baskets with each hazard (popularity).
    cond_ : ndarray, shape (hazard, hazard)
        P(j | i), association-rule confidence.
    cos_ : ndarray, shape (hazard, hazard)
        Item–item cosine.

    Examples
    --------
    >>> rec = BasketRecommender().fit(B_train)
    >>> rec.rank([names.index("HEAVYRAIN")], "cf")[:3]          # the three hazards most likely to join"""

    def __init__(self, min_items: int = 2):
        self.min_items = min_items

    def fit(self, B: np.ndarray, months: np.ndarray | None = None):
        """Learn popularity, co-occurrence, P(j | i) and item cosine from the baskets.

        Parameters
        ----------
        B : ndarray, shape (basket, hazard)
            0/1 baskets.
        months : ndarray, optional
            Not used.

        Returns
        -------
        BasketRecommender
            The fitted recommender."""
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
        """Score of every hazard given the hazards seen.

        Parameters
        ----------
        given : int or list of int
            Indices of the hazards seen.
        method : {'cf', 'arm', 'popularity'}, default 'cf'
            'cf': sum of the item cosines with the hazards seen; 'arm': mean of P(j | i) over them; 'popularity': the
            training frequency.

        Returns
        -------
        ndarray, shape (hazard,)
            Higher is more likely; the hazards seen get -inf."""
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
        """The hazards not seen, best first.

        Parameters
        ----------
        given : int or list of int
            Indices of the hazards seen.
        method : {'cf', 'arm', 'popularity'}, default 'cf'
            See `scores`.

        Returns
        -------
        ndarray of int
            Hazard indices in decreasing score."""
        s = self.scores(given, method)
        return np.array([j for j in np.argsort(-s) if np.isfinite(s[j])])

    def surprise(self, basket: np.ndarray, min_items: int = 3) -> float:
        """Surprise of a basket: how unusual its combination is, given the training baskets.

        The mean over the hazards h of the basket of −log P(h | the other hazards), with P from the smoothed confidence
        (n_ih + 0.5) / (n_i + 1).

        Parameters
        ----------
        basket : array_like, shape (hazard,)
            0/1 basket.
        min_items : int, default 3
            Baskets with fewer hazards get NaN.

        Returns
        -------
        float
            Higher is more unusual."""
        on = np.where(np.asarray(basket) > 0)[0]
        if len(on) < min_items:
            return np.nan
        return float(np.mean([-np.log(np.mean([self.cond_smooth_[o, h] for o in on if o != h]))
                              for h in on]))


def design(X: np.ndarray, months: np.ndarray, lags: int = 3, use_items: bool = True,
           own_only: int | None = None) -> np.ndarray:
    """Features of the next-day model at day t: the month and the hazards of the last days.

    Parameters
    ----------
    X : ndarray, shape (time, hazard)
        0/1 daily hazards.
    months : ndarray of int, shape (time,)
        Month (1–12) of each day.
    lags : int, default 3
        Hazards on days t, t-1, ..., t-lags+1.
    use_items : bool, default True
        False keeps the month only (climatology).
    own_only : int, optional
        Keep only the lags of this hazard (persistence).

    Returns
    -------
    ndarray, shape (time, 12 + lags × hazards)
        Month one-hot, then the lagged hazards."""
    cols = [np.eye(12)[months - 1]]
    if use_items:
        for l in range(lags):
            Xl = np.roll(X, l, axis=0)
            cols.append(Xl[:, [own_only]] if own_only is not None else Xl)
    return np.hstack(cols)


class NextDayModel:
    """Next-day model: one logistic regression per hazard, P(hazard j on day t+1 | features at t).

    Parameters
    ----------
    lags : int, default 3
        Days of hazards in the features (see `design`).
    C : float, default 1
        Inverse L2 penalty of the logistic regressions.
    mode : {'full', 'persistence', 'climatology'}, default 'full'
        Features: all hazards of the last days and the month; the hazard's own lags and the month; the month only."""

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
        """Fit one logistic regression per hazard on the training days.

        A hazard that never (or always) occurs on the training days gets a constant probability equal to its training
        frequency, so that rare hazards do not stop the fit. ``tol = 1e-8``: scikit-learn's default (1e-4) stops lbfgs
        early, which shifts the probabilities by up to 0.02.

        Parameters
        ----------
        X : ndarray, shape (time, hazard)
            0/1 daily hazards.
        months : ndarray of int, shape (time,)
            Month of each day.
        train_mask : ndarray of bool, shape (time,)
            Training days; a sample is used when both day t and day t+1 are training days.

        Returns
        -------
        NextDayModel
            The fitted model."""
        X = np.asarray(X); Y = np.roll(X, -1, axis=0)
        ok = train_mask & np.roll(train_mask, -1)       # the target day must be a training day too
        ok[:self.lags] = False; ok[-1] = False
        self.models_ = []
        for j in range(X.shape[1]):
            y = Y[ok, j]
            if np.unique(y).size < 2:
                self.models_.append(float(y.mean()) if y.size else 0.0)
            else:
                lr = LogisticRegression(max_iter=3000, C=self.C, tol=1e-8)
                self.models_.append(lr.fit(self._F(X, months, j)[ok], y))
        return self

    def predict_proba(self, X, months) -> np.ndarray:
        """Probability of each hazard on the next day.

        Parameters
        ----------
        X : ndarray, shape (time, hazard)
            0/1 daily hazards.
        months : ndarray of int, shape (time,)
            Month of each day.

        Returns
        -------
        ndarray, shape (time, hazard)
            P[t, j] = probability of hazard j on day t+1."""
        X = np.asarray(X)
        return np.column_stack([np.full(len(X), m) if isinstance(m, float)
                                else m.predict_proba(self._F(X, months, j))[:, 1]
                                for j, m in enumerate(self.models_)])


def odds_ratio_matrix(X: np.ndarray, months: np.ndarray, train_mask: np.ndarray, C: float = 1e4) -> np.ndarray:
    """Odds ratios of tomorrow's hazards given today's, adjusted for the month and the other hazards.

    OR[i, j] is the multiplicative change in the odds of hazard j tomorrow when hazard i occurs today. The regressions
    are fitted almost without penalty (C = 1e4) so that the odds ratios can be read; the prediction model
    (`NextDayModel`) keeps C = 1.

    Parameters
    ----------
    X : ndarray, shape (time, hazard)
        0/1 daily hazards.
    months : ndarray of int, shape (time,)
        Month of each day.
    train_mask : ndarray of bool, shape (time,)
        Training days.
    C : float, default 1e4
        Inverse L2 penalty.

    Returns
    -------
    ndarray, shape (hazard, hazard)
        Rows: today; columns: tomorrow. A column is NaN when its hazard never (or always) occurs on the training
        days."""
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
