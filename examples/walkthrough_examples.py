"""Hand-checkable toy examples for the core of HazardBasket (companion to CODE_WALKTHROUGH.docx).

Every example uses data small enough to compute by hand; the expected value is written next to the package result
and asserted. Run from the project root:   .venv/bin/python paper_gmd/walkthrough_examples.py
"""
import numpy as np
import pandas as pd

import hazardbasket as hb
from hazardbasket.anticipation import design

np.set_printoptions(precision=3, suppress=True)
ok = lambda name, got, exp, tol=1e-9: print(f"[{'PASS' if np.allclose(got, exp, atol=tol, equal_nan=True) else 'FAIL'}] {name}: "
                                           f"package = {np.round(got, 4).tolist()}  expected = {np.round(exp, 4).tolist()}")

# ---------------------------------------------------------------- E1 lift and confidence (Sect. 3.3.1)
# 10 days; A on days 0-3, B on days 2-5 -> P(A) = 0.4, P(B) = 0.4, P(A and B) = 0.2 -> lift = 0.2 / 0.16 = 1.25
A = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0]); B = np.array([0, 0, 1, 1, 1, 1, 0, 0, 0, 0])
X = np.column_stack([A, B])
ok("E1 lift(A,B)", hb.lift_matrix(X)[0, 1], 1.25)
ok("E1 lift(A,A) = 1/P(A)", hb.lift_matrix(X)[0, 0], 2.5)
T = hb.pair_table(X, ["A", "B"], np.repeat([2001, 2002], 5), nperm=50)
ok("E1 confidence P(B|A) = 2/4", T.conf_AB[0], 0.5)

# ---------------------------------------------------------------- E2 lagged indicator (Sect. 3.3.1)
# hazard on day 4 only; lag 1..3 -> the indicator is on at days 1, 2, 3 (days whose next 3 days contain day 4)
x = np.zeros((8, 1), int); x[4] = 1
ok("E2 lagged(1..3)", hb.lagged(x, 1, 3)[:, 0], [0, 1, 1, 1, 0, 0, 0, 0])

# ---------------------------------------------------------------- E3 year shuffle (Sect. 3.3.1)
# 3 years x 4 days. Each column keeps whole years (as blocks) but in a random order of years.
years = np.repeat([1, 2, 3], 4)
X3 = np.column_stack([np.r_[1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1], np.r_[0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0]])
S3 = hb.cooccurrence.year_shuffle(X3, years, np.random.default_rng(0))
blocks = lambda col: sorted(tuple(col[years == y]) for y in (1, 2, 3))
print("E3 original column 0 by year:", [X3[years == y, 0].tolist() for y in (1, 2, 3)])
print("E3 shuffled column 0 by year:", [S3[years == y, 0].tolist() for y in (1, 2, 3)])
ok("E3 same set of year-blocks (col 0)", float(blocks(X3[:, 0]) == blocks(S3[:, 0])), 1.0)
ok("E3 same set of year-blocks (col 1)", float(blocks(X3[:, 1]) == blocks(S3[:, 1])), 1.0)

# ---------------------------------------------------------------- E4 permutation p-value (Sect. 3.3.1)
# p = (1 + number of surrogates with lift* >= observed) / (M + 1): recompute it by hand with the same seed
yrs = np.repeat(np.arange(10), 20); rng = np.random.default_rng(1)
Xp = (rng.random((200, 2)) < .3).astype(int); Xp[:, 1] |= Xp[:, 0] * (rng.random(200) < .5)
obs, p = hb.permutation_pvalues(hb.lift_matrix, Xp, yrs, nperm=99, seed=7)
r = np.random.default_rng(7); cnt = sum(hb.lift_matrix(hb.cooccurrence.year_shuffle(Xp, yrs, r))[0, 1] >= obs[0, 1] for _ in range(99))
ok("E4 p-value", p[0, 1], (1 + cnt) / 100)

# ---------------------------------------------------------------- E5 Benjamini-Hochberg (Sect. 3.3.1)
# sorted p 0.01, 0.03, 0.04, 0.20 (m = 4): p*m/rank = 0.04, 0.06, 0.0533, 0.20; running minimum from the top
# -> q = 0.04, 0.0533, 0.0533, 0.20 (returned in the original order); NaN is ignored and stays NaN
ok("E5 BH q", hb.bh_fdr(np.array([0.01, 0.04, 0.03, 0.20, np.nan])), [0.04, 0.16 / 3, 0.16 / 3, 0.20, np.nan])

# ---------------------------------------------------------------- E6 baskets (Sect. 3.2)
idx = pd.date_range("2001-01-01", periods=10)
it = pd.DataFrame({"H1": [1, 0, 0, 0, 0, 0, 1, 1, 0, 0], "H2": [0, 0, 1, 0, 0, 0, 0, 0, 0, 1]}, index=idx)
W = hb.fixed_windows(it, 5)
ok("E6 fixed 5-day windows H1", W.H1.values, [1, 1]); ok("E6 fixed 5-day windows H2", W.H2.values, [1, 1])
E = hb.declustered_events(it, gap=1)
# active days 0, 2, 6, 7, 9: day 0 and 2 are 1 quiet day apart -> one episode (0-2); 6-7 and 9 likewise (6-9)
ok("E6 declustered episode starts (day index)", np.searchsorted(idx, E.index), [0, 6])
ok("E6 declustered episode lengths", E.length.values, [3, 4])

# ---------------------------------------------------------------- E7 recommender (Sects. 3.3.2, 3.4.1, 3.5)
# 5 baskets x 3 hazards; the last basket has a single hazard and is dropped (min_items = 2)
Bk = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0, 0]])
rec = hb.BasketRecommender().fit(Bk)
# remaining 4 baskets: counts n0 = 3, n1 = 3, n2 = 2; co-counts n01 = 2, n02 = 1, n12 = 1
ok("E7 popularity (frequency among multi-hazard baskets)", rec.pop_, [3 / 4, 3 / 4, 2 / 4])
ok("E7 P(1|0) = n01/n0", rec.cond_[0, 1], 2 / 3)
ok("E7 cosine(0,1) = n01/sqrt(n0 n1)", rec.cos_[0, 1], 2 / 3)
ok("E7 cosine(0,2) = n02/sqrt(n0 n2)", rec.cos_[0, 2], 1 / np.sqrt(6))
ok("E7 ARM scores given {0}", rec.scores([0], "arm")[1:], [2 / 3, 1 / 3])
print("E7 ranking given {0} (ARM):", rec.rank([0], "arm").tolist(), "  expected [1, 2]")
# surprise of {0,1,2}: P~(h|i) = (n_ih + .5)/(n_i + 1); S = mean_h -log(mean_{i!=h} P~(h|i))
Pt = lambda h, i: (rec.co_[i, h] + .5) / (rec.co_[i, i] + 1)
S_hand = np.mean([-np.log(np.mean([Pt(h, i) for i in range(3) if i != h])) for h in range(3)])
ok("E7 surprise of {0,1,2}", rec.surprise(np.array([1, 1, 1])), S_hand)

# ---------------------------------------------------------------- E8 next-day design matrix (Sect. 3.4.2)
Xd = np.array([[1, 0], [0, 1], [1, 1], [0, 0]]); months = np.array([1, 1, 2, 2])
F = design(Xd, months, lags=2)
# row t = [12 month dummies | hazards on t | hazards on t-1]; row 2: month 2, today (1,1), yesterday (0,1)
ok("E8 design row t=2 (month 2, X_t, X_t-1)", F[2], np.r_[np.eye(12)[1], [1, 1], [0, 1]])
Fp = design(Xd, months, lags=2, own_only=0)
ok("E8 persistence design row t=2 (own lags of hazard 0)", Fp[2, 12:], [1, 0])

# ---------------------------------------------------------------- E9 onset recall@k (Sects. 3.2, 4.2)
# 3 hazards; day 0 has hazard 0; in days 1..2 hazards 1 and 2 occur -> target {1, 2}
Xo = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
R, used = hb.onset_recall_curves(Xo, np.array([True, False, False, False]), rec, methods=("arm",), horizon=2, kmax=2)
# ARM ranks hazard 1 then 2 -> recall@1 = 1/2, recall@2 = 2/2
ok("E9 recall@1, recall@2", R["arm"][0], [0.5, 1.0])

# ---------------------------------------------------------------- E10 year-block bootstrap (Sect. 4.2)
vals = np.array([1., 1, 3, 3]); grp = np.array([2001, 2001, 2002, 2002])
est, lo, hi = hb.block_bootstrap_ci(vals, grp, nboot=2000)
# resampling whole years gives means 1 (both 2001), 2 (one of each) or 3 (both 2002) -> 2.5-97.5 % = [1, 3]
ok("E10 estimate and interval", [est, lo, hi], [2.0, 1.0, 3.0])

# ---------------------------------------------------------------- E11 calendar-day threshold (Sect. 3.1)
# x = calendar day itself over 2 years; the pool for day 1 with w = 2 is days 364, 365, 1, 2, 3 (wrap-around)
t2 = pd.date_range("2001-01-01", "2002-12-31"); t2 = t2[~((t2.month == 2) & (t2.day == 29))]
doy = np.tile(np.arange(1, 366), 2); xs = doy.astype(float)
thr = hb.hazards.seasonal_threshold(xs, doy, np.ones(len(xs), bool), 50, 2)
ok("E11 median threshold on day 1 (pool 364,365,1,2,3 -> median 3)", thr[0], 3.0)
ok("E11 median threshold on day 100 (pool 98..102 -> 100)", thr[99], 100.0)
thr_g = hb.seasonal_threshold_grid(xs[:, None], doy, np.ones(len(xs), bool), 50, 2)[:, 0]
ok("E11 grid version equals station version", thr_g[[0, 99]], thr[[0, 99]])

# ---------------------------------------------------------------- E12 trailing sums with gaps (Sect. 3.1)
pr = np.array([1., 1, 1, 1, 1, np.nan, 1, 1, 1, 1])[:, None]
ok("E12 5-day sum (one gap of 5 -> scaled 4*5/4 = 5; first 4 days undefined)", hb.hazards._rolling_sum(pr, 5)[:, 0],
   [np.nan] * 4 + [5, 5, 5, 5, 5, 5])

# ---------------------------------------------------------------- E13 grid lift equals station lift (Sect. 3.6)
Hg = (np.random.default_rng(3).random((300, 4, 3)) < .2)
diff = np.abs(hb.lift_per_cell(Hg) - np.stack([hb.lift_matrix(Hg[:, c, :].astype(int)) for c in range(4)])).max()
ok("E13 lift_per_cell == lift_matrix in every cell (max |difference|)", diff, 0.0, 1e-5)
