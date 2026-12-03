"""HazardBasket quick start: the whole workflow on a synthetic climate whose links are known (no download needed).

Four hazards H1, H2, H3, H4 come in spells and share one seasonal cycle, so that they meet more often than independence
predicts even where they are unrelated. Two links are planted: H2 is switched on with H1 on the same day, and H4
on the day after H3. The workflow should find these two links, and only these, against the year-shuffle reference.

    python examples/quickstart.py          # about 10 s
"""
import numpy as np
import pandas as pd

import hazardbasket as hb

rng = np.random.default_rng(1)
NY = 40                                               # 30 training years, 10 test years
days = pd.date_range("1981-01-01", "2020-12-31")
days = days[~((days.month == 2) & (days.day == 29))]  # 365-day years
years, months, doy = days.year.values, days.month.values, hb.doy365(days)


def markov(pi, rho=0.6):
    """0/1 series with seasonal probability pi[t] and day-to-day persistence rho."""
    x = np.zeros(len(pi), bool)
    u = rng.random(len(pi))
    for t in range(1, len(pi)):
        x[t] = u[t] < (pi[t] + rho * (1 - pi[t]) if x[t - 1] else pi[t] * (1 - rho))
    return x


season = 0.10 * (1 + 0.8 * np.cos(2 * np.pi * (doy - 200) / 365))   # all hazards peak in summer
X = np.column_stack([markov(season) for _ in range(4)])
X[:, 1] |= X[:, 0] & (rng.random(len(X)) < 0.3)                       # H2 with H1 (same day)
X[1:, 3] |= X[:-1, 2] & (rng.random(len(X) - 1) < 0.3)                 # H4 the day after H3
names = ["H1", "H2", "H3", "H4"]
items = pd.DataFrame(X.astype(int), index=days, columns=names)
train = years <= 2010

# 1. Which hazards occur together? Lift of every pair against the year-shuffle reference (training years).
pairs = hb.pair_table(X[train].astype(float), names, years[train], nperm=200)
print("Same-day pairs (q < 0.05: coupled beyond season and persistence)")
print(pairs[["A", "B", "lift", "q"]].rename(columns={"A": "hazard", "B": "with"}).round(3).to_string(index=False), "\n")

# 2. What follows what? Lagged lift: j on any of the next three days after i.
Xt = X[train].astype(float)
L3 = hb.lift_matrix(Xt, hb.lagged(Xt, 1, 3))
print("Lagged lift, H3 -> H4:", round(L3[2, 3], 2), "  H4 -> H3:", round(L3[3, 2], 2))

# 3. Adjusted odds ratio of a next-day link (month and the other hazards of the day held fixed).
OR = hb.odds_ratio_matrix(X.astype(float), months, train)
print("Adjusted odds ratio, H3 -> H4:", round(OR[2, 3], 2), "  H1 -> H4:", round(OR[0, 3], 2), "\n")

# 4. Does knowing the other hazards help anticipate tomorrow? Nested models, AUC in the test years.
Y = np.roll(X, -1, axis=0).astype(float)
test = ~train & np.roll(~train, -1)
auc = {m: hb.auc_by_hazard(Y, hb.NextDayModel(mode=m).fit(X.astype(float), months, train)
                           .predict_proba(X.astype(float), months), test)
       for m in ("climatology", "persistence", "full")}
print("Next-day AUC in the test years")
print(pd.DataFrame(auc, index=names).round(3).to_string(), "\n")

# 5. Baskets: 5-day windows, and the most unusual baskets given the training years.
B = hb.fixed_windows(items, 5)
rec = hb.BasketRecommender().fit(B[names].values[B.index.year <= 2010])
S = pd.Series([rec.surprise(b) for b in B[names].values], index=B.index).dropna()
top = S.sort_values(ascending=False).head(3)
print("Baskets with at least three hazards:", len(S), "; the most surprising:")
for start, s in top.items():
    print(" ", start.date(), round(s, 2), "+".join(n for n in names if B.loc[start, n]))
