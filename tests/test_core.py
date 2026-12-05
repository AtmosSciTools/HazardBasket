import numpy as np
import pandas as pd
import pytest

from hazardbasket import (BasketRecommender, bh_fdr, declustered_events, fixed_windows, lagged,
                         lift_matrix)
import hazardbasket as hb
from hazardbasket.cooccurrence import year_shuffle


def test_lift_independent_is_one():
    rng = np.random.default_rng(0)
    X = (rng.random((200000, 2)) < [.1, .2]).astype(float)
    L = lift_matrix(X)
    assert abs(L[0, 1] - 1) < 0.05


def test_lift_identical_items():
    X = np.array([[1, 1], [0, 0], [0, 0], [0, 0]], float)
    assert lift_matrix(X)[0, 1] == 4


def test_lagged_window():
    X = np.zeros((6, 1)); X[3, 0] = 1
    f = lagged(X, 1, 2)[:, 0]
    assert list(f) == [0, 1, 1, 0, 0, 0]


def test_year_shuffle_keeps_marginals():
    years = np.repeat(np.arange(2000, 2010), 365)
    rng = np.random.default_rng(1)
    X = (rng.random((len(years), 3)) < .1).astype(float)
    Xs = year_shuffle(X, years, rng)
    assert np.allclose(X.sum(0), Xs.sum(0))


def test_bh_monotone():
    q = bh_fdr(np.array([.01, .04, .03, .5]))
    assert np.all(q <= 1) and q[0] <= q[1]


def test_recommender_prefers_cooccurring():
    B = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]], float)
    rec = BasketRecommender().fit(B)
    assert rec.rank([0], "cf")[0] == 1
    assert rec.rank([0], "arm")[0] == 1


def test_baskets():
    idx = pd.date_range("2001-01-01", periods=10)
    it = pd.DataFrame({"A": [1, 0, 0, 0, 1, 1, 0, 0, 0, 0], "B": [0, 1, 0, 0, 0, 0, 0, 0, 0, 1]}, index=idx)
    fw = fixed_windows(it, 5)
    assert fw[["A", "B"]].values.tolist() == [[1, 1], [1, 1]]
    ev = declustered_events(it, gap=1)
    assert len(ev) == 3 and ev.length.tolist() == [2, 2, 1]


def test_grid_items_frequencies():
    rng = np.random.default_rng(0)
    t = pd.date_range("1991-01-01", "2000-12-31"); t = t[~((t.month == 2) & (t.day == 29))]
    T, C = len(t), 3
    arrs = {"precip": rng.gamma(.5, 6, (T, C)).astype("float32"),
            "tmax": rng.normal(20, 5, (T, C)).astype("float32"), "tmin": rng.normal(10, 5, (T, C)).astype("float32"),
            "rh": rng.normal(70, 10, (T, C)).astype("float32"), "rhmin": rng.normal(50, 10, (T, C)).astype("float32"),
            "rad": rng.gamma(4, 3, (T, C)).astype("float32")}
    H = hb.build_hazards(arrs, hb.Thresholds(base=(1991, 2000)), time=t)
    names = hb.available_items(arrs)
    assert H.shape == (T, C, len(names)) and len(names) == 9
    f = dict(zip(names, H.mean((0, 1))))
    for h in ("WARMDAY", "WARMNIGHT", "COLDNIGHT", "HUMID", "DRYAIR", "LOWSUN"):
        assert abs(f[h] - .10) < .02, (h, f[h])


def test_rel_humidity():
    from hazardbasket.prepare import rel_humidity
    assert abs(rel_humidity(np.array(20.), np.array(20.)) - 100) < 1e-6
    assert 40 < rel_humidity(np.array(30.), np.array(15.)) < 45


def test_rolling_sum_gaps():
    from hazardbasket.hazards import _rolling_sum
    x = np.ones((10, 1)); x[3, 0] = np.nan
    r = _rolling_sum(x, 5)[:, 0]
    assert np.isnan(r[3]) and abs(r[4] - 5) < 1e-9          # 1 of 5 missing -> scaled to 5
    x[4, 0] = np.nan
    assert np.isnan(_rolling_sum(x, 5)[5, 0])               # 2 of 5 missing -> NaN


def test_nanpercentile0_matches_numpy():
    from hazardbasket.hazards import nanpercentile0
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 30))
    x[rng.random(x.shape) < .3] = np.nan
    x[:, 0] = np.nan                       # all-missing column
    x[:199, 1] = np.nan                    # one valid value
    for q in (10, 50, 90, 95):
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore")
            ref = np.nanpercentile(x, q, axis=0)
        np.testing.assert_allclose(nanpercentile0(x, q), ref, equal_nan=True)


def test_next_day_model_rare_hazard():
    rng = np.random.default_rng(0)
    X = (rng.random((800, 3)) < .2).astype(float); X[:602, 2] = 0     # hazard 2 absent from training targets
    months = np.tile(np.arange(1, 13).repeat(30), 3)[:800]
    tr = np.arange(800) < 600
    import hazardbasket as hb
    P = hb.NextDayModel(mode="full").fit(X, months, tr).predict_proba(X, months)
    assert P.shape == (800, 3) and np.allclose(P[:, 2], 0)
    OR = hb.odds_ratio_matrix(X, months, tr)
    assert np.isnan(OR[:, 2]).all() and np.isfinite(OR[:, :2]).all()


def test_onset_baselines():
    # climatology: a hazard that always follows an onset by 2 days ranks first; persistence: yesterday's hazard ranks first
    rng = np.random.default_rng(0); T = 730
    X = (rng.random((T, 4)) < .05).astype(float)
    on = np.where(X[:, 0] > 0)[0]; on = on[on + 2 < T]; X[on + 2, 3] = 1; X[on, 3] = 0
    months = np.tile(np.minimum(np.arange(365) // 31 + 1, 12), 2)              # 12 rough months, 2 years
    train = np.arange(T) < 365
    rec = BasketRecommender().fit(X[train])
    sc = hb.onset_baselines(X, months, train, rec.pop_, horizon=4)
    t = on[(on > 365) & (on < T - 5)][0]
    assert np.argmax(np.where(X[t] > 0, -1, sc["climatology"](t))) == 3
    assert np.all((sc["climatology"](t) >= 0) & (sc["climatology"](t) <= 1))
    t2 = 400; X2 = X.copy(); X2[t2 - 1] = [0, 1, 0, 0]
    sc2 = hb.onset_baselines(X2, months, train, rec.pop_)
    assert np.argmax(sc2["persistence"](t2)) == 1
    R, used = hb.onset_recall_curves(X, ~train, rec, scorers=sc)
    assert R["climatology"].shape == R["arm"].shape and np.all(np.diff(R["climatology"], axis=1) >= 0)


def test_arm_lag_rules_by_hand():
    # conf[i, j] = P(j new within the horizon | i today, j not today), counted day by day
    rng = np.random.default_rng(3)
    X = (rng.random((400, 4)) < .2).astype(float); H = 4; train = np.arange(400) < 300
    conf = hb.arm_lag_rules(X, train, H)
    for i in range(4):
        for j in range(4):
            if i == j:
                assert conf[i, j] == 0; continue
            num = den = 0
            for t in np.flatnonzero(train):
                if X[t, i] and not X[t, j]:
                    den += 1; num += X[t + 1:t + 1 + H, j].any()
            assert np.isclose(conf[i, j], num / max(den, 1))
    # the scorer averages the rows of the hazards seen on day t (Eq. 12)
    t = int(np.flatnonzero(X.sum(1) >= 2)[0])
    assert np.allclose(hb.arm_lag_scorer(X, conf)(t), conf[np.flatnonzero(X[t])].mean(0))


def test_arm_lag_matches_lagged():
    # same rules as the paper notebooks build them with hb.lagged
    rng = np.random.default_rng(4)
    X = (rng.random((300, 5)) < .15).astype(float); train = np.ones(300, bool)
    NEWJ = hb.lagged(X, 1, 4) * (1 - X)
    ref = (X.T @ NEWJ) / np.maximum(X.T @ (1 - X), 1); np.fill_diagonal(ref, 0)
    assert np.allclose(hb.arm_lag_rules(X, train, 4), ref)


def _station(years=range(2001, 2011)):
    t = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31")
    t = t[~((t.month == 2) & (t.day == 29))]
    rng = np.random.default_rng(0)
    return pd.DataFrame({c: rng.gamma(1, 5, len(t)) for c in hb.hazards.STATION_COLUMNS}, index=t)


def test_build_hazards_uses_the_columns_given():
    th = hb.Thresholds(base=(2001, 2010))
    full = hb.build_hazards(_station(), th)
    assert list(full.columns) == hb.ORDER                        # all eight variables: every hazard
    df = _station()[["pr", "tmax", "tmin"]]                      # three columns only
    with pytest.warns(UserWarning, match="hazards not built: .*HUMID"):
        items = hb.build_hazards(df, th)
    assert list(items.columns) == ["WARMDAY", "WARMNIGHT", "COLDNIGHT", "HEAVYRAIN", "WET5", "DRY30"]
    assert (items == full[items.columns]).all().all()            # the same hazards as from the full table
    df = _station(); df["gust"] = np.nan                         # a column of NaN counts as missing
    with pytest.warns(UserWarning, match="GUST"):
        assert "GUST" not in hb.build_hazards(df, th).columns
    with pytest.raises(ValueError, match="none of the columns"):
        hb.build_hazards(_station().rename(columns=str.upper), th)


def test_build_hazards_station_equals_one_cell_grid():
    df, th = _station(), hb.Thresholds(base=(2001, 2010))
    arrs = {hb.hazards.VARIABLE_OF_COLUMN.get(c, c): df[c].to_numpy()[:, None] for c in df}
    grid = hb.build_hazards(arrs, th, time=df.index)
    assert np.array_equal(grid[:, 0, :].astype(int), hb.build_hazards(df, th).values)
    assert hb.available_items(arrs) == hb.ORDER


def test_build_hazards_checks_base_years():
    df = _station()
    with pytest.raises(ValueError, match="outside the data"):
        hb.build_hazards(df, hb.Thresholds(base=(1981, 1990)))
    with pytest.warns(UserWarning, match="cover 5 of the 10 base years"):
        hb.build_hazards(df, hb.Thresholds(base=(2006, 2015)))
    with_29feb = _station().reindex(pd.date_range("2001-01-01", "2010-12-31"))   # 29 February is dropped by the builder
    assert hb.build_hazards(with_29feb, hb.Thresholds(base=(2001, 2010))).equals(
        hb.build_hazards(df, hb.Thresholds(base=(2001, 2010))))


def test_build_hazards_xarray_grid():
    xr = pytest.importorskip("xarray")
    df, th = _station(), hb.Thresholds(base=(2001, 2010))
    ds = xr.Dataset({c: (("time", "lat", "lon"), np.repeat(df[c].values[:, None, None], 2, 1).repeat(3, 2))
                     for c in df}, coords={"time": df.index, "lat": [35.0, 36.0], "lon": [139.0, 140.0, 141.0]})
    for c in ds.data_vars:
        ds[c][:, 1, 2] = np.nan                                    # a sea cell
    H = hb.build_hazards(ds, th)
    assert H.dims == ("time", "lat", "lon", "hazard") and list(H.hazard.values) == hb.ORDER
    assert (H[:, 0, 1].values == hb.build_hazards(df, th).values).all() and int(H[:, 1, 2].sum()) == 0
