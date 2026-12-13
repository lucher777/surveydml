"""Tests for PLIV, IEA paired-zone jackknife, and split-cluster warnings in surveydml."""

from __future__ import annotations

import warnings
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from surveydml import (
    SurveyDesign,
    SurveyDMLPLIV,
    SurveyDMLPLR,
    __version__,
    simulate_complex_survey,
)


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 2, 7)))


def test_pliv_reduces_identically_to_plr_when_z_equals_d():
    sim = simulate_complex_survey(n_strata=6, clusters_per_stratum=4, obs_per_cluster=15, n_pvs=3, seed=21)
    des = sim["design"]
    splits = des.cluster_stratified_kfold(n_splits=4, random_state=21)
    r_plr = SurveyDMLPLR(ml_l=_ridge(), ml_m=_ridge(), n_folds=4, random_state=21).fit_plausible_values(
        sim["Y_pvs"], sim["D"], sim["X"], des
    )
    r_pliv = SurveyDMLPLIV(ml_l=_ridge(), ml_m=_ridge(), ml_r=_ridge(), n_folds=4, random_state=21).fit_plausible_values(
        sim["Y_pvs"], sim["D"], sim["D"], sim["X"], des
    )
    assert np.isclose(r_plr.theta, r_pliv.theta, atol=1e-12)
    assert np.isclose(r_plr.se, r_pliv.se, atol=1e-12)
    assert np.isclose(r_plr.se_taylor, r_pliv.se_taylor, atol=1e-12)


def test_pliv_endogenous_recovery():
    rng = np.random.default_rng(31)
    n_strata, c_per, m = 10, 4, 25
    n_psu = n_strata * c_per
    n = n_psu * m
    strata = np.repeat(np.arange(n_strata), c_per * m)
    clusters = np.repeat(np.arange(n_psu), m)
    w = np.exp(rng.normal(0.0, 0.25, size=n))
    X = rng.normal(size=(n, 4))
    u = rng.normal(size=n)
    Z = 0.5 * X[:, 0] + rng.normal(size=n)
    D = 0.8 * Z + 0.4 * X[:, 1] + 0.9 * u + rng.normal(0.0, 0.4, size=n)
    Y = 2.0 * D + 0.6 * X[:, 2] + 1.0 * u + rng.normal(0.0, 0.5, size=n)
    des = SurveyDesign(weights=w, clusters=clusters, strata=strata)
    res_iv = SurveyDMLPLIV(ml_l=_ridge(), ml_m=_ridge(), ml_r=_ridge(), n_folds=5, random_state=31).fit(Y, D, Z, X, des)
    res_ols = SurveyDMLPLR(ml_l=_ridge(), ml_m=_ridge(), n_folds=5, random_state=31).fit(Y, D, X, des)
    assert abs(res_iv.theta - 2.0) < 0.12
    assert abs(res_ols.theta - 2.0) > 0.30


def test_iea_jrr_constructor_and_split_warning():
    rng = np.random.default_rng(41)
    n_zones = 12
    n_per = 10
    n = n_zones * 2 * n_per
    jkzone = np.repeat(np.arange(1, n_zones + 1), 2 * n_per)
    jkrep = np.tile(np.repeat([0, 1], n_per), n_zones)
    clusters = jkzone * 10 + jkrep
    w = rng.uniform(0.5, 2.5, size=n)
    des = SurveyDesign.from_iea_jrr(w, jkzone, jkrep, clusters=clusters)
    assert des.n_replicates == 2 * n_zones
    X = rng.normal(size=(n, 3))
    D = 0.5 * X[:, 0] + rng.normal(size=n)
    Y = 1.5 * D + X[:, 1] + rng.normal(size=n)
    res = SurveyDMLPLR(ml_l=_ridge(), ml_m=_ridge(), n_folds=4, random_state=41).fit(Y, D, X, des)
    assert abs(res.theta - 1.5) < 0.3
    assert res.se > 0.0 and res.se_taylor > 0.0

    # Passing unit-random splits emits a warning
    idx = np.arange(n)
    bad_splits = [(idx[idx % 2 == 0], idx[idx % 2 == 1]), (idx[idx % 2 == 1], idx[idx % 2 == 0])]
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        SurveyDMLPLR(ml_l=_ridge(), ml_m=_ridge(), n_folds=2, random_state=41).fit(Y, D, X, des, splits=bad_splits)
    assert any("PSU" in str(x.message) for x in wrec)
