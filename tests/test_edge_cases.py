"""Edge-case, contract, and mathematical-property tests for surveydml v1.0.0."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from surveydml import (
    SurveyBLP,
    SurveyDesign,
    SurveyDMLIIVM,
    SurveyDMLIRM,
    SurveyDMLPLIV,
    SurveyDMLPLR,
    SurveyGATE,
    simulate_complex_survey,
)


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 7)))


def _logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def test_vector_pliv_recovers_2d_endogenous_effects() -> None:
    """SurveyDMLPLIV recovers a 2-D vector of endogenous causal effects."""
    rng = np.random.default_rng(201)
    sim = simulate_complex_survey(n_strata=12, clusters_per_stratum=4, obs_per_cluster=20, seed=201)
    des = sim["design"]
    X = sim["X"]
    n = des.n_obs
    u1, u2 = rng.normal(size=n), rng.normal(size=n)
    Z1 = 0.4 * X[:, 0] + rng.normal(size=n)
    Z2 = -0.3 * X[:, 1] + rng.normal(size=n)
    D1 = 0.85 * Z1 + 0.7 * u1 + rng.normal(0.0, 0.4, size=n)
    D2 = 0.85 * Z2 + 0.7 * u2 + rng.normal(0.0, 0.4, size=n)
    Y = 1.8 * D1 - 1.1 * D2 + 0.5 * X[:, 2] + 0.8 * u1 + 0.8 * u2 + rng.normal(0.0, 0.5, size=n)

    res = SurveyDMLPLIV(ml_l=_ridge(), ml_m=_ridge(), ml_r=_ridge(), n_folds=4, param_names=["D1", "D2"]).fit(
        Y, np.column_stack([D1, D2]), np.column_stack([Z1, Z2]), X, des
    )
    assert res.theta_vec.shape == (2,)
    assert abs(res.theta_vec[0] - 1.8) < 0.25
    assert abs(res.theta_vec[1] + 1.1) < 0.25
    # Matrix contrast testing H0: D1 + D2 = 0 and D1 - D2 = 0.
    mp = res.to_multi_param()
    wc = mp.contrast(np.array([[1.0, 1.0], [1.0, -1.0]]))
    assert wc["wald_f"] > 10.0 and wc["p_value"] < 1e-4


def test_iivm_one_sided_noncompliance() -> None:
    """SurveyDMLIIVM supports one-sided noncompliance (always_takers=False)."""
    rng = np.random.default_rng(202)
    sim = simulate_complex_survey(n_strata=12, clusters_per_stratum=4, obs_per_cluster=20, seed=202)
    des = sim["design"]
    X = sim["X"]
    n = des.n_obs
    Z = rng.binomial(1, 0.5, size=n).astype(float)
    u = rng.normal(0.0, 0.6, size=n)
    # No always-takers: D=0 whenever Z=0.
    D = np.where(Z == 1.0, (0.5 + 0.6 * X[:, 0] + u > 0.0).astype(float), 0.0)
    Y = 1.7 * D + 0.5 * X[:, 1] + 0.8 * u + rng.normal(0.0, 0.5, size=n)
    res = SurveyDMLIIVM(
        ml_g=_ridge(), ml_m=_logit(), ml_r=_logit(), always_takers=False, n_folds=4
    ).fit(Y, D, Z, X, des)
    assert abs(res.theta - 1.7) < 0.35


@pytest.mark.parametrize("bad_method", ["invalid", "jackknife"])
def test_design_rejects_invalid_methods(bad_method: str) -> None:
    """SurveyDesign validates replicate_method, lonely_psu, chunk_size, and custom scales."""
    w = np.ones(10)
    with pytest.raises(ValueError):
        SurveyDesign(weights=w, replicate_method=bad_method)
    with pytest.raises(ValueError):
        SurveyDesign(weights=w, lonely_psu="unknown")
    with pytest.raises(ValueError):
        SurveyDesign(weights=w, chunk_size=0)
    with pytest.raises(ValueError):
        SurveyDesign(weights=w, replicate_weights=np.ones((10, 4)), replicate_method="custom")


def test_nested_cluster_ids_reused_across_strata() -> None:
    """Identical PSU labels in distinct strata are treated as distinct nested PSUs."""
    # Two strata each with PSU labels {1, 2} -> 4 nested (stratum, PSU) pairs, df = 4 - 2 = 2.
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    psu_reused = np.array([1, 1, 2, 2, 1, 1, 2, 2])
    psu_unique = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    w = np.array([1.2, 1.5, 0.9, 1.1, 2.0, 1.8, 1.4, 1.6])
    z = np.array([0.4, -0.2, 0.7, 0.1, -0.5, 0.8, -0.1, 0.3])

    d1 = SurveyDesign(weights=w, clusters=psu_reused, strata=strata)
    d2 = SurveyDesign(weights=w, clusters=psu_unique, strata=strata)
    assert d1.n_pairs == 4 and d2.n_pairs == 4
    assert d1.design_df == 2.0 and d2.design_df == 2.0
    assert abs(d1.taylor_cluster_covariance(z)[0, 0] - d2.taylor_cluster_covariance(z)[0, 0]) < 1e-15


@pytest.mark.parametrize("bad_subpop", [np.array([True, False]), np.zeros(10, dtype=bool)])
def test_domain_mask_validation(bad_subpop: np.ndarray) -> None:
    """validate_domain_mask rejects wrong length or empty masks."""
    d = SurveyDesign(weights=np.ones(10))
    with pytest.raises(ValueError):
        d.validate_domain_mask(bad_subpop)


def test_multivalued_irm_custom_baseline() -> None:
    """Multi-valued IRM supports non-zero custom baseline levels and label dictionaries."""
    sim = simulate_complex_survey(
        n_strata=10, clusters_per_stratum=4, obs_per_cluster=20,
        theta_true=1.0, treatment_type="multivalued", seed=203,
    )
    res = SurveyDMLIRM(
        ml_g=_ridge(), ml_m=_logit(), target="multi_ATE", baseline=1, n_folds=4,
        level_names={0: "A", 1: "B", 2: "C"},
    ).fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    assert res.param_names == ["A vs B", "C vs B"]
    # True effects relative to level 1 (effect 1.0): A=-1.0, C=+1.0.
    assert abs(res.theta_vec[0] + 1.0) < 0.35
    assert abs(res.theta_vec[1] - 1.0) < 0.35


def test_contrast_and_heterogeneity_validation() -> None:
    """Contrast and GATE/BLP reject malformed inputs cleanly."""
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, seed=204)
    des = sim["design"]
    res = SurveyDMLPLR(n_folds=4).fit(sim["Y"], sim["D"], sim["X"], des)
    with pytest.raises(ValueError):
        res.contrast([1.0, 2.0])
    with pytest.raises(ValueError):
        SurveyGATE().fit(res, np.zeros(des.n_obs), des)
    with pytest.raises(ValueError):
        SurveyBLP().fit(res, sim["X"][:, :2], des, modifier_names=["only_one"])


def test_fpc_certainty_stratum_zero_variance() -> None:
    """A stratum with fpc == g_h (sampling fraction 1) contributes zero Taylor variance."""
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    psu = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    # Both strata sampled with certainty (N_h == g_h == 2).
    des = SurveyDesign(weights=np.ones(8), clusters=psu, strata=strata, fpc=np.full(8, 2.0))
    z = np.arange(8, dtype=float)
    assert abs(des.taylor_cluster_covariance(z)[0, 0]) < 1e-15


@pytest.mark.parametrize("rep_method", ["fay", "sdr", "bootstrap", "taylor"])
def test_all_simulator_replicate_modes(rep_method: str) -> None:
    """simulate_complex_survey produces valid designs across all four variance engines."""
    sim = simulate_complex_survey(
        n_strata=6, clusters_per_stratum=4, obs_per_cluster=12,
        replicate_method=rep_method, fpc_multiplier=5.0, include_iv=True, seed=205,
    )
    des = sim["design"]
    res = SurveyDMLPLR(n_folds=3).fit(sim["Y"], sim["D"], sim["X"], des)
    assert np.isfinite(res.theta) and res.se > 0.0
    res_iv = SurveyDMLPLIV(n_folds=3).fit(sim["Y_iv"], sim["D_iv"], sim["Z_iv"], sim["X"], des)
    assert abs(res_iv.theta - 2.0) < 0.45


def test_calibration_and_piaac_input_validation() -> None:
    """Calibration and PIAAC constructors reject invalid inputs."""
    sim = simulate_complex_survey(n_strata=6, clusters_per_stratum=4, obs_per_cluster=10, seed=206)
    des = sim["design"]
    grp = np.where(sim["X"][:, 0] > 0, "A", "B")
    with pytest.raises(ValueError, match="missing"):
        des.calibrate_poststratify(grp, {"A": 100.0})
    with pytest.raises(ValueError, match="VEMETHOD"):
        SurveyDesign.from_piaac(sim["weights"], des.replicate_weights, vemethod="BAD")
    with pytest.raises(ValueError, match="margins"):
        des.calibrate_raking([])


@pytest.mark.parametrize("n_boot", [0, 200])
def test_plr_with_optional_multiplier_bootstrap(n_boot: int) -> None:
    """Vector PLR populates simultaneous CIs iff n_boot > 0."""
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, seed=207)
    D2 = np.column_stack([sim["D"], sim["X"][:, 3]])
    res = SurveyDMLPLR(n_folds=4, n_boot=n_boot).fit(sim["Y"], D2, sim["X"][:, :3], sim["design"])
    if n_boot > 0:
        assert res.sim_ci_low is not None and res.sim_crit > 1.5
    else:
        assert res.sim_ci_low is None
