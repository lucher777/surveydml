"""Tests for general nonlinear Z-estimation and complex-survey QTE engines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from surveydml import (
    LogOddsRatioScore,
    LogRiskRatioScore,
    NonlinearOrthogonalScore,
    SurveyDesign,
    SurveyDMLNonlinear,
    SurveyDMLQTE,
    simulate_complex_survey,
)


def _binary_outcome_survey(seed: int = 31):
    sim = simulate_complex_survey(
        n_strata=12,
        clusters_per_stratum=4,
        obs_per_cluster=20,
        treatment_type="binary",
        theta_true=0.8,
        replicate_method="fay",
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    X, D, des = sim["X"], sim["D"], sim["design"]
    p0 = 1.0 / (1.0 + np.exp(-(-0.9 + 0.5 * X[:, 0] - 0.3 * X[:, 1])))
    p1 = 1.0 / (1.0 + np.exp(-(-0.1 + 0.5 * X[:, 0] - 0.3 * X[:, 1])))
    w_n = des.weights / des.weights.sum()
    mu0 = float(np.dot(w_n, p0))
    mu1 = float(np.dot(w_n, p1))
    Y = (rng.random(X.shape[0]) < np.where(D == 1.0, p1, p0)).astype(float)
    return {
        "Y": Y,
        "D": D,
        "X": X,
        "design": des,
        "subpop": sim["subpop"],
        "log_rr_true": float(np.log(mu1 / mu0)),
        "log_or_true": float(np.log((mu1 / (1.0 - mu1)) / (mu0 / (1.0 - mu0)))),
    }


class _CustomFiniteDiffRatio(NonlinearOrthogonalScore):
    """Minimal nonlinear score omitting jacobian() to test central finite-difference fallback."""

    model_type = "CUSTOM-FD-LOGRR"

    def cross_fit_nuisances(self, data, weights, splits):
        return {"gamma1": data["Y1"], "gamma0": data["Y0"]}

    def initial_guess(self, data, nuisances, weights, subpop_mask=None):
        return np.array([0.0], dtype=np.float64)

    def score(self, theta, data, nuisances, weights):
        return (nuisances["gamma1"] - np.exp(theta[0]) * nuisances["gamma0"])[:, None]


def test_log_risk_ratio_recovers_truth_and_newton_onestep_align():
    d = _binary_outcome_survey(seed=101)
    est_n = SurveyDMLNonlinear(
        LogRiskRatioScore(LogisticRegression(max_iter=500), LogisticRegression(max_iter=500)),
        n_folds=4,
        replicate_solver="newton",
        random_state=42,
    )
    est_o = SurveyDMLNonlinear(
        LogRiskRatioScore(LogisticRegression(max_iter=500), LogisticRegression(max_iter=500)),
        n_folds=4,
        replicate_solver="onestep",
        random_state=42,
    )
    splits = d["design"].cluster_stratified_kfold(n_splits=4, random_state=42)
    res_n = est_n.fit({"Y": d["Y"], "D": d["D"], "X": d["X"]}, d["design"], splits=splits)
    res_o = est_o.fit({"Y": d["Y"], "D": d["D"], "X": d["X"]}, d["design"], splits=splits)

    assert res_n.meta["converged"] is True
    assert abs(res_n.theta - d["log_rr_true"]) < 3.0 * res_n.se
    assert abs(res_n.theta - res_o.theta) < 1e-12
    assert abs(res_n.se - res_o.se) / res_n.se < 0.05
    assert np.isclose(res_n.meta["risk_ratio"], np.exp(res_n.theta))


def test_log_odds_ratio_2d_system_and_simultaneous_bands():
    d = _binary_outcome_survey(seed=102)
    est = SurveyDMLNonlinear(
        LogOddsRatioScore(LogisticRegression(max_iter=500), LogisticRegression(max_iter=500)),
        n_folds=4,
        n_boot=500,
        random_state=42,
    )
    res = est.fit({"Y": d["Y"], "D": d["D"], "X": d["X"]}, d["design"])
    assert res.meta["converged"] is True
    assert res.theta_vec.shape == (2,)
    assert res.cov_matrix.shape == (2, 2)
    assert res.param_names == ["log_OR", "logit_mu0"]
    assert res.sim_crit is not None and 1.9 < res.sim_crit < 3.2
    assert abs(res.theta - d["log_or_true"]) < 3.0 * res.se
    assert np.isclose(res.meta["odds_ratio"], np.exp(res.theta))
    mp = res.to_multi_param()
    assert "log_OR" in mp.summary()


def test_nonlinear_finite_diff_jacobian_matches_analytical():
    d = _binary_outcome_survey(seed=103)
    rng = np.random.default_rng(103)
    y1 = rng.uniform(0.5, 1.5, size=d["Y"].size)
    y0 = rng.uniform(0.3, 0.9, size=d["Y"].size)
    des = SurveyDesign(weights=d["design"].weights, clusters=d["design"].clusters, strata=d["design"].strata)
    splits = des.cluster_stratified_kfold(n_splits=3, random_state=1)

    class _ExactRR(LogRiskRatioScore):
        def cross_fit_nuisances(self, data, weights, splits):
            return {
                "gamma1": data["Y1"],
                "gamma0": data["Y0"],
                "g1_hat": data["Y1"],
                "g0_hat": data["Y0"],
                "m_hat": np.full(data["Y1"].size, 0.5),
            }

    payload = {"Y": y1, "D": np.zeros_like(y1), "X": d["X"], "Y1": y1, "Y0": y0}
    r_fd = SurveyDMLNonlinear(_CustomFiniteDiffRatio(), n_folds=3).fit(payload, des, splits=splits)
    r_ex = SurveyDMLNonlinear(_ExactRR(None, None), n_folds=3).fit(payload, des, splits=splits)
    assert abs(r_fd.theta - r_ex.theta) < 1e-11
    assert abs(r_fd.se - r_ex.se) < 1e-9


def test_nonlinear_subpop_and_multi_pv_rubin_pooling():
    d = _binary_outcome_survey(seed=104)
    est = SurveyDMLNonlinear(
        LogRiskRatioScore(LogisticRegression(max_iter=500), LogisticRegression(max_iter=500)),
        n_folds=4,
        random_state=42,
    )
    res_sub = est.fit(
        {"Y": d["Y"], "D": d["D"], "X": d["X"]},
        d["design"],
        subpop=d["subpop"],
        domain_name="HalfSample",
    )
    assert res_sub.domain_name == "HalfSample"
    assert res_sub.n_obs_domain == int(np.sum(d["subpop"]))
    assert res_sub.se > 0.0

    # Multi-PV pooling on positive continuous outcomes
    rng = np.random.default_rng(104)
    y_base = np.exp(0.5 + 0.3 * d["D"] + 0.2 * d["X"][:, 0] + rng.normal(0.0, 0.25, size=d["Y"].size))
    y_pvs = np.column_stack([np.maximum(y_base + rng.normal(0.0, 0.1, size=y_base.size), 0.05) for _ in range(3)])
    from sklearn.linear_model import RidgeCV

    est_pv = SurveyDMLNonlinear(
        LogRiskRatioScore(RidgeCV(), LogisticRegression(max_iter=500)),
        n_folds=4,
        random_state=42,
    )
    res_pv = est_pv.fit_plausible_values(y_pvs, {"D": d["D"], "X": d["X"]}, d["design"])
    assert res_pv.variance_method.endswith("+rubin")
    assert res_pv.pv_results is not None and len(res_pv.pv_results) == 3
    assert res_pv.se > 0.0


def test_qte_single_and_multi_quantile_location_scale_recovery():
    sim = simulate_complex_survey(
        n_strata=15,
        clusters_per_stratum=4,
        obs_per_cluster=25,
        treatment_type="binary",
        theta_true=1.0,
        replicate_method="fay",
        seed=205,
    )
    rng = np.random.default_rng(205)
    X, D, des = sim["X"], sim["D"], sim["design"]
    eps = rng.normal(0.0, 1.0, size=X.shape[0])
    base = 0.6 * X[:, 0] + 0.4 * X[:, 1]
    Y0 = base + eps
    Y1 = base + 1.0 + 1.5 * eps
    Y = np.where(D == 1.0, Y1, Y0)

    est = SurveyDMLQTE(quantiles=[0.25, 0.50, 0.75], n_grid=20, n_folds=4, n_boot=500, random_state=42)
    res = est.fit(Y, D, X, des)
    assert res.theta_vec.shape == (3,)
    assert res.cov_matrix.shape == (3, 3)
    assert res.param_names == ["QTE(0.25)", "QTE(0.5)", "QTE(0.75)"]
    assert res.sim_crit is not None and 2.0 < res.sim_crit < 3.0
    # Upper quantile shift exceeds lower quantile shift under positive scale effect.
    assert res.theta_vec[2] > res.theta_vec[0]
    mp = res.to_multi_param()
    spread = mp.contrast([-1.0, 0.0, 1.0])
    assert spread["estimate"] > 0.0 and spread["se"] > 0.0


def test_qte_onestep_subpop_df_and_multi_pv():
    sim = simulate_complex_survey(
        n_strata=10,
        clusters_per_stratum=4,
        obs_per_cluster=20,
        treatment_type="binary",
        theta_true=1.2,
        n_pvs=3,
        replicate_method="sdr",
        seed=206,
    )
    des = sim["design"]
    splits = des.cluster_stratified_kfold(n_splits=4, random_state=42)
    r_bis = SurveyDMLQTE(quantiles=0.5, n_grid=15, replicate_solver="bisect", n_folds=4).fit(
        sim["Y"], sim["D"], sim["X"], des, splits=splits
    )
    r_one = SurveyDMLQTE(quantiles=0.5, n_grid=15, replicate_solver="onestep", n_folds=4).fit(
        sim["Y"], sim["D"], sim["X"], des, splits=splits
    )
    assert abs(r_bis.theta - r_one.theta) < 1e-12
    assert r_bis.se > 0.0 and r_one.se > 0.0

    # DataFrame + subpop + multi-PV
    df = pd.DataFrame({
        "pv1": sim["Y_pvs"][:, 0],
        "pv2": sim["Y_pvs"][:, 1],
        "pv3": sim["Y_pvs"][:, 2],
        "d": sim["D"],
        "x0": sim["X"][:, 0],
        "x1": sim["X"][:, 1],
        "sub": sim["subpop"],
    })
    r_df = SurveyDMLQTE(quantiles=0.5, n_grid=12, n_folds=4).fit_df(
        df, y=["pv1", "pv2", "pv3"], d="d", x=["x0", "x1"], design=des, subpop="sub"
    )
    assert r_df.variance_method == "sdr+rubin"
    assert r_df.domain_name == "sub"
    assert r_df.se > 0.0


def test_nonlinear_and_qte_input_validation():
    with pytest.raises(TypeError):
        SurveyDMLNonlinear("not_a_score")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SurveyDMLNonlinear(_CustomFiniteDiffRatio(), replicate_solver="bad")
    with pytest.raises(ValueError):
        SurveyDMLQTE(quantiles=[0.0, 0.5])
    with pytest.raises(ValueError):
        SurveyDMLQTE(quantiles=0.5, replicate_solver="invalid")
