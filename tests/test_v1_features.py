"""Comprehensive v1.0.0 test suite covering extended designs, estimators, domains, GATE/BLP, and custom scores."""

from __future__ import annotations

import warnings
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from surveydml import (
    CustomSurveyDML,
    DMLResult,
    MultiParamResult,
    OrthogonalScore,
    ScoreOutput,
    SurveyBLP,
    SurveyDesign,
    SurveyDMLIIVM,
    SurveyDMLIRM,
    SurveyDMLPLIV,
    SurveyDMLPLR,
    SurveyGATE,
    compute_diagnostics,
    plot_effects,
    reference_sdr_variance,
    rubin_pool_multivariate,
    simulate_complex_survey,
)


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 9)))


def _logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


# ---------------------------------------------------------------------------
# 1. FPC, Lonely PSU, SDR, Rao-Wu Bootstrap, Custom Replicates, PIAAC, DataFrame
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lonely", ["adjust", "average", "certainty", "remove"])
def test_lonely_psu_strategies_and_fpc(lonely: str) -> None:
    """All four lonely-PSU strategies and FPC produce valid, ordered Taylor variances."""
    strata = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3])
    psu = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
    fpc_nh = np.array([10, 10, 10, 10, 15, 15, 15, 15, 15, 15, 5, 5], dtype=float)
    w = np.array([2, 3, 2.5, 1.5, 4, 2, 3, 1, 2.5, 3.5, 2, 2], dtype=float)
    z = w * np.array([10, 12, 8, 9, 15, 14, 11, 13, 16, 12, 20, 18], dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        des_fpc = SurveyDesign(weights=w, clusters=psu, strata=strata, fpc=fpc_nh, lonely_psu=lonely)
        des_no = SurveyDesign(weights=w, clusters=psu, strata=strata, lonely_psu=lonely)
        v_fpc = des_fpc.taylor_cluster_covariance(z)[0, 0]
        v_no = des_no.taylor_cluster_covariance(z)[0, 0]
    assert np.isfinite(v_fpc) and v_fpc > 0.0
    assert v_fpc < v_no
    assert des_fpc.lonely_strata_count == 1


def test_lonely_psu_fail_raises() -> None:
    """lonely_psu='fail' raises ValueError when a non-certainty single-PSU stratum exists."""
    strata = np.array([0, 0, 0, 0, 1, 1])
    psu = np.array([0, 0, 1, 1, 2, 2])
    with pytest.raises(ValueError, match="lonely_psu='fail'"):
        SurveyDesign(weights=np.ones(6), clusters=psu, strata=strata, lonely_psu="fail")


def test_fpc_sampling_fraction_and_validation() -> None:
    """FPC accepts sampling fractions in (0, 1] and rejects N_h < g_h."""
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    psu = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    w = np.ones(8)
    z = np.array([1.0, 2.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0])
    d_nh = SurveyDesign(weights=w, clusters=psu, strata=strata, fpc=np.full(8, 10.0))
    d_fr = SurveyDesign(weights=w, clusters=psu, strata=strata, fpc=np.full(8, 0.2))
    assert np.isclose(
        d_nh.taylor_cluster_covariance(z)[0, 0],
        d_fr.taylor_cluster_covariance(z)[0, 0],
        rtol=1e-13,
    )
    with pytest.raises(ValueError, match="fpc"):
        SurveyDesign(weights=w, clusters=psu, strata=strata, fpc=np.full(8, 1.5))


def test_sdr_replicate_engine_and_exact_reference() -> None:
    """SDR replicate variance equals (4 / R) * sum (theta_r - theta)^2 to machine precision."""
    sim = simulate_complex_survey(
        n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, replicate_method="sdr", seed=101
    )
    des = sim["design"]
    assert des.replicate_method == "sdr"
    res = SurveyDMLPLR(n_folds=4, random_state=101).fit(sim["Y"], sim["D"], sim["X"], des)
    ref_v = reference_sdr_variance(res.theta, res.replicate_thetas)
    assert abs(res.se_replicate ** 2 - ref_v) < 1e-14
    assert res.variance_method == "sdr"


def test_rao_wu_bootstrap_constructor_and_variance() -> None:
    """to_rao_wu_bootstrap constructs non-negative weights whose variance tracks Taylor SE."""
    sim = simulate_complex_survey(
        n_strata=12, clusters_per_stratum=4, obs_per_cluster=15, replicate_method="taylor", seed=102
    )
    des_tay = sim["design"]
    des_boot = des_tay.to_rao_wu_bootstrap(n_replicates=200, random_state=102)
    assert des_boot.replicate_method == "bootstrap"
    assert des_boot.n_replicates == 200
    assert np.all(des_boot.replicate_weights >= 0.0)
    res = SurveyDMLPLR(n_folds=4, random_state=102).fit(sim["Y"], sim["D"], sim["X"], des_boot)
    assert abs(res.se - res.se_taylor) / res.se_taylor < 0.25


def test_custom_replicate_scale_and_rscales() -> None:
    """Custom replicate_method reproduces exact scale * sum rscales[r] * d_r^2."""
    sim = simulate_complex_survey(n_strata=6, clusters_per_stratum=4, obs_per_cluster=10, seed=103)
    w_reps = sim["design"].replicate_weights
    r_cnt = w_reps.shape[1]
    rscales = np.linspace(0.5, 1.5, r_cnt)
    des_c = SurveyDesign(
        weights=sim["weights"],
        clusters=sim["clusters"],
        strata=sim["strata"],
        replicate_weights=w_reps,
        replicate_method="custom",
        rep_scale=0.25,
        rep_rscales=rscales,
    )
    diffs = np.arange(1, r_cnt + 1, dtype=float) * 0.1
    v = des_c.replicate_variance(0.0, diffs)
    expected = 0.25 * float(np.sum(rscales * (diffs ** 2)))
    assert abs(v - expected) < 1e-14


@pytest.mark.parametrize("vemethod", ["FAY", "JK1", "JK2"])
def test_from_piaac_constructor_modes(vemethod: str) -> None:
    """SurveyDesign.from_piaac handles FAY (rho=0.3), JK1, JK2, and active-replicate trimming."""
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=12, seed=104)
    w_reps = sim["design"].replicate_weights
    des_p = SurveyDesign.from_piaac(
        weights=sim["weights"],
        replicate_weights=w_reps,
        vemethod=vemethod,
        fay_rho=0.3,
        clusters=sim["clusters"],
        strata=sim["strata"],
        n_active_replicates=6,
    )
    assert des_p.n_replicates == 6
    res = SurveyDMLPLR(n_folds=4, random_state=104).fit(sim["Y"], sim["D"], sim["X"], des_p)
    assert np.isfinite(res.theta) and res.se > 0.0


def test_chunked_replicate_dot_exact_parity() -> None:
    """Chunked streaming replicate perturbation equals full matrix multiplication to < 1e-14."""
    sim = simulate_complex_survey(n_strata=10, clusters_per_stratum=4, obs_per_cluster=15, seed=105)
    des_full = sim["design"]
    des_chunk = SurveyDesign(
        weights=sim["weights"],
        clusters=sim["clusters"],
        strata=sim["strata"],
        replicate_weights=des_full.replicate_weights,
        replicate_method="fay",
        fay_rho=0.5,
        chunk_size=5,
    )
    splits = des_full.cluster_stratified_kfold(n_splits=4, random_state=7)
    r_full = SurveyDMLPLR(n_folds=4, random_state=7).fit(sim["Y"], sim["D"], sim["X"], des_full, splits=splits)
    r_chunk = SurveyDMLPLR(n_folds=4, random_state=7).fit(sim["Y"], sim["D"], sim["X"], des_chunk, splits=splits)
    assert abs(r_full.theta - r_chunk.theta) < 1e-14
    assert abs(r_full.se - r_chunk.se) < 1e-14


# ---------------------------------------------------------------------------
# 2. Calibration (Post-Stratification & Raking)
# ---------------------------------------------------------------------------


def test_poststratification_and_raking_calibration() -> None:
    """Post-stratification and raking hit exact population totals and reduce calibrated variance."""
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, seed=106)
    des = sim["design"]
    cal_grp = np.where(sim["X"][:, 0] > 0.0, "High", "Low")
    pop_tot = {"High": 5000.0, "Low": 5000.0}
    des_ps = des.calibrate_poststratify(cal_grp, pop_tot, propagate_replicates=True)
    assert des_ps.is_calibrated
    assert abs(np.sum(des_ps.weights[cal_grp == "High"]) - 5000.0) < 1e-9
    assert abs(np.sum(des_ps.weights[cal_grp == "Low"]) - 5000.0) < 1e-9
    for r in range(des_ps.n_replicates):
        assert abs(np.sum(des_ps.replicate_weights[cal_grp == "High", r]) - 5000.0) < 1e-9

    # Two-margin raking.
    cal_grp2 = np.where(sim["X"][:, 1] > 0.0, "A", "B")
    des_rk = des.calibrate_raking(
        [(cal_grp, {"High": 6000.0, "Low": 4000.0}), (cal_grp2, {"A": 4500.0, "B": 5500.0})],
        propagate_replicates=True,
    )
    assert des_rk.is_calibrated
    assert abs(np.sum(des_rk.weights[cal_grp == "High"]) - 6000.0) < 1e-6
    assert abs(np.sum(des_rk.weights[cal_grp2 == "A"]) - 4500.0) < 1e-6
    res_rk = SurveyDMLPLR(n_folds=4, random_state=106).fit(sim["Y"], sim["D"], sim["X"], des_rk)
    assert np.isfinite(res_rk.se_taylor) and res_rk.se_taylor > 0.0


# ---------------------------------------------------------------------------
# 3. Unbiased Subpopulation / Domain Estimation & fit_by_domain
# ---------------------------------------------------------------------------


def test_subpopulation_domain_estimation_and_fit_by_domain() -> None:
    """Unbiased domain estimation preserves full design and fit_by_domain tests homogeneity."""
    sim = simulate_complex_survey(
        n_strata=12, clusters_per_stratum=4, obs_per_cluster=20,
        theta_true=1.5, include_heterogeneity=True, seed=107,
    )
    des = sim["design"]
    sub = sim["subpop"]
    res_dom = SurveyDMLPLR(n_folds=4, random_state=107).fit(
        sim["Y"], sim["D"], sim["X"], des, subpop=sub, domain_name="X1>0"
    )
    assert res_dom.domain_name == "X1>0"
    assert res_dom.n_obs_domain == int(np.sum(sub))
    assert res_dom.n_obs == des.n_obs
    assert np.all(res_dom.influence_values[~sub] == 0.0)

    # Full-sample domain mask matches unmasked fit identically.
    splits = des.cluster_stratified_kfold(n_splits=4, random_state=7)
    r_all = SurveyDMLPLR(n_folds=4, random_state=7).fit(sim["Y"], sim["D"], sim["X"], des, splits=splits)
    r_m1 = SurveyDMLPLR(n_folds=4, random_state=7).fit(
        sim["Y"], sim["D"], sim["X"], des, splits=splits, subpop=np.ones(des.n_obs, dtype=bool)
    )
    assert abs(r_all.theta - r_m1.theta) < 1e-14
    assert abs(r_all.se - r_m1.se) < 1e-14

    # fit_by_domain across 4 heterogeneous groups detects heterogeneity strongly.
    by_dom = SurveyDMLPLR(n_folds=4, random_state=107).fit_by_domain(
        sim["Y"], sim["D"], sim["X"], sim["groups"], des, n_boot=500
    )
    assert isinstance(by_dom, MultiParamResult)
    assert by_dom.theta.size == 4
    assert by_dom.sim_ci_low is not None and by_dom.sim_crit is not None
    assert by_dom.homogeneity_wald_p_value is not None and by_dom.homogeneity_wald_p_value < 0.05
    c_diff = by_dom.contrast([-1.0, 0.0, 0.0, 1.0])
    assert c_diff["estimate"] > 0.5 and c_diff["p_value"] < 0.05


# ---------------------------------------------------------------------------
# 4. Vector PLR, Vector PLIV, Multi-valued IRM, Binary IIVM (LATE)
# ---------------------------------------------------------------------------


def test_vector_plr_and_joint_wald_contrast() -> None:
    """SurveyDMLPLR estimates vector treatments D in R^2 with joint covariance and contrasts."""
    rng = np.random.default_rng(108)
    sim = simulate_complex_survey(n_strata=12, clusters_per_stratum=4, obs_per_cluster=20, seed=108)
    des = sim["design"]
    X = sim["X"]
    n = des.n_obs
    D1 = 0.5 * X[:, 0] + rng.normal(0.0, 1.0, size=n)
    D2 = -0.4 * X[:, 1] + 0.3 * D1 + rng.normal(0.0, 1.0, size=n)
    Y = 1.5 * D1 - 0.8 * D2 + 0.7 * X[:, 0] + 0.5 * X[:, 1] + rng.normal(0.0, 0.8, size=n)
    D_mat = np.column_stack([D1, D2])

    res = SurveyDMLPLR(ml_l=_ridge(), ml_m=_ridge(), n_folds=4, param_names=["T1", "T2"], n_boot=400).fit(
        Y, D_mat, X, des
    )
    assert res.theta_vec is not None and res.theta_vec.shape == (2,)
    assert res.cov_matrix is not None and res.cov_matrix.shape == (2, 2)
    assert abs(res.theta_vec[0] - 1.5) < 0.20
    assert abs(res.theta_vec[1] + 0.8) < 0.20
    assert res.wald_p_value is not None and res.wald_p_value < 1e-6
    con = res.contrast([1.0, 1.0])
    assert abs(con["estimate"] - 0.7) < 0.25
    txt = res.summary()
    assert all(len(line) <= 80 for line in txt.splitlines())


def test_multivalued_irm_and_pv_pooling() -> None:
    """SurveyDMLIRM(target='multi_ATE') recovers multi-level effects and pools across PVs."""
    sim = simulate_complex_survey(
        n_strata=14, clusters_per_stratum=4, obs_per_cluster=25,
        theta_true=1.2, treatment_type="multivalued", n_pvs=3, seed=109,
    )
    des = sim["design"]
    irm_m = SurveyDMLIRM(
        ml_g=_ridge(),
        ml_m=_logit(),
        target="multi_ATE",
        n_folds=4,
        level_names={0: "Ctrl", 1: "Low", 2: "High"},
        n_boot=400,
    )
    res = irm_m.fit(sim["Y"], sim["D"], sim["X"], des)
    assert res.theta_vec.shape == (2,)
    assert abs(res.theta_vec[0] - 1.2) < 0.35
    assert abs(res.theta_vec[1] - 2.4) < 0.35
    assert res.param_names == ["Low vs Ctrl", "High vs Ctrl"]
    assert res.sim_ci_low is not None

    res_pv = irm_m.fit_plausible_values(sim["Y_pvs"], sim["D"], sim["X"], des)
    assert res_pv.theta_vec.shape == (2,)
    assert res_pv.cov_matrix.shape == (2, 2)
    assert "+rubin" in res_pv.variance_method


def test_iivm_binary_late_recovery_and_pv_pooling() -> None:
    """SurveyDMLIIVM recovers true LATE under endogeneity and supports Rubin PV pooling."""
    sim = simulate_complex_survey(
        n_strata=16, clusters_per_stratum=4, obs_per_cluster=25,
        theta_true=2.0, treatment_type="iivm", n_pvs=3, seed=110,
    )
    des = sim["design"]
    iivm = SurveyDMLIIVM(ml_g=_ridge(), ml_m=_logit(), ml_r=_logit(), n_folds=4, random_state=110)
    res_late = iivm.fit(sim["Y"], sim["D"], sim["Z"], sim["X"], des)
    res_naive = SurveyDMLIRM(ml_g=_ridge(), ml_m=_logit(), target="ATE", n_folds=4, random_state=110).fit(
        sim["Y"], sim["D"], sim["X"], des
    )
    assert res_late.model_type == "IIVM-LATE"
    assert abs(res_late.theta - 2.0) < 0.35
    # Naive IRM without IV suffers substantial upward endogeneity bias (CI excludes 2.0).
    assert abs(res_naive.theta - 2.0) > 0.30
    assert res_naive.ci_low > 2.0
    assert res_late.meta["compliance_rate"] > 0.35

    res_pv = iivm.fit_plausible_values(sim["Y_pvs"], sim["D"], sim["Z"], sim["X"], des)
    assert len(res_pv.pv_results) == 3
    assert "+rubin" in res_pv.variance_method


# ---------------------------------------------------------------------------
# 5. Heterogeneous Treatment Effects: SurveyGATE & SurveyBLP + Simultaneous Bands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("treatment_type", ["continuous", "binary"])
def test_survey_gate_and_blp_recovery_and_pv(treatment_type: str) -> None:
    """SurveyGATE and SurveyBLP recover known heterogeneous effects and reject homogeneity."""
    sim = simulate_complex_survey(
        n_strata=14, clusters_per_stratum=4, obs_per_cluster=25,
        theta_true=1.5, treatment_type=treatment_type,
        include_heterogeneity=True, n_pvs=3, seed=111,
    )
    des = sim["design"]
    if treatment_type == "continuous":
        est = SurveyDMLPLR(ml_l=_ridge(), ml_m=_ridge(), n_folds=4, random_state=111)
    else:
        est = SurveyDMLIRM(ml_g=_ridge(), ml_m=_logit(), target="ATE", n_folds=4, random_state=111)

    res = est.fit(sim["Y"], sim["D"], sim["X"], des)
    gate = SurveyGATE(n_boot=600, random_state=111).fit(
        res, sim["groups"], des, group_names={0: "Q1", 1: "Q2", 2: "Q3", 3: "Q4"}
    )
    assert gate.theta.size == 4
    assert gate.theta[3] > gate.theta[0] + 0.5
    assert gate.homogeneity_wald_p_value < 0.05
    assert np.all(gate.sim_ci_low <= gate.ci_low + 1e-12)
    assert np.all(gate.sim_ci_high >= gate.ci_high - 1e-12)
    assert all(len(line) <= 80 for line in gate.summary().splitlines())

    blp = SurveyBLP(add_intercept=True, n_boot=600, random_state=111).fit(
        res, sim["X"][:, [0]], des, modifier_names=["X0"]
    )
    assert abs(blp.theta[0] - 1.5) < 0.30
    assert abs(blp.theta[1] - 0.6) < 0.30
    assert blp.homogeneity_wald_p_value < 0.05

    # Multi-PV GATE & BLP pooling.
    res_pv = est.fit_plausible_values(sim["Y_pvs"], sim["D"], sim["X"], des)
    gate_pv = SurveyGATE(n_boot=400, random_state=111).fit(res_pv, sim["groups"], des)
    blp_pv = SurveyBLP(n_boot=400, random_state=111).fit(res_pv, sim["X"][:, [0]], des)
    assert gate_pv.theta.size == 4 and np.all(np.isfinite(gate_pv.se))
    assert blp_pv.theta.size == 2 and blp_pv.sim_crit is not None


# ---------------------------------------------------------------------------
# 6. Pluggable Custom OrthogonalScore, DataFrame API, Multiplier Bootstrap, Plot
# ---------------------------------------------------------------------------


class _WeightedMeanOutcomeScore(OrthogonalScore):
    """Minimal 15-line custom score estimating the design-weighted mean of Y."""

    model_type = "CUSTOM-MEAN"

    def cross_fit_nuisances(
        self,
        data: Dict[str, np.ndarray],
        weights: np.ndarray,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """No nuisance parameters required for a design-weighted mean."""
        return {}

    def evaluate(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> ScoreOutput:
        """Linear score psi(W; mu) = -mu + Y."""
        Y = data["Y"]
        n = Y.size
        return ScoreOutput(
            psi_a=-np.ones((n, 1, 1), dtype=np.float64),
            psi_b=Y[:, None],
            param_names=["mean_Y"],
            model_type=self.model_type,
            residual_y=Y,
            residual_d=np.ones(n, dtype=np.float64),
            riesz_values=np.ones(n, dtype=np.float64),
        )


def test_custom_orthogonal_score_inherits_all_survey_engines() -> None:
    """CustomSurveyDML inherits exact Taylor, replicate, domain, and PV engines."""
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, n_pvs=3, seed=112)
    des = sim["design"]
    est = CustomSurveyDML(score=_WeightedMeanOutcomeScore(), n_folds=4)
    res = est.fit({"Y": sim["Y"]}, des)
    assert abs(res.theta - des.weighted_mean(sim["Y"])) < 1e-13

    # Check domain mean exact parity.
    sub = sim["subpop"]
    res_sub = est.fit({"Y": sim["Y"]}, des, subpop=sub, domain_name="sub")
    assert abs(res_sub.theta - des.weighted_mean(sim["Y"], mask=sub)) < 1e-13

    # Check PV pooling and by-domain.
    res_pv = est.fit_plausible_values(sim["Y_pvs"], {}, des)
    assert len(res_pv.pv_results) == 3
    by_d = est.fit_by_domain({"Y": sim["Y"]}, sim["groups"], des, n_boot=300)
    assert by_d.theta.size == 4


def test_dataframe_api_diagnostics_summary_and_plot() -> None:
    """from_dataframe, fit_df, to_dataframe, summary, diagnostics, and plot_effects work smoothly."""
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, n_pvs=3, seed=113)
    df = pd.DataFrame(sim["X"], columns=[f"x{j}" for j in range(sim["X"].shape[1])])
    df["y"] = sim["Y"]
    df["d"] = sim["D"]
    df["w"] = sim["weights"]
    df["psu"] = sim["clusters"]
    df["st"] = sim["strata"]
    df["sub"] = sim["subpop"]
    for m in range(3):
        df[f"pv{m+1}"] = sim["Y_pvs"][:, m]
    for r in range(sim["design"].n_replicates):
        df[f"rw_{r}"] = sim["design"].replicate_weights[:, r]

    des_df = SurveyDesign.from_dataframe(
        df, weight_col="w", cluster_col="psu", strata_col="st", rep_prefix="rw_", replicate_method="fay"
    )
    res = SurveyDMLPLR(n_folds=4).fit_df(df, y="y", d="d", x=["x0", "x1", "x2"], design=des_df, subpop="sub")
    assert res.n_obs_domain == int(df["sub"].sum())
    assert isinstance(res.to_dataframe(), pd.DataFrame)
    assert all(len(line) <= 80 for line in res.summary().splitlines())

    res_pv = SurveyDMLPLR(n_folds=4).fit_df(
        df, y=["pv1", "pv2", "pv3"], d="d", x=["x0", "x1", "x2"], design=des_df
    )
    assert len(res_pv.pv_results) == 3

    splits = des_df.cluster_stratified_kfold(n_splits=4, random_state=42)
    diag = compute_diagnostics(res, des_df, splits=splits)
    assert diag.fold_psu_min >= 1 and diag.fold_weight_cv >= 0.0
    assert "DEFF_total" in diag.summary()

    # Multiplier bootstrap distributions.
    Z_test = np.column_stack([res.influence_values, res.influence_values * 0.5])
    for dist in ("normal", "rademacher", "mammen"):
        b = des_df.psu_multiplier_bootstrap(Z_test, n_boot=200, distribution=dist, random_state=1)
        assert b["crit"] > 1.0

    # Multivariate Rubin pooling smoke test.
    th_m = np.array([[1.0, 2.0], [1.2, 1.8], [0.9, 2.1]])
    cv_m = np.broadcast_to(np.array([[0.04, 0.01], [0.01, 0.09]]), (3, 2, 2)).copy()
    mp = rubin_pool_multivariate(th_m, cv_m, df_complete=30.0)
    assert mp["cov"].shape == (2, 2) and np.all(mp["se"] > 0.0)

    # Plotting smoke test (non-interactive backend).
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = plot_effects(res, show_iid=True, title="Smoke Test")
    assert ax is not None
    plt.close("all")
