"""Comprehensive test suite for surveydml covering Theorems 1-3, parity, and CLI."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from surveydml import (
    DMLResult,
    DiagnosticReport,
    SurveyDesign,
    SurveyDMLIRM,
    SurveyDMLPLR,
    __version__,
    compute_diagnostics,
    reference_fay_brr_variance,
    reference_jkn_variance,
    reference_rubin_pool_manual,
    reference_weighted_fwl,
    rubin_pool,
    simulate_complex_survey,
    verify_all_equivalences,
)
from surveydml.cli import main as cli_main


# ---------------------------------------------------------------------------
# 1. SurveyDesign validation, Kish DEFF, and cluster-stratified splitting
# ---------------------------------------------------------------------------




def test_design_validates_nonpositive_weights() -> None:
    """SurveyDesign rejects zero or negative sampling weights."""
    with pytest.raises(ValueError, match="strictly positive"):
        SurveyDesign(weights=np.array([1.0, 0.0, 2.0]))
    with pytest.raises(ValueError, match="strictly positive"):
        SurveyDesign(weights=np.array([1.0, -0.5, 2.0]))


def test_design_validates_length_mismatch() -> None:
    """SurveyDesign rejects mismatched clusters, strata, or replicate shapes."""
    w = np.ones(10)
    with pytest.raises(ValueError, match="clusters"):
        SurveyDesign(weights=w, clusters=np.arange(9))
    with pytest.raises(ValueError, match="strata"):
        SurveyDesign(weights=w, strata=np.zeros(8))
    with pytest.raises(ValueError, match="replicate_weights"):
        SurveyDesign(weights=w, replicate_weights=np.ones((9, 4)))


def test_design_validates_method_and_fay_rho() -> None:
    """SurveyDesign validates replicate_method and fay_rho bounds."""
    w = np.ones(10)
    wr = np.ones((10, 4))
    with pytest.raises(ValueError, match="replicate_method"):
        SurveyDesign(weights=w, replicate_weights=wr, replicate_method="invalid")
    with pytest.raises(ValueError, match="requires replicate_weights"):
        SurveyDesign(weights=w, replicate_method="fay")
    with pytest.raises(ValueError, match="fay_rho"):
        SurveyDesign(weights=w, replicate_weights=wr, replicate_method="fay", fay_rho=1.0)
    with pytest.raises(ValueError, match="stratum_replicates"):
        SurveyDesign(weights=w, replicate_weights=wr, replicate_method="jkn")


def test_kish_deff_equal_and_unequal_weights() -> None:
    """Kish DEFF equals 1.0 under equal weights and 1 + CV(w)^2 under unequal weights."""
    d_eq = SurveyDesign(weights=np.full(50, 3.5))
    assert abs(d_eq.kish_deff() - 1.0) < 1e-12
    w = np.array([1.0, 1.0, 1.0, 9.0])
    d_un = SurveyDesign(weights=w)
    cv2 = np.var(w) / (np.mean(w) ** 2)
    assert abs(d_un.kish_deff() - (1.0 + cv2)) < 1e-12


def test_cluster_stratified_kfold_zero_cluster_leakage() -> None:
    """No PSU cluster ever appears in both train and validation folds."""
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=10, seed=11)
    design: SurveyDesign = sim["design"]
    splits = design.cluster_stratified_kfold(n_splits=5, random_state=99)
    assert len(splits) == 5
    seen_test = []
    for tr, te in splits:
        tr_clusters = set(design.clusters[tr].tolist())
        te_clusters = set(design.clusters[te].tolist())
        assert tr_clusters.isdisjoint(te_clusters)
        seen_test.append(te)
    all_te = np.sort(np.concatenate(seen_test))
    assert np.array_equal(all_te, np.arange(design.n_obs))


def test_cluster_stratified_kfold_preserves_strata_balance() -> None:
    """Every fold receives clusters from all strata when clusters_per_stratum >= n_splits."""
    sim = simulate_complex_survey(n_strata=4, clusters_per_stratum=6, obs_per_cluster=8, seed=12)
    design: SurveyDesign = sim["design"]
    splits = design.cluster_stratified_kfold(n_splits=3, random_state=7)
    for _, te in splits:
        assert np.unique(design.strata[te]).size == 4


def test_cluster_stratified_kfold_invalid_splits() -> None:
    """Splitter rejects n_splits < 2 or n_splits > n_clusters."""
    d = SurveyDesign(weights=np.ones(12), clusters=np.repeat([0, 1, 2], 4))
    with pytest.raises(ValueError, match="at least 2"):
        d.cluster_stratified_kfold(n_splits=1)
    with pytest.raises(ValueError, match="cannot exceed"):
        d.cluster_stratified_kfold(n_splits=4)


# ---------------------------------------------------------------------------
# 2. Exact Variance Engines (BRR, Fay-BRR, JK1, JKn, Taylor, Lonely PSU)
# ---------------------------------------------------------------------------


def test_fay_brr_variance_exact_parity() -> None:
    """Fay-BRR variance matches independent scalar reference to < 1e-14."""
    rng = np.random.default_rng(1)
    theta_hat = 42.5
    reps = theta_hat + rng.normal(0.0, 2.0, size=80)
    d = SurveyDesign(weights=np.ones(20), replicate_weights=np.ones((20, 80)), replicate_method="fay", fay_rho=0.5)
    v_pkg = d.replicate_variance(theta_hat, reps)
    v_ref = reference_fay_brr_variance(theta_hat, reps, fay_rho=0.5)
    assert abs(v_pkg - v_ref) < 1e-14


def test_brr_and_jk1_variance_exact_formulas() -> None:
    """BRR and JK1 replicate variances match textbook formulas exactly."""
    reps = np.array([1.2, 0.8, 1.4, 0.6], dtype=np.float64)
    th = 1.0
    d_brr = SurveyDesign(weights=np.ones(10), replicate_weights=np.ones((10, 4)), replicate_method="brr")
    assert abs(d_brr.replicate_variance(th, reps) - np.mean((reps - th) ** 2)) < 1e-15
    d_jk1 = SurveyDesign(weights=np.ones(10), replicate_weights=np.ones((10, 4)), replicate_method="jk1")
    expected_jk1 = (3.0 / 4.0) * np.sum((reps - th) ** 2)
    assert abs(d_jk1.replicate_variance(th, reps) - expected_jk1) < 1e-15


def test_jkn_stratified_jackknife_exact_formula() -> None:
    """Stratified JKn sums ((R_h - 1)/R_h) * SS_h over strata."""
    reps = np.array([1.1, 0.9, 1.2, 0.8, 1.3], dtype=np.float64)
    th = 1.0
    st_reps = np.array([0, 0, 1, 1, 1])
    d_jkn = SurveyDesign(
        weights=np.ones(10),
        replicate_weights=np.ones((10, 5)),
        replicate_method="jkn",
        stratum_replicates=st_reps,
    )
    expected = (1.0 / 2.0) * ((0.1 ** 2) + ((-0.1) ** 2)) + (2.0 / 3.0) * (
        0.2 ** 2 + ((-0.2) ** 2) + 0.3 ** 2
    )
    assert abs(d_jkn.replicate_variance(th, reps) - expected) < 1e-15


def test_taylor_reduces_to_weighted_iid_when_unclustered() -> None:
    """Unclustered single-stratum Taylor variance equals weighted i.i.d. sandwich."""
    rng = np.random.default_rng(3)
    w = rng.uniform(0.5, 5.0, size=100)
    psi = rng.normal(0.0, 1.0, size=100)
    psi -= np.dot(w, psi) / np.sum(w)
    d = SurveyDesign(weights=w)
    v_t = d.taylor_cluster_variance(psi, jacobian=-1.0)
    v_w = d.weighted_iid_variance(psi, jacobian=-1.0)
    assert abs(v_t - v_w) < 1e-14


def test_taylor_lonely_psu_handling() -> None:
    """Taylor variance gracefully handles a stratum with a single PSU."""
    w = np.ones(12)
    clusters = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    strata = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    psi = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 0.0, -0.5, 0.5, 0.0, 0.2, -0.2, 0.0])
    d = SurveyDesign(weights=w, clusters=clusters, strata=strata)
    v = d.taylor_cluster_variance(psi, jacobian=-1.0)
    assert np.isfinite(v) and v >= 0.0


def test_rubin_pool_exact_parity_with_reference() -> None:
    """rubin_pool matches manual pure-Python Barnard-Rubin formulas to < 1e-14."""
    thetas = np.array([48.1, 51.3, 49.7, 50.4, 49.9])
    variances = np.array([210.0, 195.0, 205.0, 220.0, 200.0])
    pkg = rubin_pool(thetas, variances, df_complete=40.0, alpha=0.05)
    ref = reference_rubin_pool_manual(thetas, variances, df_complete=40.0)
    assert abs(pkg["theta"] - ref["theta"]) < 1e-14
    assert abs(pkg["within_var"] - ref["within_var"]) < 1e-14
    assert abs(pkg["between_var"] - ref["between_var"]) < 1e-14
    assert abs(pkg["total_var"] - ref["total_var"]) < 1e-14
    assert abs(pkg["df"] - ref["df"]) < 1e-12
    assert 0.0 < pkg["fmi"] < 1.0


def test_rubin_pool_zero_between_variance() -> None:
    """When all PV estimates are identical, total_var == within_var and df == df_complete."""
    pkg = rubin_pool(np.full(5, 10.0), np.full(5, 4.0), df_complete=30.0)
    assert abs(pkg["between_var"]) < 1e-15
    assert abs(pkg["total_var"] - 4.0) < 1e-15
    assert abs(pkg["df"] - 30.0) < 1e-12


def test_rubin_pool_input_validation() -> None:
    """rubin_pool rejects invalid lengths, negative variances, or non-positive df."""
    with pytest.raises(ValueError):
        rubin_pool(np.array([1.0]), np.array([1.0]), df_complete=10.0)
    with pytest.raises(ValueError):
        rubin_pool(np.array([1.0, 2.0]), np.array([1.0, -1.0]), df_complete=10.0)
    with pytest.raises(ValueError):
        rubin_pool(np.array([1.0, 2.0]), np.array([1.0, 1.0]), df_complete=0.0)


# ---------------------------------------------------------------------------
# 3. PLR and IRM Estimators (Theorems 1 & 2)
# ---------------------------------------------------------------------------


def test_plr_recovers_true_effect_under_informative_sampling() -> None:
    """SurveyDMLPLR accurately recovers population-weighted theta_true."""
    sim = simulate_complex_survey(
        n_strata=16, clusters_per_stratum=4, obs_per_cluster=20,
        theta_true=2.0, icc=0.25, informative_strength=0.9, seed=21,
    )
    est = SurveyDMLPLR(n_folds=4, random_state=42)
    res = est.fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    assert isinstance(res, DMLResult)
    assert abs(res.theta - 2.0) < 0.25
    assert res.ci_low < 2.0 < res.ci_high
    assert res.se > res.se_iid
    assert res.deff > 1.2


def test_plr_weighted_orthogonal_score_exact_moment_zero() -> None:
    """Weighted average orthogonal score equals zero to machine precision."""
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, seed=22)
    res = SurveyDMLPLR(n_folds=4, random_state=42).fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    moment = np.dot(res.weights, res.score_values) / np.sum(res.weights)
    assert abs(moment) < 1e-12


def test_plr_exact_fwl_parity_on_full_sample_linear_projection() -> None:
    """With in-sample linear projection, weighted PLR matches weighted FWL to < 1e-11."""
    sim = simulate_complex_survey(n_strata=6, clusters_per_stratum=4, obs_per_cluster=15, seed=23)
    Y, D, X = sim["Y"], sim["D"], sim["X"]
    design: SurveyDesign = sim["design"]
    all_idx = np.arange(design.n_obs)
    # Single full-sample projection split verifies algebraic identity with weighted FWL
    est = SurveyDMLPLR(ml_l=LinearRegression(), ml_m=LinearRegression(), n_folds=2)
    res = est.fit(Y, D, X, design, splits=[(all_idx, all_idx)])
    fwl = reference_weighted_fwl(Y, D, X, design.weights)
    assert abs(res.theta - fwl) < 1e-11


def test_plr_theorem2_fast_score_perturbation_matches_full_refit() -> None:
    """Fast O(NR) replicate perturbation matches Taylor SE and converges to full ML refits (Theorem 2)."""
    from sklearn.linear_model import Ridge

    diffs = []
    for n_st in (8, 64):
        sim = simulate_complex_survey(
            n_strata=n_st, clusters_per_stratum=2, obs_per_cluster=40,
            theta_true=1.5, icc=0.15, informative_strength=0.4, seed=24,
        )
        X = sim["X"]
        X_poly = np.column_stack([X, np.sin(X[:, 1]), np.cos(X[:, 1]), X[:, 0] * X[:, 1]])
        est_fast = SurveyDMLPLR(
            ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), n_folds=4, random_state=42, refit_replicates=False
        )
        est_full = SurveyDMLPLR(
            ml_l=Ridge(alpha=1.0), ml_m=Ridge(alpha=1.0), n_folds=4, random_state=42, refit_replicates=True
        )
        res_fast = est_fast.fit(sim["Y"], sim["D"], X_poly, sim["design"])
        res_full = est_full.fit(sim["Y"], sim["D"], X_poly, sim["design"])
        assert abs(res_fast.theta - res_full.theta) < 1e-14
        assert abs(res_fast.se - res_fast.se_taylor) / res_fast.se_taylor < 0.05
        diffs.append(abs(res_fast.se - res_full.se) / res_full.se)
    assert diffs[1] < diffs[0]
    assert diffs[1] < 0.08


def test_plr_with_nonlinear_tree_nuisance_learners() -> None:
    """SurveyDMLPLR works seamlessly with scikit-learn GradientBoostingRegressor."""
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, seed=25)
    est = SurveyDMLPLR(
        ml_l=GradientBoostingRegressor(max_depth=3, n_estimators=40, random_state=1),
        ml_m=GradientBoostingRegressor(max_depth=3, n_estimators=40, random_state=1),
        n_folds=4,
    )
    res = est.fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    assert abs(res.theta - sim["theta_true"]) < 0.35
    assert np.isfinite(res.se) and res.se > 0.0


def test_plr_taylor_mode_without_replicates() -> None:
    """SurveyDMLPLR defaults to Taylor cluster variance when replicate_weights is None."""
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=12, seed=26)
    design_taylor = SurveyDesign(weights=sim["weights"], clusters=sim["clusters"], strata=sim["strata"])
    res = SurveyDMLPLR(n_folds=4).fit(sim["Y"], sim["D"], sim["X"], design_taylor)
    assert res.variance_method == "taylor"
    assert res.se_replicate is None
    assert abs(res.se - res.se_taylor) < 1e-15


def test_plr_plausible_values_pooling() -> None:
    """SurveyDMLPLR.fit_plausible_values pools M=5 PVs with Rubin variance > within_var."""
    sim = simulate_complex_survey(
        n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, n_pvs=5, pv_noise_sd=0.8, seed=27,
    )
    res = SurveyDMLPLR(n_folds=4).fit_plausible_values(sim["Y_pvs"], sim["D"], sim["X"], sim["design"])
    assert res.pv_results is not None and len(res.pv_results) == 5
    assert res.within_var is not None and res.between_var is not None
    assert res.se ** 2 >= res.within_var
    assert "+rubin" in res.variance_method


def test_irm_ate_recovers_true_effect_and_zero_score() -> None:
    """SurveyDMLIRM (ATE) recovers binary treatment ATE with zero weighted score."""
    sim = simulate_complex_survey(
        n_strata=16, clusters_per_stratum=4, obs_per_cluster=20,
        theta_true=1.8, icc=0.20, treatment_type="binary", seed=28,
    )
    irm = SurveyDMLIRM(target="ATE", n_folds=4, random_state=42)
    res = irm.fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    assert res.model_type == "IRM-ATE"
    assert abs(res.theta - 1.8) < 0.35
    moment = np.dot(res.weights, res.score_values) / np.sum(res.weights)
    assert abs(moment) < 1e-12


def test_irm_atte_recovers_treated_effect_and_zero_score() -> None:
    """SurveyDMLIRM (ATTE) computes valid ATTE with exact zero weighted orthogonal score."""
    sim = simulate_complex_survey(
        n_strata=12, clusters_per_stratum=4, obs_per_cluster=20,
        theta_true=1.6, icc=0.15, treatment_type="binary", seed=29,
    )
    irm = SurveyDMLIRM(target="ATTE", n_folds=4, random_state=42)
    res = irm.fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    assert res.model_type == "IRM-ATTE"
    assert abs(res.theta - 1.6) < 0.45
    moment = np.dot(res.weights, res.score_values) / np.sum(res.weights)
    assert abs(moment) < 1e-12


def test_irm_with_gradient_boosting_learners() -> None:
    """SurveyDMLIRM supports non-linear tree outcome and propensity learners."""
    sim = simulate_complex_survey(
        n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, treatment_type="binary", seed=30,
    )
    irm = SurveyDMLIRM(
        ml_g=GradientBoostingRegressor(max_depth=3, n_estimators=30, random_state=2),
        ml_m=GradientBoostingClassifier(max_depth=3, n_estimators=30, random_state=2),
        target="ATE",
        n_folds=4,
    )
    res = irm.fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    assert np.isfinite(res.theta) and res.se > 0.0
    assert np.min(irm.last_propensity_) >= irm.trim
    assert np.max(irm.last_propensity_) <= 1.0 - irm.trim


def test_irm_rejects_nonbinary_treatment_and_bad_args() -> None:
    """SurveyDMLIRM validates binary D, target string, and trim range."""
    with pytest.raises(ValueError, match="target"):
        SurveyDMLIRM(target="LATE")
    with pytest.raises(ValueError, match="trim"):
        SurveyDMLIRM(trim=0.3)
    sim = simulate_complex_survey(n_strata=4, clusters_per_stratum=2, obs_per_cluster=10, seed=31)
    with pytest.raises(ValueError, match="binary"):
        SurveyDMLIRM(n_folds=2).fit(sim["Y"], sim["D"], sim["X"], sim["design"])


def test_irm_plausible_values_pooling() -> None:
    """SurveyDMLIRM.fit_plausible_values pools M=5 PVs cleanly."""
    sim = simulate_complex_survey(
        n_strata=8, clusters_per_stratum=4, obs_per_cluster=15,
        treatment_type="binary", n_pvs=5, pv_noise_sd=0.5, seed=32,
    )
    res = SurveyDMLIRM(target="ATE", n_folds=4).fit_plausible_values(
        sim["Y_pvs"], sim["D"], sim["X"], sim["design"]
    )
    assert res.pv_results is not None and len(res.pv_results) == 5
    assert res.se > 0.0 and "+rubin" in res.variance_method


def test_irm_theorem2_fast_vs_refit_replicates() -> None:
    """IRM fast replicate perturbation matches Taylor SE and converges to full ML refits."""
    from sklearn.linear_model import LogisticRegression, Ridge

    sim = simulate_complex_survey(
        n_strata=48, clusters_per_stratum=2, obs_per_cluster=40,
        treatment_type="binary", icc=0.12, informative_strength=0.3, seed=33,
    )
    X = sim["X"]
    X_poly = np.column_stack([X, np.sin(X[:, 1]), np.cos(X[:, 1]), X[:, 0] * X[:, 1]])

    res_fast = SurveyDMLIRM(
        ml_g=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0, max_iter=1000),
        target="ATE",
        n_folds=4,
        refit_replicates=False,
    ).fit(sim["Y"], sim["D"], X_poly, sim["design"])
    res_full = SurveyDMLIRM(
        ml_g=Ridge(alpha=1.0),
        ml_m=LogisticRegression(C=1.0, max_iter=1000),
        target="ATE",
        n_folds=4,
        refit_replicates=True,
    ).fit(sim["Y"], sim["D"], X_poly, sim["design"])
    assert abs(res_fast.theta - res_full.theta) < 1e-14
    assert abs(res_fast.se - res_fast.se_taylor) / res_fast.se_taylor < 0.05
    assert abs(res_fast.se - res_full.se) / res_full.se < 0.12


# ---------------------------------------------------------------------------
# 4. Diagnostics and Equivalence Suite
# ---------------------------------------------------------------------------


def test_verify_all_equivalences_below_1e10() -> None:
    """All numerical parity checks pass below 1e-10 on simulated complex survey data."""
    sim = simulate_complex_survey(
        n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, n_pvs=3, seed=55
    )
    d_bin = (sim["D"] >= np.median(sim["D"])).astype(np.float64)
    errs = verify_all_equivalences(
        sim["Y"], sim["D"], d_bin, sim["X"], sim["design"], sim["Y_pvs"]
    )
    for name, val in errs.items():
        assert val < 1e-10, f"Equivalence check {name} exceeded tolerance: {val}"


# ---------------------------------------------------------------------------
# 6. End-to-End Validation
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# 7. CLI Smoke Tests, Summary Dicts, and 100% Public Docstring Coverage
# ---------------------------------------------------------------------------






def test_public_docstring_coverage_100_percent() -> None:
    """Every public class, method, and function in surveydml has a docstring."""
    src_dir = Path(__file__).resolve().parents[1] / "src" / "surveydml"
    missing = []
    for py_file in sorted(src_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                if not ast.get_docstring(node):
                    missing.append(f"{py_file.name}:{node.name}")
                if isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                            if not ast.get_docstring(item):
                                missing.append(f"{py_file.name}:{node.name}.{item.name}")
    assert not missing, f"Missing public docstrings: {missing}"


def test_package_hygiene_zero_chinese_and_zero_local_paths() -> None:
    """Public package directory contains zero CJK characters and zero local paths."""
    pkg_root = Path(__file__).resolve().parents[1]
    forbidden = ("E:" + "\\", "C:" + "\\Users", "OS" + "16_")
    bad_hits = []
    for path in pkg_root.rglob("*"):
        if not path.is_file() or any(
            p in {".git", "__pycache__", ".pytest_cache", "build", "dist", ".venv", "venv", "site"}
            or p.endswith(".egg-info")
            for p in path.parts
        ):
            continue
        if path.suffix in {".npz", ".pyc", ".png", ".pdf"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any("\u4e00" <= ch <= "\u9fff" for ch in text):
            bad_hits.append(f"CJK in {path.name}")
        for tok in forbidden:
            # Exclude this test file's own forbidden literal list
            if path.name != "test_surveydml.py" and tok in text:
                bad_hits.append(f"Forbidden token {tok} in {path.name}")
    assert not bad_hits, f"Hygiene violations: {bad_hits}"


# ---------------------------------------------------------------------------
# 8. Additional Edge-Case & Contract Tests
# ---------------------------------------------------------------------------


def test_design_properties_and_weighted_mean() -> None:
    """SurveyDesign properties and weighted_mean return exact expected values."""
    w = np.array([1.0, 2.0, 3.0, 4.0])
    x = np.array([10.0, 20.0, 30.0, 40.0])
    d = SurveyDesign(weights=w, clusters=np.array([0, 0, 1, 1]), strata=np.array([0, 0, 0, 0]))
    assert d.n_obs == 4
    assert d.n_clusters == 2
    assert d.n_strata == 1
    assert d.n_replicates == 0
    assert d.design_df == 1.0
    assert abs(d.weighted_mean(x) - 30.0) < 1e-14


def test_plr_accepts_1d_covariate_and_unweighted_nuisance_option() -> None:
    """SurveyDMLPLR accepts 1-D X and use_sample_weights_in_nuisance=False."""
    sim = simulate_complex_survey(n_strata=6, clusters_per_stratum=2, obs_per_cluster=12, seed=71)
    est = SurveyDMLPLR(n_folds=3, use_sample_weights_in_nuisance=False)
    res = est.fit(sim["Y"], sim["D"], sim["X"][:, 0], sim["design"])
    assert np.isfinite(res.theta) and res.se > 0.0


def test_dml_rejects_nan_and_mismatched_shapes() -> None:
    """PLR and IRM reject NaN values and length mismatches."""
    sim = simulate_complex_survey(n_strata=4, clusters_per_stratum=2, obs_per_cluster=10, seed=72)
    y_bad = sim["Y"].copy()
    y_bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        SurveyDMLPLR(n_folds=2).fit(y_bad, sim["D"], sim["X"], sim["design"])
    with pytest.raises(ValueError, match="length"):
        SurveyDMLPLR(n_folds=2).fit(sim["Y"][:-1], sim["D"], sim["X"], sim["design"])


def test_fit_plausible_values_rejects_single_column() -> None:
    """fit_plausible_values rejects 1-D or single-column Y_pvs."""
    sim = simulate_complex_survey(n_strata=4, clusters_per_stratum=2, obs_per_cluster=10, seed=73)
    with pytest.raises(ValueError, match="Y_pvs"):
        SurveyDMLPLR(n_folds=2).fit_plausible_values(sim["Y"][:, None], sim["D"], sim["X"], sim["design"])


def test_taylor_rejects_zero_jacobian() -> None:
    """taylor_cluster_variance raises ValueError on zero or NaN jacobian."""
    d = SurveyDesign(weights=np.ones(10))
    with pytest.raises(ValueError, match="jacobian"):
        d.taylor_cluster_variance(np.zeros(10), jacobian=0.0)


def test_simulate_complex_survey_validation() -> None:
    """simulate_complex_survey validates n_strata, clusters_per_stratum, icc, treatment_type."""
    with pytest.raises(ValueError):
        simulate_complex_survey(n_strata=1)
    with pytest.raises(ValueError):
        simulate_complex_survey(clusters_per_stratum=3)
    with pytest.raises(ValueError):
        simulate_complex_survey(icc=0.95)
    with pytest.raises(ValueError):
        simulate_complex_survey(treatment_type="multinomial")




def test_diagnostics_with_propensity_reports_overlap() -> None:
    """compute_diagnostics populates min_propensity and max_propensity when given."""
    sim = simulate_complex_survey(
        n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, treatment_type="binary", seed=75
    )
    irm = SurveyDMLIRM(target="ATE", n_folds=4)
    res = irm.fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    diag = compute_diagnostics(res, sim["design"], propensity=irm.last_propensity_)
    assert diag.min_propensity is not None and diag.max_propensity is not None
    assert 0.0 < diag.min_propensity < diag.max_propensity < 1.0


# ---------------------------------------------------------------------------
# 9. Unified Theorem 3 Tests: Taylor Delta-Method, JKn, Dynamic BR df, 4D Parity
# ---------------------------------------------------------------------------










def test_pipeline_nuisance_routes_sample_weight() -> None:
    """scikit-learn Pipeline nuisance learners receive sample_weight properly."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    sim = simulate_complex_survey(
        n_strata=8, clusters_per_stratum=2, obs_per_cluster=20, informative_strength=0.9, seed=85
    )
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    res_w = SurveyDMLPLR(
        ml_l=pipe, ml_m=pipe, n_folds=4, random_state=7, use_sample_weights_in_nuisance=True
    ).fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    res_u = SurveyDMLPLR(
        ml_l=pipe, ml_m=pipe, n_folds=4, random_state=7, use_sample_weights_in_nuisance=False
    ).fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    # Weighted vs unweighted Pipeline nuisances must produce distinct residuals/estimates.
    assert abs(res_w.theta - res_u.theta) > 1e-6


# ---------------------------------------------------------------------------
# 10. Repeated Cluster-Stratified Cross-Fitting & Observed-Covariate Benchmarking
# ---------------------------------------------------------------------------


def test_repeated_cluster_cross_fitting_plr_and_irm() -> None:
    """n_repeats >= 2 pools S independent cluster splits with split-variance adjustment."""
    sim_c = simulate_complex_survey(
        n_strata=10, clusters_per_stratum=4, obs_per_cluster=16, theta_true=1.8, seed=91
    )
    res_5 = SurveyDMLPLR(n_folds=4, n_repeats=5, random_state=7).fit(
        sim_c["Y"], sim_c["D"], sim_c["X"], sim_c["design"]
    )
    assert abs(res_5.theta - 1.8) < 0.30
    assert np.isfinite(res_5.se) and res_5.se > 0.0
    assert res_5.ci_low < res_5.theta < res_5.ci_high

    sim_b = simulate_complex_survey(
        n_strata=10, clusters_per_stratum=4, obs_per_cluster=16,
        theta_true=1.6, treatment_type="binary", seed=92,
    )
    res_irm = SurveyDMLIRM(target="ATE", n_folds=4, n_repeats=3, random_state=7).fit(
        sim_b["Y"], sim_b["D"], sim_b["X"], sim_b["design"]
    )
    assert abs(res_irm.theta - 1.6) < 0.40
    assert np.isfinite(res_irm.se) and res_irm.se > 0.0


def test_repeated_cross_fitting_plausible_values_and_validation() -> None:
    """fit_plausible_values supports n_repeats >= 2 and rejects n_repeats < 1."""
    with pytest.raises(ValueError, match="n_repeats"):
        SurveyDMLPLR(n_repeats=0)
    with pytest.raises(ValueError, match="n_repeats"):
        SurveyDMLIRM(n_repeats=0)
    sim = simulate_complex_survey(
        n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, n_pvs=3, seed=93
    )
    res = SurveyDMLPLR(n_folds=4, n_repeats=3, random_state=5).fit_plausible_values(
        sim["Y_pvs"], sim["D"], sim["X"], sim["design"]
    )
    assert res.pv_results is not None and len(res.pv_results) == 3
    assert np.isfinite(res.se) and res.se > 0.0









def test_version_and_cli_demo(capsys):
    assert __version__ == "1.0.0"
    assert cli_main(["version"]) == 0
    assert json.loads(capsys.readouterr().out)["version"] == "1.0.0"
    assert cli_main(["demo"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "dml" in out and "diagnostics" in out


def test_diagnostics_deff_decomposition():
    sim = simulate_complex_survey(n_strata=8, clusters_per_stratum=4, obs_per_cluster=15, seed=13)
    res = SurveyDMLPLR(n_folds=4, random_state=13).fit(sim["Y"], sim["D"], sim["X"], sim["design"])
    diag = compute_diagnostics(res, sim["design"])
    assert np.isclose(diag.deff_kish * diag.deff_cluster, diag.deff_total, rtol=1e-10)
    assert diag.effective_n > 0.0
    assert json.dumps(res.summary_dict())
    assert json.dumps(diag.summary_dict())
