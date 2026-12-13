"""Unified complex-survey Double/Debiased Machine Learning engine and estimators.

All causal models inherit from :class:`BaseSurveyDML`, which pairs any pluggable
:class:`~surveydml.scores.OrthogonalScore` with atomic cluster-stratified
cross-fitting, unbiased subpopulation/domain estimation, stratified PSU Taylor
covariance, chunked fast $O(n R q^2)$ linear replicate perturbation (plus
optional full replicate refitting), multivariate Rubin plausible-value pooling,
PSU-level multiplier bootstrap simultaneous bands, and native ``DataFrame`` APIs.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV

from .design import SurveyDesign, rubin_pool, rubin_pool_multivariate
from .heterogeneity import _solve_weighted_linear_score
from .scores import (
    IIVMScore,
    IRMScore,
    LogOddsRatioScore,
    LogRiskRatioScore,
    NonlinearOrthogonalScore,
    OrthogonalScore,
    PLIVScore,
    PLRScore,
    ScoreOutput,
    fit_with_optional_weight,
    predict_proba_clipped,
)
from .types import DMLResult, MultiParamResult


def _count_split_psus(
    clusters: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> int:
    """Count unique PSUs appearing in more than one evaluation fold."""
    seen: Dict[int, int] = {}
    split_psus = set()
    for fold_id, (_, test_idx) in enumerate(splits):
        for cid in np.unique(clusters[test_idx]):
            c = int(cid)
            if c in seen and seen[c] != fold_id:
                split_psus.add(c)
            else:
                seen[c] = fold_id
    return len(split_psus)


def _warn_if_split_psus(
    design: SurveyDesign,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> None:
    """Emit a ``UserWarning`` if custom folds partition any explicit PSU."""
    if not design._has_explicit_clusters:
        return
    n_bad = _count_split_psus(design.clusters, splits)
    if n_bad > 0:
        warnings.warn(
            f"Provided custom splits partition {n_bad} PSU(s) across folds; "
            "use design.cluster_stratified_kfold() to prevent cluster leakage.",
            UserWarning,
            stacklevel=3,
        )


def _validate_yx(Y: np.ndarray, X: np.ndarray, n_obs: int) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(Y, dtype=np.float64)
    x = np.asarray(X, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim != 1 or y.size != n_obs:
        raise ValueError(f"Y must be a 1-D array of length {n_obs}.")
    if x.ndim != 2 or x.shape[0] != n_obs:
        raise ValueError(f"X must be a 2-D array with {n_obs} rows.")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
        raise ValueError("Y and X must be finite.")
    return y, x


def _validate_treatment(D: np.ndarray, n_obs: int, allow_2d: bool = True) -> np.ndarray:
    d = np.asarray(D)
    if d.ndim == 1:
        if d.size != n_obs:
            raise ValueError(f"D must have length {n_obs}.")
        return d
    if allow_2d and d.ndim == 2 and d.shape[0] == n_obs:
        if d.shape[1] == 1:
            return d[:, 0]
        return d
    raise ValueError(f"D must have {n_obs} rows (1-D or 2-D).")


def _inference_from_se(
    theta: float,
    se: float,
    df: float,
    alpha: float,
) -> Tuple[float, float, float, float]:
    """Compute Student-t confidence interval, t-statistic, and two-sided p-value."""
    df_use = max(float(df), 1.0)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_use))
    ci_low = theta - t_crit * se
    ci_high = theta + t_crit * se
    t_stat = theta / se if se > 0.0 else np.inf
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_use)) if np.isfinite(t_stat) else 0.0
    return float(ci_low), float(ci_high), float(t_stat), p_val


def _aggregate_repeated_results(results: List[DMLResult]) -> DMLResult:
    """Combine S independent cross-fitting repeats via Chernozhukov et al. (2018) median rule."""
    if len(results) == 1:
        return results[0]
    first = results[0]
    is_vec = first.theta_vec is not None and first.theta_vec.size > 1

    if not is_vec:
        thetas = np.array([r.theta for r in results], dtype=np.float64)
        theta_med = float(np.median(thetas))
        closest = int(np.argmin(np.abs(thetas - theta_med)))
        rep_res = results[closest]

        def _med_se(vals: Sequence[float]) -> float:
            arr = np.asarray(vals, dtype=np.float64)
            return float(np.sqrt(max(float(np.median(arr ** 2 + (thetas - theta_med) ** 2)), 0.0)))

        se_primary = _med_se([r.se for r in results])
        se_taylor = _med_se([r.se_taylor for r in results])
        se_iid = _med_se([r.se_iid for r in results])
        se_wiid = _med_se([r.se_weighted_iid for r in results])
        se_rep = (
            None
            if any(r.se_replicate is None for r in results)
            else _med_se([float(r.se_replicate) for r in results])
        )
        ci_low, ci_high, t_stat, p_val = _inference_from_se(
            theta_med, se_primary, rep_res.df, rep_res.alpha
        )
        deff = float((se_primary / se_iid) ** 2) if se_iid > 0.0 else 1.0
        return DMLResult(
            theta=theta_med,
            se=se_primary,
            ci_low=ci_low,
            ci_high=ci_high,
            t_stat=t_stat,
            p_value=p_val,
            df=rep_res.df,
            alpha=rep_res.alpha,
            n_obs=rep_res.n_obs,
            n_clusters=rep_res.n_clusters,
            n_strata=rep_res.n_strata,
            n_folds=rep_res.n_folds,
            deff=deff,
            se_iid=se_iid,
            se_weighted_iid=se_wiid,
            se_taylor=se_taylor,
            se_replicate=se_rep,
            variance_method=rep_res.variance_method,
            model_type=rep_res.model_type,
            score_values=rep_res.score_values,
            jacobian=rep_res.jacobian,
            riesz_values=rep_res.riesz_values,
            residual_y=rep_res.residual_y,
            residual_d=rep_res.residual_d,
            weights=rep_res.weights,
            replicate_weights=rep_res.replicate_weights,
            replicate_method=rep_res.replicate_method,
            fay_rho=rep_res.fay_rho,
            replicate_thetas=rep_res.replicate_thetas,
            clusters=rep_res.clusters,
            strata=rep_res.strata,
            stratum_replicates=rep_res.stratum_replicates,
            df_complete=rep_res.df_complete,
            residual_z=rep_res.residual_z,
            influence_values=rep_res.influence_values,
            orthogonal_signal=rep_res.orthogonal_signal,
            domain_mask=rep_res.domain_mask,
            domain_name=rep_res.domain_name,
            n_obs_domain=rep_res.n_obs_domain,
            param_names=rep_res.param_names,
            theta_vec=np.array([theta_med], dtype=np.float64),
            se_vec=np.array([se_primary], dtype=np.float64),
            cov_matrix=np.array([[se_primary ** 2]], dtype=np.float64),
            cov_taylor=np.array([[se_taylor ** 2]], dtype=np.float64),
            cov_replicate=None if se_rep is None else np.array([[se_rep ** 2]], dtype=np.float64),
            cov_iid=np.array([[se_iid ** 2]], dtype=np.float64),
            n_repeats=len(results),
            meta=rep_res.meta,
        )

    # Vector parameter repeated median aggregation.
    th_mat = np.vstack([r.theta_vec for r in results])  # (S, q)
    th_med = np.median(th_mat, axis=0)
    dists = np.linalg.norm(th_mat - th_med[None, :], axis=1)
    rep_res = results[int(np.argmin(dists))]
    q = th_med.size
    # Median-adjusted covariance across splits (coordinatewise split variance inflation).
    cov_list = [r.cov_matrix for r in results]
    cov_med = np.median(np.stack(cov_list, axis=0), axis=0)
    split_outer = np.median(
        np.einsum("si,sj->sij", th_mat - th_med[None, :], th_mat - th_med[None, :]), axis=0
    )
    cov_tot = 0.5 * ((cov_med + split_outer) + (cov_med + split_outer).T)
    se_v = np.sqrt(np.maximum(np.diag(cov_tot), 0.0))
    ci_l0, ci_h0, t0, p0 = _inference_from_se(float(th_med[0]), float(se_v[0]), rep_res.df, rep_res.alpha)
    out = DMLResult(
        theta=float(th_med[0]),
        se=float(se_v[0]),
        ci_low=ci_l0,
        ci_high=ci_h0,
        t_stat=t0,
        p_value=p0,
        df=rep_res.df,
        alpha=rep_res.alpha,
        n_obs=rep_res.n_obs,
        n_clusters=rep_res.n_clusters,
        n_strata=rep_res.n_strata,
        n_folds=rep_res.n_folds,
        deff=rep_res.deff,
        se_iid=rep_res.se_iid,
        se_weighted_iid=rep_res.se_weighted_iid,
        se_taylor=rep_res.se_taylor,
        se_replicate=rep_res.se_replicate,
        variance_method=rep_res.variance_method,
        model_type=rep_res.model_type,
        score_values=rep_res.score_values,
        jacobian=rep_res.jacobian,
        riesz_values=rep_res.riesz_values,
        residual_y=rep_res.residual_y,
        residual_d=rep_res.residual_d,
        weights=rep_res.weights,
        replicate_weights=rep_res.replicate_weights,
        replicate_method=rep_res.replicate_method,
        fay_rho=rep_res.fay_rho,
        replicate_thetas=rep_res.replicate_thetas,
        clusters=rep_res.clusters,
        strata=rep_res.strata,
        stratum_replicates=rep_res.stratum_replicates,
        df_complete=rep_res.df_complete,
        residual_z=rep_res.residual_z,
        influence_values=rep_res.influence_values,
        orthogonal_signal=rep_res.orthogonal_signal,
        domain_mask=rep_res.domain_mask,
        domain_name=rep_res.domain_name,
        n_obs_domain=rep_res.n_obs_domain,
        param_names=rep_res.param_names,
        theta_vec=th_med,
        se_vec=se_v,
        cov_matrix=cov_tot,
        cov_taylor=rep_res.cov_taylor,
        cov_replicate=rep_res.cov_replicate,
        cov_iid=rep_res.cov_iid,
        n_repeats=len(results),
        meta=rep_res.meta,
    )
    return out


def _pool_pv_results(
    pv_results: List[DMLResult],
    design: SurveyDesign,
    alpha: float,
    df_complete_override: Optional[float] = None,
) -> DMLResult:
    """Pool M plausible-value DMLResult objects via Rubin / Barnard-Rubin rules."""
    m_pvs = len(pv_results)
    if m_pvs < 2:
        raise ValueError("fit_plausible_values requires at least M >= 2 plausible values.")
    first = pv_results[0]
    df_com = float(design.design_df if df_complete_override is None else df_complete_override)
    is_vec = first.theta_vec is not None and first.theta_vec.size > 1

    if not is_vec:
        thetas = np.array([r.theta for r in pv_results], dtype=np.float64)
        vars_primary = np.array([r.se ** 2 for r in pv_results], dtype=np.float64)
        vars_taylor = np.array([r.se_taylor ** 2 for r in pv_results], dtype=np.float64)
        vars_iid = np.array([r.se_iid ** 2 for r in pv_results], dtype=np.float64)
        vars_wiid = np.array([r.se_weighted_iid ** 2 for r in pv_results], dtype=np.float64)

        p_prim = rubin_pool(thetas, vars_primary, df_complete=df_com, alpha=alpha)
        p_tay = rubin_pool(thetas, vars_taylor, df_complete=df_com, alpha=alpha)
        p_iid = rubin_pool(thetas, vars_iid, df_complete=df_com, alpha=alpha)
        p_wiid = rubin_pool(thetas, vars_wiid, df_complete=df_com, alpha=alpha)

        se_rep: Optional[float] = None
        if all(r.se_replicate is not None for r in pv_results):
            vars_rep = np.array([float(r.se_replicate) ** 2 for r in pv_results], dtype=np.float64)
            se_rep = float(rubin_pool(thetas, vars_rep, df_complete=df_com, alpha=alpha)["se"])

        deff = float((p_prim["se"] / p_iid["se"]) ** 2) if p_iid["se"] > 0.0 else 1.0
        return DMLResult(
            theta=float(p_prim["theta"]),
            se=float(p_prim["se"]),
            ci_low=float(p_prim["ci_low"]),
            ci_high=float(p_prim["ci_high"]),
            t_stat=float(p_prim["t_stat"]),
            p_value=float(p_prim["p_value"]),
            df=float(p_prim["df"]),
            alpha=float(alpha),
            n_obs=first.n_obs,
            n_clusters=first.n_clusters,
            n_strata=first.n_strata,
            n_folds=first.n_folds,
            deff=deff,
            se_iid=float(p_iid["se"]),
            se_weighted_iid=float(p_wiid["se"]),
            se_taylor=float(p_tay["se"]),
            se_replicate=se_rep,
            variance_method=f"{first.variance_method}+rubin",
            model_type=first.model_type,
            score_values=first.score_values,
            jacobian=first.jacobian,
            riesz_values=first.riesz_values,
            residual_y=first.residual_y,
            residual_d=first.residual_d,
            weights=first.weights,
            replicate_weights=first.replicate_weights,
            replicate_method=first.replicate_method,
            fay_rho=first.fay_rho,
            replicate_thetas=first.replicate_thetas,
            pv_results=pv_results,
            within_var=float(p_prim["within_var"]),
            between_var=float(p_prim["between_var"]),
            fmi=float(p_prim["fmi"]),
            clusters=first.clusters,
            strata=first.strata,
            stratum_replicates=first.stratum_replicates,
            df_complete=df_com,
            residual_z=first.residual_z,
            influence_values=first.influence_values,
            orthogonal_signal=first.orthogonal_signal,
            domain_mask=first.domain_mask,
            domain_name=first.domain_name,
            n_obs_domain=first.n_obs_domain,
            param_names=first.param_names,
            theta_vec=np.array([float(p_prim["theta"])], dtype=np.float64),
            se_vec=np.array([float(p_prim["se"])], dtype=np.float64),
            cov_matrix=np.array([[float(p_prim["total_var"])]], dtype=np.float64),
            cov_taylor=np.array([[float(p_tay["total_var"])]], dtype=np.float64),
            cov_replicate=None if se_rep is None else np.array([[se_rep ** 2]], dtype=np.float64),
            cov_iid=np.array([[float(p_iid["total_var"])]], dtype=np.float64),
            n_repeats=first.n_repeats,
            meta=first.meta,
        )

    # Multivariate Rubin pooling for vector-valued estimands.
    th_m = np.vstack([r.theta_vec for r in pv_results])
    cov_m = np.stack([r.cov_matrix for r in pv_results], axis=0)
    cov_tay_m = np.stack([r.cov_taylor for r in pv_results], axis=0)
    cov_iid_m = np.stack([r.cov_iid for r in pv_results], axis=0)

    pm = rubin_pool_multivariate(th_m, cov_m, df_complete=df_com, alpha=alpha)
    pm_tay = rubin_pool_multivariate(th_m, cov_tay_m, df_complete=df_com, alpha=alpha)
    pm_iid = rubin_pool_multivariate(th_m, cov_iid_m, df_complete=df_com, alpha=alpha)

    cov_rep_pool: Optional[np.ndarray] = None
    if all(r.cov_replicate is not None for r in pv_results):
        cov_rep_m = np.stack([r.cov_replicate for r in pv_results], axis=0)
        cov_rep_pool = rubin_pool_multivariate(th_m, cov_rep_m, df_complete=df_com, alpha=alpha)["cov"]

    q = th_m.shape[1]
    theta_vec = pm["theta"]
    cov_tot = pm["cov"]
    se_vec = pm["se"]
    inv_cov = np.linalg.pinv(cov_tot)
    wald_f = float(theta_vec @ inv_cov @ theta_vec) / float(q)
    wald_p = float(stats.f.sf(wald_f, dfn=q, dfd=max(float(pm["df"]) - float(q) + 1.0, 1.0)))

    se0_iid = float(np.sqrt(max(pm_iid["cov"][0, 0], 0.0)))
    deff0 = float((se_vec[0] / se0_iid) ** 2) if se0_iid > 0.0 else 1.0
    return DMLResult(
        theta=float(theta_vec[0]),
        se=float(se_vec[0]),
        ci_low=float(pm["ci_low"][0]),
        ci_high=float(pm["ci_high"][0]),
        t_stat=float(pm["t_stat"][0]),
        p_value=float(pm["p_value"][0]),
        df=float(pm["df"]),
        alpha=float(alpha),
        n_obs=first.n_obs,
        n_clusters=first.n_clusters,
        n_strata=first.n_strata,
        n_folds=first.n_folds,
        deff=deff0,
        se_iid=se0_iid,
        se_weighted_iid=se0_iid,
        se_taylor=float(np.sqrt(max(pm_tay["cov"][0, 0], 0.0))),
        se_replicate=None if cov_rep_pool is None else float(np.sqrt(max(cov_rep_pool[0, 0], 0.0))),
        variance_method=f"{first.variance_method}+rubin",
        model_type=first.model_type,
        score_values=first.score_values,
        jacobian=first.jacobian,
        riesz_values=first.riesz_values,
        residual_y=first.residual_y,
        residual_d=first.residual_d,
        weights=first.weights,
        replicate_weights=first.replicate_weights,
        replicate_method=first.replicate_method,
        fay_rho=first.fay_rho,
        replicate_thetas=first.replicate_thetas,
        pv_results=pv_results,
        within_var=float(pm["within_cov"][0, 0]),
        between_var=float(pm["between_cov"][0, 0]),
        fmi=float(pm["fmi_vec"][0]),
        clusters=first.clusters,
        strata=first.strata,
        stratum_replicates=first.stratum_replicates,
        df_complete=df_com,
        residual_z=first.residual_z,
        influence_values=first.influence_values,
        orthogonal_signal=first.orthogonal_signal,
        domain_mask=first.domain_mask,
        domain_name=first.domain_name,
        n_obs_domain=first.n_obs_domain,
        param_names=first.param_names,
        theta_vec=theta_vec,
        se_vec=se_vec,
        cov_matrix=cov_tot,
        cov_taylor=pm_tay["cov"],
        cov_replicate=cov_rep_pool,
        cov_iid=pm_iid["cov"],
        wald_stat=wald_f,
        wald_df=q,
        wald_p_value=wald_p,
        n_repeats=first.n_repeats,
        meta={**first.meta, "fmi_vec": pm["fmi_vec"].tolist()},
    )


class BaseSurveyDML:
    """Unified complex-survey DML engine driven by a pluggable :class:`OrthogonalScore`.

    All concrete estimators (:class:`SurveyDMLPLR`, :class:`SurveyDMLPLIV`,
    :class:`SurveyDMLIRM`, :class:`SurveyDMLIIVM`, :class:`CustomSurveyDML`)
    delegate cross-fitting, subpopulation domain masking, Taylor linearization,
    chunked replicate perturbation, full replicate refitting, repeated splits,
    multi-PV Rubin pooling, and PSU multiplier simultaneous bands to this class.
    """

    def __init__(
        self,
        score: OrthogonalScore,
        n_folds: int = 5,
        n_repeats: int = 1,
        alpha: float = 0.05,
        random_state: int = 42,
        use_sample_weights_in_nuisance: bool = True,
        refit_replicates: bool = False,
        n_boot: int = 0,
        boot_dist: str = "normal",
    ) -> None:
        if int(n_repeats) < 1:
            raise ValueError("n_repeats must be an integer >= 1.")
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha must lie in (0, 1).")
        self.score = score
        self.n_folds = int(n_folds)
        self.n_repeats = int(n_repeats)
        self.alpha = float(alpha)
        self.random_state = int(random_state)
        self.use_sample_weights_in_nuisance = bool(use_sample_weights_in_nuisance)
        self.refit_replicates = bool(refit_replicates)
        self.n_boot = int(n_boot)
        self.boot_dist = boot_dist

    def _solve_from_score(
        self,
        score_out: ScoreOutput,
        data: Dict[str, np.ndarray],
        design: SurveyDesign,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
        n_boot: Optional[int] = None,
    ) -> DMLResult:
        """Compute point estimates and full complex-survey inference from a ``ScoreOutput``."""
        psi_a = np.asarray(score_out.psi_a, dtype=np.float64)
        psi_b = np.asarray(score_out.psi_b, dtype=np.float64)
        if psi_a.ndim == 1:
            psi_a = psi_a[:, None, None]
        if psi_b.ndim == 1:
            psi_b = psi_b[:, None]
        n, q, _ = psi_a.shape

        if subpop is not None:
            dom_mask = design.validate_domain_mask(subpop)
            dom_ind = dom_mask.astype(np.float64)
            psi_a_eff = psi_a * dom_ind[:, None, None]
            psi_b_eff = psi_b * dom_ind[:, None]
            df = float(design.domain_df(dom_mask))
            n_dom = int(np.sum(dom_mask))
        else:
            dom_mask = None
            psi_a_eff = psi_a
            psi_b_eff = psi_b
            df = float(design.design_df)
            n_dom = None

        w = design.weights
        w_norm = w / float(np.sum(w))
        J = np.einsum("n,nij->ij", w_norm, psi_a_eff)
        b = np.einsum("n,ni->i", w_norm, psi_b_eff)

        if np.linalg.cond(J) > 1e12:
            if abs(float(np.linalg.det(J))) < 1e-24:
                raise ValueError("Degenerate orthogonal score Jacobian (near-singular J_hat).")
            J_inv = np.linalg.pinv(J)
        else:
            J_inv = np.linalg.inv(J)
        theta_vec = -(J_inv @ b)  # (q,)

        # Score values at theta_hat and exact Woodruff-Binder linearized influence Z_i.
        psi_val = np.einsum("nij,j->ni", psi_a_eff, theta_vec) + psi_b_eff  # (n, q)
        Z_inf = -(w_norm[:, None] * (psi_val @ J_inv.T))  # (n, q)

        cov_taylor = design.taylor_cluster_covariance(Z_inf)
        cov_wiid = design.weighted_iid_covariance(Z_inf)

        # Unweighted i.i.d. sandwich covariance (for classical DEFF_total = Var_survey / Var_iid).
        if subpop is not None:
            idx_d = dom_mask
            n_eff_iid = int(np.sum(idx_d))
            J_unw = np.mean(psi_a[idx_d], axis=0)
            J_unw_inv = np.linalg.pinv(J_unw)
            psi_unw = psi_val[idx_d]
            z_unw = -(psi_unw @ J_unw_inv.T) / float(n_eff_iid)
            diff_unw = z_unw - np.mean(z_unw, axis=0, keepdims=True)
            cov_iid = (float(n_eff_iid) / max(float(n_eff_iid) - 1.0, 1.0)) * (diff_unw.T @ diff_unw)
        else:
            J_unw = np.mean(psi_a, axis=0)
            J_unw_inv = np.linalg.pinv(J_unw)
            z_unw = -(psi_val @ J_unw_inv.T) / float(n)
            diff_unw = z_unw - np.mean(z_unw, axis=0, keepdims=True)
            cov_iid = (float(n) / max(float(n) - 1.0, 1.0)) * (diff_unw.T @ diff_unw)
        cov_iid = 0.5 * (cov_iid + cov_iid.T)

        # Replicate-weight variance engine (fast chunked perturbation or full refit).
        cov_rep: Optional[np.ndarray] = None
        theta_reps_out: Optional[np.ndarray] = None
        if design.replicate_weights is not None and design.replicate_method != "taylor":
            r_count = design.n_replicates
            theta_reps = np.empty((r_count, q), dtype=np.float64)
            if self.refit_replicates:
                for r in range(r_count):
                    w_r = design.replicate_weights[:, r]
                    fit_w_r = w_r if self.use_sample_weights_in_nuisance else np.ones_like(w_r)
                    nuis_r = self.score.cross_fit_nuisances(data, fit_w_r, splits)
                    sc_r = self.score.evaluate(data, nuis_r, w_r)
                    pa_r = sc_r.psi_a if sc_r.psi_a.ndim == 3 else sc_r.psi_a[:, None, None]
                    pb_r = sc_r.psi_b if sc_r.psi_b.ndim == 2 else sc_r.psi_b[:, None]
                    if subpop is not None:
                        pa_r = pa_r * dom_ind[:, None, None]
                        pb_r = pb_r * dom_ind[:, None]
                    w_rn = w_r / float(np.sum(w_r))
                    Jr = np.einsum("n,nij->ij", w_rn, pa_r)
                    br = np.einsum("n,ni->i", w_rn, pb_r)
                    try:
                        theta_reps[r] = -np.linalg.solve(Jr, br)
                    except np.linalg.LinAlgError:
                        theta_reps[r] = -(np.linalg.pinv(Jr) @ br)
            else:
                # Fast O(n R q^2) orthogonal-score perturbation with optional column chunking.
                A_r = design.replicate_dot(psi_a_eff.reshape(n, q * q)).T.reshape(r_count, q, q)
                b_r = design.replicate_dot(psi_b_eff).T  # (R, q)
                if q == 1:
                    denom_r = A_r[:, 0, 0]
                    theta_reps[:, 0] = np.where(
                        np.abs(denom_r) > 1e-15, -b_r[:, 0] / denom_r, theta_vec[0]
                    )
                else:
                    for r in range(r_count):
                        try:
                            theta_reps[r] = -np.linalg.solve(A_r[r], b_r[r])
                        except np.linalg.LinAlgError:
                            theta_reps[r] = -(np.linalg.pinv(A_r[r]) @ b_r[r])
            cov_rep = design.replicate_covariance(theta_vec, theta_reps)
            cov_primary = cov_rep
            var_method = design.replicate_method
            theta_reps_out = theta_reps[:, 0] if q == 1 else theta_reps
        else:
            cov_primary = cov_taylor
            var_method = "taylor"

        se_vec = np.sqrt(np.maximum(np.diag(cov_primary), 0.0))
        se_tay0 = float(np.sqrt(max(cov_taylor[0, 0], 0.0)))
        se_iid0 = float(np.sqrt(max(cov_iid[0, 0], 0.0)))
        se_wiid0 = float(np.sqrt(max(cov_wiid[0, 0], 0.0)))
        se_rep0 = None if cov_rep is None else float(np.sqrt(max(cov_rep[0, 0], 0.0)))

        theta0 = float(theta_vec[0])
        se0 = float(se_vec[0])
        ci_low0, ci_high0, t_stat0, p_val0 = _inference_from_se(theta0, se0, df, self.alpha)
        deff0 = float((se0 / se_iid0) ** 2) if se_iid0 > 0.0 else 1.0

        # Joint Wald F-test for vector treatments (q > 1) and optional multiplier simultaneous bands.
        wald_stat = None
        wald_df = None
        wald_p = None
        if q > 1:
            inv_cov = np.linalg.pinv(cov_primary)
            wald_stat = float(theta_vec @ inv_cov @ theta_vec) / float(q)
            wald_df = q
            wald_p = float(stats.f.sf(wald_stat, dfn=q, dfd=max(df - float(q) + 1.0, 1.0)))

        nb = self.n_boot if n_boot is None else int(n_boot)
        sim_ci_low = None
        sim_ci_high = None
        sim_p_vals = None
        sim_crit = None
        if nb > 0:
            boot = design.psu_multiplier_bootstrap(
                Z_inf,
                n_boot=nb,
                distribution=self.boot_dist,
                random_state=self.random_state,
                alpha=self.alpha,
            )
            sim_crit = float(boot["crit"])
            sim_ci_low = theta_vec - sim_crit * se_vec
            sim_ci_high = theta_vec + sim_crit * se_vec
            with np.errstate(divide="ignore", invalid="ignore"):
                t_vec = np.where(se_vec > 0.0, theta_vec / se_vec, np.inf)
            sim_p_vals = np.array(
                [float(np.mean(boot["max_t_draws"] >= abs(tv))) for tv in t_vec],
                dtype=np.float64,
            )

        # Preserve v0.1.0 scalar PLR/PLIV convention: residual_y = u_hat = y_tilde - theta * d_tilde.
        res_y_out = score_out.residual_y
        if q == 1 and score_out.model_type in {"PLR", "PLIV"}:
            res_y_out = score_out.residual_y - theta0 * score_out.residual_d

        return DMLResult(
            theta=theta0,
            se=se0,
            ci_low=ci_low0,
            ci_high=ci_high0,
            t_stat=t_stat0,
            p_value=p_val0,
            df=df,
            alpha=self.alpha,
            n_obs=design.n_obs,
            n_clusters=design.n_clusters,
            n_strata=design.n_strata,
            n_folds=len(splits),
            deff=deff0,
            se_iid=se_iid0,
            se_weighted_iid=se_wiid0,
            se_taylor=se_tay0,
            se_replicate=se_rep0,
            variance_method=var_method,
            model_type=score_out.model_type,
            score_values=psi_val[:, 0] if q == 1 else psi_val,
            jacobian=float(J[0, 0]),
            riesz_values=score_out.riesz_values,
            residual_y=res_y_out,
            residual_d=score_out.residual_d,
            weights=design.weights,
            replicate_weights=design.replicate_weights,
            replicate_method=design.replicate_method,
            fay_rho=design.fay_rho,
            replicate_thetas=theta_reps_out,
            clusters=design.clusters,
            strata=design.strata,
            stratum_replicates=design.stratum_replicates,
            df_complete=df,
            residual_z=score_out.residual_z,
            influence_values=Z_inf[:, 0] if q == 1 else Z_inf,
            orthogonal_signal=score_out.orthogonal_signal,
            domain_mask=dom_mask,
            domain_name=domain_name,
            n_obs_domain=n_dom,
            param_names=list(score_out.param_names),
            theta_vec=theta_vec,
            se_vec=se_vec,
            cov_matrix=cov_primary,
            cov_taylor=cov_taylor,
            cov_replicate=cov_rep,
            cov_iid=cov_iid,
            sim_ci_low=sim_ci_low,
            sim_ci_high=sim_ci_high,
            sim_p_values=sim_p_vals,
            sim_crit=sim_crit,
            wald_stat=wald_stat,
            wald_df=wald_df,
            wald_p_value=wald_p,
            n_repeats=1,
            meta=score_out.meta or {},
        )

    def _fit_data(
        self,
        data: Dict[str, np.ndarray],
        design: SurveyDesign,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
        n_boot: Optional[int] = None,
    ) -> DMLResult:
        """Fit the pluggable score across 1 or ``n_repeats`` cluster-stratified splits."""
        if splits is not None:
            _warn_if_split_psus(design, splits)
            fit_w = design.weights if self.use_sample_weights_in_nuisance else np.ones(design.n_obs)
            nuis = self.score.cross_fit_nuisances(data, fit_w, splits)
            sc_out = self.score.evaluate(data, nuis, design.weights)
            return self._solve_from_score(
                sc_out, data, design, splits, subpop=subpop, domain_name=domain_name, n_boot=n_boot
            )

        rep_results: List[DMLResult] = []
        fit_w = design.weights if self.use_sample_weights_in_nuisance else np.ones(design.n_obs)
        for rep_idx in range(self.n_repeats):
            sp = design.cluster_stratified_kfold(
                n_splits=self.n_folds,
                random_state=self.random_state + rep_idx * 997,
            )
            nuis = self.score.cross_fit_nuisances(data, fit_w, sp)
            sc_out = self.score.evaluate(data, nuis, design.weights)
            rep_results.append(
                self._solve_from_score(
                    sc_out, data, design, sp, subpop=subpop, domain_name=domain_name, n_boot=n_boot
                )
            )
        return _aggregate_repeated_results(rep_results)

    def _fit_by_domain_data(
        self,
        data: Dict[str, np.ndarray],
        domain_labels: np.ndarray,
        design: SurveyDesign,
        domain_names: Optional[Dict[Any, str]] = None,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        n_boot: int = 1000,
    ) -> MultiParamResult:
        """Estimate scalar causal parameter jointly across all disjoint domains.

        Cross-fits nuisances once on the full atomic cluster-stratified design,
        then constructs the block-diagonal domain score across all domains
        simultaneously so cross-domain covariances, homogeneity Wald F-tests,
        and PSU multiplier simultaneous confidence bands are design-exact.
        """
        dom_arr = np.asarray(domain_labels)
        if dom_arr.ndim != 1 or dom_arr.size != design.n_obs:
            raise ValueError(f"domain_labels must be 1-D of length {design.n_obs}.")
        uniq = np.unique(dom_arr)
        if uniq.size < 2:
            raise ValueError("domain_labels must have at least 2 distinct domains.")

        sp = (
            design.cluster_stratified_kfold(n_splits=self.n_folds, random_state=self.random_state)
            if splits is None
            else splits
        )
        if splits is not None:
            _warn_if_split_psus(design, sp)
        fit_w = design.weights if self.use_sample_weights_in_nuisance else np.ones(design.n_obs)
        nuis = self.score.cross_fit_nuisances(data, fit_w, sp)
        sc_out = self.score.evaluate(data, nuis, design.weights)
        if sc_out.psi_b.shape[1] != 1:
            raise ValueError("fit_by_domain currently supports scalar-parameter models.")

        pa0 = sc_out.psi_a[:, 0, 0]
        pb0 = sc_out.psi_b[:, 0]
        k = uniq.size
        psi_a_dom = np.zeros((design.n_obs, k, k), dtype=np.float64)
        psi_b_dom = np.zeros((design.n_obs, k), dtype=np.float64)
        counts = np.empty(k, dtype=np.int64)
        names: List[str] = []
        dmap = domain_names or {}
        for idx, lv in enumerate(uniq):
            m = dom_arr == lv
            if int(np.sum(m)) < 2:
                raise ValueError(f"Domain {lv!r} has fewer than 2 observations.")
            counts[idx] = int(np.sum(m))
            psi_a_dom[m, idx, idx] = pa0[m]
            psi_b_dom[m, idx] = pb0[m]
            names.append(dmap.get(lv, str(lv)))

        res, _ = _solve_weighted_linear_score(
            psi_a=psi_a_dom,
            psi_b=psi_b_dom,
            design=design,
            alpha=self.alpha,
            param_names=names,
            model_type=f"{sc_out.model_type}[by-domain]",
            n_boot=n_boot,
            boot_dist=self.boot_dist,
            random_state=self.random_state,
            compute_homogeneity=True,
            homogeneity_exclude_intercept=False,
        )
        res.domain_counts = counts
        return res


class CustomSurveyDML(BaseSurveyDML):
    """Complex-survey DML estimator for any user-defined :class:`OrthogonalScore`.

    Users subclass :class:`~surveydml.scores.OrthogonalScore`, pass an instance
    to ``CustomSurveyDML(score)``, and call ``fit(data, design)`` or
    ``fit_plausible_values(Y_pvs, data, design)`` to obtain full complex-survey
    Taylor, replicate, subpopulation, Rubin PV, and simultaneous inference.
    """

    def fit(
        self,
        data: Dict[str, np.ndarray],
        design: SurveyDesign,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
        n_boot: Optional[int] = None,
    ) -> DMLResult:
        """Fit the custom orthogonal score on a data dictionary and ``SurveyDesign``."""
        return self._fit_data(
            data=data,
            design=design,
            splits=splits,
            subpop=subpop,
            domain_name=domain_name,
            n_boot=n_boot,
        )

    def fit_by_domain(
        self,
        data: Dict[str, np.ndarray],
        domain_labels: np.ndarray,
        design: SurveyDesign,
        domain_names: Optional[Dict[Any, str]] = None,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        n_boot: int = 1000,
    ) -> MultiParamResult:
        """Fit a scalar custom orthogonal score jointly across disjoint domains."""
        return self._fit_by_domain_data(
            data=data,
            domain_labels=domain_labels,
            design=design,
            domain_names=domain_names,
            splits=splits,
            n_boot=n_boot,
        )

    def fit_plausible_values(
        self,
        Y_pvs: np.ndarray,
        data: Dict[str, np.ndarray],
        design: SurveyDesign,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit across ``M`` plausible values stored in ``Y_pvs`` and pool via Rubin's rules."""
        y_mat = np.asarray(Y_pvs, dtype=np.float64)
        if y_mat.ndim != 2 or y_mat.shape[0] != design.n_obs or y_mat.shape[1] < 2:
            raise ValueError("Y_pvs must have shape (n_obs, M >= 2).")
        splits = design.cluster_stratified_kfold(n_splits=self.n_folds, random_state=self.random_state)
        pv_res = []
        for m in range(y_mat.shape[1]):
            d_m = dict(data)
            d_m["Y"] = y_mat[:, m]
            pv_res.append(
                self.fit(d_m, design, splits=splits, subpop=subpop, domain_name=domain_name)
            )
        df_com = design.domain_df(subpop) if subpop is not None else design.design_df
        return _pool_pv_results(pv_res, design, alpha=self.alpha, df_complete_override=df_com)


class SurveyDMLPLR(BaseSurveyDML):
    """Complex-survey Partially Linear Regression (PLR) DML estimator.

    Supports scalar or vector-valued continuous treatments ``D``, atomic
    cluster-stratified cross-fitting, unbiased subpopulation/domain estimation,
    all seven linear replicate variance families, stratified PSU Taylor
    covariance, multi-PV Rubin pooling, and native ``DataFrame`` workflows.
    """

    def __init__(
        self,
        ml_l: Optional[Any] = None,
        ml_m: Optional[Any] = None,
        n_folds: int = 5,
        n_repeats: int = 1,
        alpha: float = 0.05,
        random_state: int = 42,
        use_sample_weights_in_nuisance: bool = True,
        refit_replicates: bool = False,
        param_names: Optional[Sequence[str]] = None,
        n_boot: int = 0,
        boot_dist: str = "normal",
    ) -> None:
        self.ml_l = RidgeCV(alphas=np.logspace(-3, 3, 13)) if ml_l is None else ml_l
        self.ml_m = RidgeCV(alphas=np.logspace(-3, 3, 13)) if ml_m is None else ml_m
        self.param_names = None if param_names is None else list(param_names)
        score = PLRScore(ml_l=self.ml_l, ml_m=self.ml_m, param_names=self.param_names)
        super().__init__(
            score=score,
            n_folds=n_folds,
            n_repeats=n_repeats,
            alpha=alpha,
            random_state=random_state,
            use_sample_weights_in_nuisance=use_sample_weights_in_nuisance,
            refit_replicates=refit_replicates,
            n_boot=n_boot,
            boot_dist=boot_dist,
        )

    def fit(
        self,
        Y: np.ndarray,
        D: np.ndarray,
        X: np.ndarray,
        design: SurveyDesign,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
        n_boot: Optional[int] = None,
    ) -> DMLResult:
        """Fit complex-survey PLR DML on arrays ``(Y, D, X)`` and ``design``."""
        y, x = _validate_yx(Y, X, design.n_obs)
        d = np.asarray(_validate_treatment(D, design.n_obs, allow_2d=True), dtype=np.float64)
        if not np.all(np.isfinite(d)):
            raise ValueError("D must be finite.")
        return self._fit_data(
            {"Y": y, "D": d, "X": x},
            design=design,
            splits=splits,
            subpop=subpop,
            domain_name=domain_name,
            n_boot=n_boot,
        )

    def fit_by_domain(
        self,
        Y: np.ndarray,
        D: np.ndarray,
        X: np.ndarray,
        domain_labels: np.ndarray,
        design: SurveyDesign,
        domain_names: Optional[Dict[Any, str]] = None,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        n_boot: int = 1000,
    ) -> MultiParamResult:
        """Estimate scalar PLR jointly across disjoint subpopulation domains."""
        y, x = _validate_yx(Y, X, design.n_obs)
        d = np.asarray(_validate_treatment(D, design.n_obs, allow_2d=False), dtype=np.float64)
        return self._fit_by_domain_data(
            {"Y": y, "D": d, "X": x},
            domain_labels=domain_labels,
            design=design,
            domain_names=domain_names,
            splits=splits,
            n_boot=n_boot,
        )

    def fit_plausible_values(
        self,
        Y_pvs: np.ndarray,
        D: np.ndarray,
        X: np.ndarray,
        design: SurveyDesign,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit PLR across ``M`` plausible values on shared folds and pool via Rubin's rules."""
        y_mat = np.asarray(Y_pvs, dtype=np.float64)
        if y_mat.ndim != 2 or y_mat.shape[0] != design.n_obs or y_mat.shape[1] < 2:
            raise ValueError("Y_pvs must have shape (n_obs, M >= 2).")
        _, x = _validate_yx(y_mat[:, 0], X, design.n_obs)
        d = np.asarray(_validate_treatment(D, design.n_obs, allow_2d=True), dtype=np.float64)
        splits = design.cluster_stratified_kfold(n_splits=self.n_folds, random_state=self.random_state)
        pv_res = [
            self.fit(y_mat[:, m], d, x, design, splits=splits, subpop=subpop, domain_name=domain_name)
            for m in range(y_mat.shape[1])
        ]
        df_com = design.domain_df(subpop) if subpop is not None else design.design_df
        return _pool_pv_results(pv_res, design, alpha=self.alpha, df_complete_override=df_com)

    def fit_df(
        self,
        df: Any,
        y: Union[str, Sequence[str]],
        d: Union[str, Sequence[str]],
        x: Sequence[str],
        design: SurveyDesign,
        subpop: Optional[Union[str, np.ndarray]] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit PLR directly from a ``pandas.DataFrame`` using column names."""
        X_arr = df[list(x)].to_numpy(dtype=np.float64)
        if isinstance(d, str):
            D_arr = df[d].to_numpy(dtype=np.float64)
            self.score._param_names = self.param_names or [d]
        else:
            D_arr = df[list(d)].to_numpy(dtype=np.float64)
            self.score._param_names = self.param_names or list(d)
        sub_mask = None
        if isinstance(subpop, str):
            sub_mask = df[subpop].to_numpy(dtype=bool)
            domain_name = domain_name or subpop
        elif subpop is not None:
            sub_mask = np.asarray(subpop, dtype=bool)
        if isinstance(y, str):
            return self.fit(
                df[y].to_numpy(dtype=np.float64),
                D_arr,
                X_arr,
                design,
                subpop=sub_mask,
                domain_name=domain_name,
            )
        return self.fit_plausible_values(
            df[list(y)].to_numpy(dtype=np.float64),
            D_arr,
            X_arr,
            design,
            subpop=sub_mask,
            domain_name=domain_name,
        )


class SurveyDMLPLIV(BaseSurveyDML):
    """Complex-survey Partially Linear Instrumental Variables (PLIV) DML estimator."""

    def __init__(
        self,
        ml_l: Optional[Any] = None,
        ml_m: Optional[Any] = None,
        ml_r: Optional[Any] = None,
        n_folds: int = 5,
        n_repeats: int = 1,
        alpha: float = 0.05,
        random_state: int = 42,
        use_sample_weights_in_nuisance: bool = True,
        refit_replicates: bool = False,
        param_names: Optional[Sequence[str]] = None,
        n_boot: int = 0,
        boot_dist: str = "normal",
    ) -> None:
        self.ml_l = RidgeCV(alphas=np.logspace(-3, 3, 13)) if ml_l is None else ml_l
        self.ml_m = RidgeCV(alphas=np.logspace(-3, 3, 13)) if ml_m is None else ml_m
        self.ml_r = RidgeCV(alphas=np.logspace(-3, 3, 13)) if ml_r is None else ml_r
        self.param_names = None if param_names is None else list(param_names)
        score = PLIVScore(ml_l=self.ml_l, ml_m=self.ml_m, ml_r=self.ml_r, param_names=self.param_names)
        super().__init__(
            score=score,
            n_folds=n_folds,
            n_repeats=n_repeats,
            alpha=alpha,
            random_state=random_state,
            use_sample_weights_in_nuisance=use_sample_weights_in_nuisance,
            refit_replicates=refit_replicates,
            n_boot=n_boot,
            boot_dist=boot_dist,
        )

    def fit(
        self,
        Y: np.ndarray,
        D: np.ndarray,
        Z: np.ndarray,
        X: np.ndarray,
        design: SurveyDesign,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
        n_boot: Optional[int] = None,
    ) -> DMLResult:
        """Fit complex-survey PLIV DML on arrays ``(Y, D, Z, X)`` and ``design``."""
        y, x = _validate_yx(Y, X, design.n_obs)
        d = np.asarray(_validate_treatment(D, design.n_obs, allow_2d=True), dtype=np.float64)
        z = np.asarray(_validate_treatment(Z, design.n_obs, allow_2d=True), dtype=np.float64)
        if not (np.all(np.isfinite(d)) and np.all(np.isfinite(z))):
            raise ValueError("D and Z must be finite.")
        return self._fit_data(
            {"Y": y, "D": d, "Z": z, "X": x},
            design=design,
            splits=splits,
            subpop=subpop,
            domain_name=domain_name,
            n_boot=n_boot,
        )

    def fit_plausible_values(
        self,
        Y_pvs: np.ndarray,
        D: np.ndarray,
        Z: np.ndarray,
        X: np.ndarray,
        design: SurveyDesign,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit PLIV across ``M`` plausible values on shared folds and pool via Rubin's rules."""
        y_mat = np.asarray(Y_pvs, dtype=np.float64)
        if y_mat.ndim != 2 or y_mat.shape[0] != design.n_obs or y_mat.shape[1] < 2:
            raise ValueError("Y_pvs must have shape (n_obs, M >= 2).")
        _, x = _validate_yx(y_mat[:, 0], X, design.n_obs)
        d = np.asarray(_validate_treatment(D, design.n_obs, allow_2d=True), dtype=np.float64)
        z = np.asarray(_validate_treatment(Z, design.n_obs, allow_2d=True), dtype=np.float64)
        splits = design.cluster_stratified_kfold(n_splits=self.n_folds, random_state=self.random_state)
        pv_res = [
            self.fit(y_mat[:, m], d, z, x, design, splits=splits, subpop=subpop, domain_name=domain_name)
            for m in range(y_mat.shape[1])
        ]
        df_com = design.domain_df(subpop) if subpop is not None else design.design_df
        return _pool_pv_results(pv_res, design, alpha=self.alpha, df_complete_override=df_com)


class SurveyDMLIRM(BaseSurveyDML):
    """Complex-survey Interactive Regression Model (IRM / AIPW) DML estimator.

    Supports binary ``target="ATE"``, binary ``target="ATTE"``, and categorical
    multi-valued ``target="multi_ATE"`` with joint covariance, pairwise contrasts,
    and PSU multiplier simultaneous confidence bands.
    """

    def __init__(
        self,
        ml_g: Optional[Any] = None,
        ml_m: Optional[Any] = None,
        target: str = "ATE",
        n_folds: int = 5,
        n_repeats: int = 1,
        trim: float = 0.02,
        alpha: float = 0.05,
        random_state: int = 42,
        use_sample_weights_in_nuisance: bool = True,
        refit_replicates: bool = False,
        baseline: Optional[Any] = None,
        level_names: Optional[Dict[Any, str]] = None,
        n_boot: int = 0,
        boot_dist: str = "normal",
    ) -> None:
        if not (0.0 < trim < 0.25):
            raise ValueError("trim must lie in (0, 0.25).")
        self.ml_g = RidgeCV(alphas=np.logspace(-3, 3, 13)) if ml_g is None else ml_g
        self.ml_m = LogisticRegression(max_iter=1000) if ml_m is None else ml_m
        self.target = target.upper()
        self.trim = float(trim)
        self.last_propensity_: Optional[np.ndarray] = None
        score = IRMScore(
            ml_g=self.ml_g,
            ml_m=self.ml_m,
            target=target,
            trim=trim,
            baseline=baseline,
            level_names=level_names,
        )
        super().__init__(
            score=score,
            n_folds=n_folds,
            n_repeats=n_repeats,
            alpha=alpha,
            random_state=random_state,
            use_sample_weights_in_nuisance=use_sample_weights_in_nuisance,
            refit_replicates=refit_replicates,
            n_boot=n_boot,
            boot_dist=boot_dist,
        )

    def fit(
        self,
        Y: np.ndarray,
        D: np.ndarray,
        X: np.ndarray,
        design: SurveyDesign,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
        n_boot: Optional[int] = None,
    ) -> DMLResult:
        """Fit binary or multi-valued complex-survey IRM on ``(Y, D, X)``."""
        y, x = _validate_yx(Y, X, design.n_obs)
        d = _validate_treatment(D, design.n_obs, allow_2d=False)
        res = self._fit_data(
            {"Y": y, "D": d, "X": x},
            design=design,
            splits=splits,
            subpop=subpop,
            domain_name=domain_name,
            n_boot=n_boot,
        )
        if "m_hat" in res.meta:
            self.last_propensity_ = res.meta["m_hat"]
        elif "e_hat" in res.meta:
            self.last_propensity_ = res.meta["e_hat"]
        return res

    def fit_by_domain(
        self,
        Y: np.ndarray,
        D: np.ndarray,
        X: np.ndarray,
        domain_labels: np.ndarray,
        design: SurveyDesign,
        domain_names: Optional[Dict[Any, str]] = None,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        n_boot: int = 1000,
    ) -> MultiParamResult:
        """Estimate binary IRM jointly across disjoint subpopulation domains."""
        y, x = _validate_yx(Y, X, design.n_obs)
        d = _validate_treatment(D, design.n_obs, allow_2d=False)
        return self._fit_by_domain_data(
            {"Y": y, "D": d, "X": x},
            domain_labels=domain_labels,
            design=design,
            domain_names=domain_names,
            splits=splits,
            n_boot=n_boot,
        )

    def fit_plausible_values(
        self,
        Y_pvs: np.ndarray,
        D: np.ndarray,
        X: np.ndarray,
        design: SurveyDesign,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit IRM across ``M`` plausible values on shared folds and pool via Rubin's rules."""
        y_mat = np.asarray(Y_pvs, dtype=np.float64)
        if y_mat.ndim != 2 or y_mat.shape[0] != design.n_obs or y_mat.shape[1] < 2:
            raise ValueError("Y_pvs must have shape (n_obs, M >= 2).")
        _, x = _validate_yx(y_mat[:, 0], X, design.n_obs)
        d = _validate_treatment(D, design.n_obs, allow_2d=False)
        splits = design.cluster_stratified_kfold(n_splits=self.n_folds, random_state=self.random_state)
        pv_res = [
            self.fit(y_mat[:, m], d, x, design, splits=splits, subpop=subpop, domain_name=domain_name)
            for m in range(y_mat.shape[1])
        ]
        df_com = design.domain_df(subpop) if subpop is not None else design.design_df
        return _pool_pv_results(pv_res, design, alpha=self.alpha, df_complete_override=df_com)

    def fit_df(
        self,
        df: Any,
        y: Union[str, Sequence[str]],
        d: str,
        x: Sequence[str],
        design: SurveyDesign,
        subpop: Optional[Union[str, np.ndarray]] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit IRM directly from a ``pandas.DataFrame`` using column names."""
        X_arr = df[list(x)].to_numpy(dtype=np.float64)
        D_arr = df[d].to_numpy()
        sub_mask = None
        if isinstance(subpop, str):
            sub_mask = df[subpop].to_numpy(dtype=bool)
            domain_name = domain_name or subpop
        elif subpop is not None:
            sub_mask = np.asarray(subpop, dtype=bool)
        if isinstance(y, str):
            return self.fit(
                df[y].to_numpy(dtype=np.float64),
                D_arr,
                X_arr,
                design,
                subpop=sub_mask,
                domain_name=domain_name,
            )
        return self.fit_plausible_values(
            df[list(y)].to_numpy(dtype=np.float64),
            D_arr,
            X_arr,
            design,
            subpop=sub_mask,
            domain_name=domain_name,
        )


class SurveyDMLIIVM(BaseSurveyDML):
    """Complex-survey Interactive Instrumental Variable Model (IIVM / LATE) DML estimator.

    Estimates the design-consistent Local Average Treatment Effect (LATE) for a
    binary treatment ``D in {0, 1}`` and binary instrument ``Z in {0, 1}`` under
    complex multistage sampling, reporting first-stage compliance in ``result.meta``.
    """

    def __init__(
        self,
        ml_g: Optional[Any] = None,
        ml_m: Optional[Any] = None,
        ml_r: Optional[Any] = None,
        n_folds: int = 5,
        n_repeats: int = 1,
        trim: float = 0.02,
        always_takers: bool = True,
        never_takers: bool = True,
        alpha: float = 0.05,
        random_state: int = 42,
        use_sample_weights_in_nuisance: bool = True,
        refit_replicates: bool = False,
    ) -> None:
        if not (0.0 < trim < 0.25):
            raise ValueError("trim must lie in (0, 0.25).")
        self.ml_g = RidgeCV(alphas=np.logspace(-3, 3, 13)) if ml_g is None else ml_g
        self.ml_m = LogisticRegression(max_iter=1000) if ml_m is None else ml_m
        self.ml_r = LogisticRegression(max_iter=1000) if ml_r is None else ml_r
        self.trim = float(trim)
        score = IIVMScore(
            ml_g=self.ml_g,
            ml_m=self.ml_m,
            ml_r=self.ml_r,
            trim=trim,
            always_takers=always_takers,
            never_takers=never_takers,
        )
        super().__init__(
            score=score,
            n_folds=n_folds,
            n_repeats=n_repeats,
            alpha=alpha,
            random_state=random_state,
            use_sample_weights_in_nuisance=use_sample_weights_in_nuisance,
            refit_replicates=refit_replicates,
        )

    def fit(
        self,
        Y: np.ndarray,
        D: np.ndarray,
        Z: np.ndarray,
        X: np.ndarray,
        design: SurveyDesign,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit complex-survey binary IIVM (LATE) on ``(Y, D, Z, X)``."""
        y, x = _validate_yx(Y, X, design.n_obs)
        d = np.asarray(_validate_treatment(D, design.n_obs, allow_2d=False), dtype=np.float64)
        z = np.asarray(_validate_treatment(Z, design.n_obs, allow_2d=False), dtype=np.float64)
        return self._fit_data(
            {"Y": y, "D": d, "Z": z, "X": x},
            design=design,
            splits=splits,
            subpop=subpop,
            domain_name=domain_name,
        )

    def fit_plausible_values(
        self,
        Y_pvs: np.ndarray,
        D: np.ndarray,
        Z: np.ndarray,
        X: np.ndarray,
        design: SurveyDesign,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit IIVM across ``M`` plausible values on shared folds and pool via Rubin's rules."""
        y_mat = np.asarray(Y_pvs, dtype=np.float64)
        if y_mat.ndim != 2 or y_mat.shape[0] != design.n_obs or y_mat.shape[1] < 2:
            raise ValueError("Y_pvs must have shape (n_obs, M >= 2).")
        _, x = _validate_yx(y_mat[:, 0], X, design.n_obs)
        d = np.asarray(_validate_treatment(D, design.n_obs, allow_2d=False), dtype=np.float64)
        z = np.asarray(_validate_treatment(Z, design.n_obs, allow_2d=False), dtype=np.float64)
        splits = design.cluster_stratified_kfold(n_splits=self.n_folds, random_state=self.random_state)
        pv_res = [
            self.fit(y_mat[:, m], d, z, x, design, splits=splits, subpop=subpop, domain_name=domain_name)
            for m in range(y_mat.shape[1])
        ]
        df_com = design.domain_df(subpop) if subpop is not None else design.design_df
        return _pool_pv_results(pv_res, design, alpha=self.alpha, df_complete_override=df_com)


def _solve_damped_newton(
    score: NonlinearOrthogonalScore,
    data: Dict[str, np.ndarray],
    nuisances: Dict[str, np.ndarray],
    weights: np.ndarray,
    dom_ind: Optional[np.ndarray],
    theta_init: np.ndarray,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
    """Solve ``sum_i w_norm_i * I_D_i * psi(W_i; theta) = 0`` via damped Newton-Raphson."""
    w_eff = weights if dom_ind is None else weights * dom_ind
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        raise ValueError("Design weights must have strictly positive sum.")
    w_norm = weights / w_sum
    w_eff_norm = w_eff / w_sum

    theta = np.asarray(theta_init, dtype=np.float64).ravel().copy()
    q = theta.size

    def _eval_psi(th: np.ndarray) -> np.ndarray:
        raw = np.asarray(score.score(th, data, nuisances, weights), dtype=np.float64)
        if raw.ndim == 1:
            raw = raw[:, None]
        return raw if dom_ind is None else raw * dom_ind[:, None]

    def _eval_jac(th: np.ndarray) -> np.ndarray:
        raw = np.asarray(score.jacobian(th, data, nuisances, weights), dtype=np.float64)
        if raw.ndim == 1:
            raw = raw[:, None, None]
        elif raw.ndim == 2:
            raw = raw[:, :, None]
        return raw if dom_ind is None else raw * dom_ind[:, None, None]

    psi_mat = _eval_psi(theta)
    F = np.einsum("n,ni->i", w_norm, psi_mat)
    norm_F = float(np.linalg.norm(F))
    converged = float(np.max(np.abs(F))) <= tol
    n_iter = 0

    for it in range(1, max_iter + 1):
        if converged:
            break
        n_iter = it
        J_obs = _eval_jac(theta)
        J = np.einsum("n,nij->ij", w_norm, J_obs)
        try:
            delta = -np.linalg.solve(J, F)
        except np.linalg.LinAlgError:
            delta = -(np.linalg.pinv(J) @ F)

        step = 1.0
        accepted = False
        for _ in range(15):
            cand = theta + step * delta
            if not np.all(np.isfinite(cand)):
                step *= 0.5
                continue
            psi_c = _eval_psi(cand)
            F_c = np.einsum("n,ni->i", w_norm, psi_c)
            norm_Fc = float(np.linalg.norm(F_c))
            if np.isfinite(norm_Fc) and (norm_Fc <= (1.0 - 1e-4 * step) * norm_F or norm_Fc <= tol):
                theta = cand
                psi_mat = psi_c
                F = F_c
                norm_F = norm_Fc
                accepted = True
                break
            step *= 0.5

        if not accepted:
            break
        if float(np.max(np.abs(F))) <= tol or float(np.max(np.abs(step * delta))) <= tol:
            converged = True
            break

    J_obs_final = _eval_jac(theta)
    J_final = np.einsum("n,nij->ij", w_norm, J_obs_final)
    return theta, psi_mat, J_final, converged, n_iter


class SurveyDMLNonlinear:
    """General complex-survey nonlinear Neyman-orthogonal Z-estimation engine.

    Solves any smooth nonlinear estimating equation
    ``E_w[I_D * psi(W_i; theta_0, eta_0)] = 0`` via damped Newton-Raphson with
    Armijo backtracking, computing exact Woodruff-Binder Taylor covariance
    (with FPC, lonely-PSU, and calibration projections), exact warm-started
    Newton or fast 1-step replicate perturbation across all seven replicate
    families, unbiased subpopulation domains, multivariate Rubin pooling, and
    PSU-level multiplier bootstrap simultaneous confidence bands.
    """

    def __init__(
        self,
        score: NonlinearOrthogonalScore,
        n_folds: int = 5,
        n_repeats: int = 1,
        alpha: float = 0.05,
        random_state: int = 42,
        use_sample_weights_in_nuisance: bool = True,
        refit_replicates: bool = False,
        replicate_solver: str = "newton",
        max_iter: int = 50,
        tol: float = 1e-10,
        n_boot: int = 0,
        boot_dist: str = "normal",
    ) -> None:
        if not isinstance(score, NonlinearOrthogonalScore):
            raise TypeError("score must be an instance of NonlinearOrthogonalScore.")
        if int(n_repeats) < 1:
            raise ValueError("n_repeats must be an integer >= 1.")
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha must lie in (0, 1).")
        if replicate_solver not in {"newton", "onestep"}:
            raise ValueError("replicate_solver must be 'newton' or 'onestep'.")
        self.score = score
        self.n_folds = int(n_folds)
        self.n_repeats = int(n_repeats)
        self.alpha = float(alpha)
        self.random_state = int(random_state)
        self.use_sample_weights_in_nuisance = bool(use_sample_weights_in_nuisance)
        self.refit_replicates = bool(refit_replicates)
        self.replicate_solver = replicate_solver
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_boot = int(n_boot)
        self.boot_dist = boot_dist

    def _fit_single_split(
        self,
        data: Dict[str, np.ndarray],
        design: SurveyDesign,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
        n_boot: Optional[int] = None,
    ) -> DMLResult:
        """Fit nonlinear orthogonal score on one atomic cluster-stratified split."""
        fit_w = design.weights if self.use_sample_weights_in_nuisance else np.ones(design.n_obs)
        nuis = self.score.cross_fit_nuisances(data, fit_w, splits)

        if subpop is not None:
            dom_mask = design.validate_domain_mask(subpop)
            dom_ind = dom_mask.astype(np.float64)
            df = float(design.domain_df(dom_mask))
            n_dom = int(np.sum(dom_mask))
        else:
            dom_mask = None
            dom_ind = None
            df = float(design.design_df)
            n_dom = None

        th_init = np.asarray(
            self.score.initial_guess(data, nuis, design.weights, subpop_mask=dom_mask),
            dtype=np.float64,
        ).ravel()
        q = th_init.size
        n = design.n_obs

        theta_vec, psi_val, J, converged, n_iter = _solve_damped_newton(
            self.score,
            data,
            nuis,
            design.weights,
            dom_ind,
            th_init,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        if np.linalg.cond(J) > 1e12:
            if abs(float(np.linalg.det(J))) < 1e-24:
                raise ValueError("Degenerate nonlinear score Jacobian (near-singular J_hat).")
            J_inv = np.linalg.pinv(J)
        else:
            J_inv = np.linalg.inv(J)

        w_norm = design.weights / float(np.sum(design.weights))
        Z_inf = -(w_norm[:, None] * (psi_val @ J_inv.T))
        cov_taylor = design.taylor_cluster_covariance(Z_inf)
        cov_wiid = design.weighted_iid_covariance(Z_inf)

        # Unweighted i.i.d. sandwich covariance for classical DEFF_total.
        J_obs_full = np.asarray(
            self.score.jacobian(theta_vec, data, nuis, design.weights), dtype=np.float64
        )
        if J_obs_full.ndim == 1:
            J_obs_full = J_obs_full[:, None, None]
        elif J_obs_full.ndim == 2:
            J_obs_full = J_obs_full[:, :, None]
        if dom_mask is not None:
            n_eff = int(np.sum(dom_mask))
            J_unw_inv = np.linalg.pinv(np.mean(J_obs_full[dom_mask], axis=0))
            z_unw = -(psi_val[dom_mask] @ J_unw_inv.T) / float(n_eff)
        else:
            n_eff = n
            J_unw_inv = np.linalg.pinv(np.mean(J_obs_full, axis=0))
            z_unw = -(psi_val @ J_unw_inv.T) / float(n_eff)
        diff_unw = z_unw - np.mean(z_unw, axis=0, keepdims=True)
        cov_iid = (float(n_eff) / max(float(n_eff) - 1.0, 1.0)) * (diff_unw.T @ diff_unw)
        cov_iid = 0.5 * (cov_iid + cov_iid.T)

        cov_rep: Optional[np.ndarray] = None
        theta_reps_out: Optional[np.ndarray] = None
        if design.replicate_weights is not None and design.replicate_method != "taylor":
            r_count = design.n_replicates
            theta_reps = np.empty((r_count, q), dtype=np.float64)
            if self.refit_replicates:
                for r in range(r_count):
                    w_r = design.replicate_weights[:, r]
                    fit_w_r = w_r if self.use_sample_weights_in_nuisance else np.ones_like(w_r)
                    nuis_r = self.score.cross_fit_nuisances(data, fit_w_r, splits)
                    th_r, _, _, _, _ = _solve_damped_newton(
                        self.score,
                        data,
                        nuis_r,
                        w_r,
                        dom_ind,
                        theta_vec,
                        max_iter=self.max_iter,
                        tol=self.tol,
                    )
                    theta_reps[r] = th_r
            elif self.replicate_solver == "onestep":
                J_eff = J_obs_full if dom_ind is None else J_obs_full * dom_ind[:, None, None]
                J_r = design.replicate_dot(J_eff.reshape(n, q * q)).T.reshape(r_count, q, q)
                F_r = design.replicate_dot(psi_val).T  # (R, q)
                for r in range(r_count):
                    try:
                        theta_reps[r] = theta_vec - np.linalg.solve(J_r[r], F_r[r])
                    except np.linalg.LinAlgError:
                        theta_reps[r] = theta_vec - (np.linalg.pinv(J_r[r]) @ F_r[r])
            else:
                for r in range(r_count):
                    w_r = design.replicate_weights[:, r]
                    th_r, _, _, _, _ = _solve_damped_newton(
                        self.score,
                        data,
                        nuis,
                        w_r,
                        dom_ind,
                        theta_vec,
                        max_iter=self.max_iter,
                        tol=self.tol,
                    )
                    theta_reps[r] = th_r
            cov_rep = design.replicate_covariance(theta_vec, theta_reps)
            cov_primary = cov_rep
            var_method = design.replicate_method
            theta_reps_out = theta_reps[:, 0] if q == 1 else theta_reps
        else:
            cov_primary = cov_taylor
            var_method = "taylor"

        se_vec = np.sqrt(np.maximum(np.diag(cov_primary), 0.0))
        se_tay0 = float(np.sqrt(max(cov_taylor[0, 0], 0.0)))
        se_iid0 = float(np.sqrt(max(cov_iid[0, 0], 0.0)))
        se_wiid0 = float(np.sqrt(max(cov_wiid[0, 0], 0.0)))
        se_rep0 = None if cov_rep is None else float(np.sqrt(max(cov_rep[0, 0], 0.0)))
        theta0 = float(theta_vec[0])
        se0 = float(se_vec[0])
        ci_low0, ci_high0, t_stat0, p_val0 = _inference_from_se(theta0, se0, df, self.alpha)
        deff0 = float((se0 / se_iid0) ** 2) if se_iid0 > 0.0 else 1.0

        wald_stat = None
        wald_df = None
        wald_p = None
        if q > 1:
            inv_cov = np.linalg.pinv(cov_primary)
            wald_stat = float(theta_vec @ inv_cov @ theta_vec) / float(q)
            wald_df = q
            wald_p = float(stats.f.sf(wald_stat, dfn=q, dfd=max(df - float(q) + 1.0, 1.0)))

        nb = self.n_boot if n_boot is None else int(n_boot)
        sim_ci_low = sim_ci_high = sim_p_vals = sim_crit = None
        if nb > 0:
            boot = design.psu_multiplier_bootstrap(
                Z_inf,
                n_boot=nb,
                distribution=self.boot_dist,
                random_state=self.random_state,
                alpha=self.alpha,
            )
            sim_crit = float(boot["crit"])
            sim_ci_low = theta_vec - sim_crit * se_vec
            sim_ci_high = theta_vec + sim_crit * se_vec
            with np.errstate(divide="ignore", invalid="ignore"):
                t_vec = np.where(se_vec > 0.0, theta_vec / se_vec, np.inf)
            sim_p_vals = np.array(
                [float(np.mean(boot["max_t_draws"] >= abs(tv))) for tv in t_vec],
                dtype=np.float64,
            )

        diag_arr = self.score.diagnostics_arrays(theta_vec, data, nuis, design.weights)
        meta_out = dict(diag_arr.get("meta", {}))
        meta_out.update(
            {
                "converged": bool(converged),
                "n_iter": int(n_iter),
                "max_abs_score": float(np.max(np.abs(np.einsum("n,ni->i", w_norm, psi_val)))),
                "replicate_solver": self.replicate_solver,
            }
        )
        pnames = self.score.get_param_names(data, nuis, q)

        return DMLResult(
            theta=theta0,
            se=se0,
            ci_low=ci_low0,
            ci_high=ci_high0,
            t_stat=t_stat0,
            p_value=p_val0,
            df=df,
            alpha=self.alpha,
            n_obs=design.n_obs,
            n_clusters=design.n_clusters,
            n_strata=design.n_strata,
            n_folds=len(splits),
            deff=deff0,
            se_iid=se_iid0,
            se_weighted_iid=se_wiid0,
            se_taylor=se_tay0,
            se_replicate=se_rep0,
            variance_method=var_method,
            model_type=self.score.model_type,
            score_values=psi_val[:, 0] if q == 1 else psi_val,
            jacobian=float(J[0, 0]),
            riesz_values=np.asarray(diag_arr["riesz_values"], dtype=np.float64),
            residual_y=np.asarray(diag_arr["residual_y"], dtype=np.float64),
            residual_d=np.asarray(diag_arr["residual_d"], dtype=np.float64),
            weights=design.weights,
            replicate_weights=design.replicate_weights,
            replicate_method=design.replicate_method,
            fay_rho=design.fay_rho,
            replicate_thetas=theta_reps_out,
            clusters=design.clusters,
            strata=design.strata,
            stratum_replicates=design.stratum_replicates,
            df_complete=df,
            influence_values=Z_inf[:, 0] if q == 1 else Z_inf,
            domain_mask=dom_mask,
            domain_name=domain_name,
            n_obs_domain=n_dom,
            param_names=list(pnames),
            theta_vec=theta_vec,
            se_vec=se_vec,
            cov_matrix=cov_primary,
            cov_taylor=cov_taylor,
            cov_replicate=cov_rep,
            cov_iid=cov_iid,
            sim_ci_low=sim_ci_low,
            sim_ci_high=sim_ci_high,
            sim_p_values=sim_p_vals,
            sim_crit=sim_crit,
            wald_stat=wald_stat,
            wald_df=wald_df,
            wald_p_value=wald_p,
            n_repeats=1,
            meta=meta_out,
        )

    def fit(
        self,
        data: Dict[str, np.ndarray],
        design: SurveyDesign,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
        n_boot: Optional[int] = None,
    ) -> DMLResult:
        """Fit the nonlinear Neyman-orthogonal score on a data dictionary."""
        if splits is not None:
            _warn_if_split_psus(design, splits)
            return self._fit_single_split(
                data, design, splits, subpop=subpop, domain_name=domain_name, n_boot=n_boot
            )
        rep_results: List[DMLResult] = []
        for rep_idx in range(self.n_repeats):
            sp = design.cluster_stratified_kfold(
                n_splits=self.n_folds, random_state=self.random_state + rep_idx * 997
            )
            rep_results.append(
                self._fit_single_split(
                    data, design, sp, subpop=subpop, domain_name=domain_name, n_boot=n_boot
                )
            )
        return _aggregate_repeated_results(rep_results)

    def fit_plausible_values(
        self,
        Y_pvs: np.ndarray,
        other_data: Dict[str, np.ndarray],
        design: SurveyDesign,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit a nonlinear orthogonal score across ``M`` plausible values and pool via Rubin."""
        y_mat = np.asarray(Y_pvs, dtype=np.float64)
        if y_mat.ndim != 2 or y_mat.shape[0] != design.n_obs or y_mat.shape[1] < 2:
            raise ValueError("Y_pvs must have shape (n_obs, M >= 2).")
        splits = design.cluster_stratified_kfold(n_splits=self.n_folds, random_state=self.random_state)
        pv_res = []
        for m in range(y_mat.shape[1]):
            d_m = dict(other_data)
            d_m["Y"] = y_mat[:, m]
            pv_res.append(
                self.fit(d_m, design, splits=splits, subpop=subpop, domain_name=domain_name)
            )
        df_com = design.domain_df(subpop) if subpop is not None else design.design_df
        return _pool_pv_results(pv_res, design, alpha=self.alpha, df_complete_override=df_com)


class SurveyDMLQTE:
    """Complex-survey Quantile Treatment Effect (QTE) DML estimator.

    Estimates counterfactual quantile differences
    ``QTE(tau) = Q_tau(Y(1)) - Q_tau(Y(0))`` for binary treatment
    ``D in {0, 1}`` across one or multiple quantiles ``tau in (0, 1)``.
    Cross-fits conditional CDFs ``F_d(y | X)`` on an adaptive quantile grid
    with enforced monotonicity and solves the Neyman-orthogonal AIPW CDF
    equation via exact bisection. Computes Bahadur-linearized stratified PSU
    Taylor covariance (with FPC, lonely-PSU, and calibration projections),
    fast exact replicate-weight bisection (or 1-step perturbation) across all
    seven replicate families, and simultaneous PSU multiplier confidence bands
    across multiple quantiles.
    """

    def __init__(
        self,
        ml_f: Optional[Any] = None,
        ml_m: Optional[Any] = None,
        quantiles: Union[float, Sequence[float]] = 0.5,
        n_grid: int = 25,
        trim: float = 0.02,
        n_folds: int = 5,
        alpha: float = 0.05,
        random_state: int = 42,
        use_sample_weights_in_nuisance: bool = True,
        replicate_solver: str = "bisect",
        bandwidth: Optional[float] = None,
        n_boot: int = 0,
        boot_dist: str = "normal",
    ) -> None:
        if not (0.0 < trim < 0.25):
            raise ValueError("trim must lie in (0, 0.25).")
        if replicate_solver not in {"bisect", "onestep"}:
            raise ValueError("replicate_solver must be 'bisect' or 'onestep'.")
        if isinstance(quantiles, (int, float, np.floating)):
            q_list = [float(quantiles)]
        else:
            q_list = [float(t) for t in quantiles]
        if len(q_list) < 1 or any(not (0.0 < t < 1.0) for t in q_list):
            raise ValueError("All quantiles must lie strictly in (0, 1).")
        self.ml_f = LogisticRegression(max_iter=1000) if ml_f is None else ml_f
        self.ml_m = LogisticRegression(max_iter=1000) if ml_m is None else ml_m
        self.quantiles = q_list
        self.n_grid = max(int(n_grid), 5)
        self.trim = float(trim)
        self.n_folds = int(n_folds)
        self.alpha = float(alpha)
        self.random_state = int(random_state)
        self.use_sample_weights_in_nuisance = bool(use_sample_weights_in_nuisance)
        self.replicate_solver = replicate_solver
        self.bandwidth = bandwidth
        self.n_boot = int(n_boot)
        self.boot_dist = boot_dist

    @staticmethod
    def _eval_cdf_interp(
        q_val: float, knots: np.ndarray, F_knots: np.ndarray
    ) -> np.ndarray:
        """Linearly interpolate cross-fitted conditional CDF ``F_d(q | X)`` from knots."""
        idx = int(np.searchsorted(knots, q_val, side="right")) - 1
        if idx < 0:
            return F_knots[:, 0]
        if idx >= knots.size - 1:
            return F_knots[:, -1]
        y0, y1 = float(knots[idx]), float(knots[idx + 1])
        lam = (q_val - y0) / max(y1 - y0, 1e-15)
        return (1.0 - lam) * F_knots[:, idx] + lam * F_knots[:, idx + 1]

    @staticmethod
    def _bisect_quantile(
        tau: float,
        knots: np.ndarray,
        S_knots: np.ndarray,
        Y_sorted: np.ndarray,
        cum_ipw: np.ndarray,
        w_denom: float,
        n_steps: int = 55,
    ) -> float:
        """Solve ``Psi_d(q) = tau`` in O(log n) per step via exact bisection."""
        lo = float(knots[0])
        hi = float(knots[-1])
        inv_den = 1.0 / max(w_denom, 1e-15)
        for _ in range(n_steps):
            mid = 0.5 * (lo + hi)
            idx_k = int(np.searchsorted(knots, mid, side="right")) - 1
            if idx_k < 0:
                s_val = float(S_knots[0])
            elif idx_k >= knots.size - 1:
                s_val = float(S_knots[-1])
            else:
                lam = (mid - float(knots[idx_k])) / max(float(knots[idx_k + 1] - knots[idx_k]), 1e-15)
                s_val = (1.0 - lam) * float(S_knots[idx_k]) + lam * float(S_knots[idx_k + 1])
            pos = int(np.searchsorted(Y_sorted, mid, side="right"))
            ipw_val = float(cum_ipw[pos - 1]) if pos > 0 else 0.0
            cdf_val = (s_val + ipw_val) * inv_den
            if cdf_val < tau:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _weighted_kde_at(
        self, Y: np.ndarray, w_arm: np.ndarray, q_eval: float
    ) -> float:
        """Evaluate positive Hajek-weighted Gaussian kernel density at ``q_eval``."""
        pos_m = w_arm > 0.0
        y_u = Y[pos_m]
        w_u = w_arm[pos_m]
        w_s = float(np.sum(w_u))
        if w_s <= 0.0 or y_u.size < 2:
            return 1e-3
        wn = w_u / w_s
        mu = float(np.dot(wn, y_u))
        var = max(float(np.dot(wn, (y_u - mu) ** 2)), 1e-12)
        sd = float(np.sqrt(var))
        n_eff = float(1.0 / max(float(np.sum(wn * wn)), 1e-15))
        bw = float(self.bandwidth) if self.bandwidth is not None else max(1.06 * sd * (n_eff ** -0.2), 1e-6 * max(sd, 1.0))
        u = (q_eval - y_u) / bw
        dens = float(np.dot(wn, np.exp(-0.5 * u * u)) / (bw * np.sqrt(2.0 * np.pi)))
        return max(dens, 1e-6 / max(sd, 1.0))

    def fit(
        self,
        Y: np.ndarray,
        D: np.ndarray,
        X: np.ndarray,
        design: SurveyDesign,
        splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
        n_boot: Optional[int] = None,
    ) -> DMLResult:
        """Fit complex-survey QTE across requested quantile(s)."""
        y, x = _validate_yx(Y, X, design.n_obs)
        d = np.asarray(_validate_treatment(D, design.n_obs, allow_2d=False), dtype=np.float64)
        uniq_d = np.unique(d)
        if not np.all(np.isin(uniq_d, [0.0, 1.0])) or uniq_d.size < 2:
            raise ValueError("SurveyDMLQTE requires binary treatment D in {0, 1} with both values.")

        if splits is None:
            sp = design.cluster_stratified_kfold(n_splits=self.n_folds, random_state=self.random_state)
        else:
            _warn_if_split_psus(design, splits)
            sp = splits

        n = design.n_obs
        fit_w = design.weights if self.use_sample_weights_in_nuisance else np.ones(n, dtype=np.float64)

        # Build interior quantile grid + strict bracketing boundary knots.
        y_min, y_max = float(np.min(y)), float(np.max(y))
        span = max(y_max - y_min, 1e-6)
        grid_probs = np.linspace(0.02, 0.98, self.n_grid)
        inner_knots = np.unique(np.quantile(y, grid_probs))
        knots = np.concatenate([[y_min - 0.1 * span], inner_knots, [y_max + 0.1 * span]])
        n_knots = knots.size

        m_hat = np.empty(n, dtype=np.float64)
        F0_knots = np.zeros((n, n_knots), dtype=np.float64)
        F1_knots = np.zeros((n, n_knots), dtype=np.float64)
        F0_knots[:, -1] = 1.0
        F1_knots[:, -1] = 1.0

        for train_idx, test_idx in sp:
            X_tr, X_te = x[train_idx], x[test_idx]
            Y_tr, D_tr, w_tr = y[train_idx], d[train_idx], fit_w[train_idx]
            idx0 = D_tr == 0.0
            idx1 = D_tr == 1.0
            if not np.any(idx0) or not np.any(idx1):
                raise ValueError("Each training fold must contain both D=0 and D=1 observations.")
            mod_m = fit_with_optional_weight(self.ml_m, X_tr, D_tr.astype(np.int64), w_tr)
            m_hat[test_idx] = predict_proba_clipped(mod_m, X_te, trim=self.trim)

            for km in range(1, n_knots - 1):
                thresh = float(knots[km])
                ind0 = (Y_tr[idx0] <= thresh).astype(np.int64)
                if np.unique(ind0).size < 2:
                    F0_knots[test_idx, km] = float(ind0[0])
                else:
                    mod_f0 = fit_with_optional_weight(self.ml_f, X_tr[idx0], ind0, w_tr[idx0])
                    F0_knots[test_idx, km] = predict_proba_clipped(mod_f0, X_te, trim=1e-6)
                ind1 = (Y_tr[idx1] <= thresh).astype(np.int64)
                if np.unique(ind1).size < 2:
                    F1_knots[test_idx, km] = float(ind1[0])
                else:
                    mod_f1 = fit_with_optional_weight(self.ml_f, X_tr[idx1], ind1, w_tr[idx1])
                    F1_knots[test_idx, km] = predict_proba_clipped(mod_f1, X_te, trim=1e-6)

        # Enforce monotonicity across knots for every observation.
        F0_knots = np.clip(np.maximum.accumulate(F0_knots, axis=1), 0.0, 1.0)
        F1_knots = np.clip(np.maximum.accumulate(F1_knots, axis=1), 0.0, 1.0)
        F0_knots[:, 0] = 0.0
        F1_knots[:, 0] = 0.0
        F0_knots[:, -1] = 1.0
        F1_knots[:, -1] = 1.0

        if subpop is not None:
            dom_mask = design.validate_domain_mask(subpop)
            dom_ind = dom_mask.astype(np.float64)
            df = float(design.domain_df(dom_mask))
            n_dom = int(np.sum(dom_mask))
        else:
            dom_mask = None
            dom_ind = np.ones(n, dtype=np.float64)
            df = float(design.design_df)
            n_dom = None

        a1 = (d / m_hat) * dom_ind
        a0 = ((1.0 - d) / (1.0 - m_hat)) * dom_ind
        c1 = (dom_ind - a1)[:, None] * F1_knots  # (n, n_knots)
        c0 = (dom_ind - a0)[:, None] * F0_knots

        order = np.argsort(y, kind="mergesort")
        y_sorted = y[order]

        w = design.weights
        w_dom_sum = float(np.dot(w, dom_ind))
        S1_full = w @ c1
        S0_full = w @ c0
        cum_ipw1_full = np.cumsum((w * a1)[order])
        cum_ipw0_full = np.cumsum((w * a0)[order])

        q_dim = len(self.quantiles)
        q1_hat = np.empty(q_dim, dtype=np.float64)
        q0_hat = np.empty(q_dim, dtype=np.float64)
        f1_hat = np.empty(q_dim, dtype=np.float64)
        f0_hat = np.empty(q_dim, dtype=np.float64)
        phi_mat = np.empty((n, q_dim), dtype=np.float64)

        for k, tau in enumerate(self.quantiles):
            q1 = self._bisect_quantile(tau, knots, S1_full, y_sorted, cum_ipw1_full, w_dom_sum)
            q0 = self._bisect_quantile(tau, knots, S0_full, y_sorted, cum_ipw0_full, w_dom_sum)
            q1_hat[k] = q1
            q0_hat[k] = q0
            f1 = self._weighted_kde_at(y, w * a1, q1)
            f0 = self._weighted_kde_at(y, w * a0, q0)
            f1_hat[k] = f1
            f0_hat[k] = f0

            F1_q = self._eval_cdf_interp(q1, knots, F1_knots)
            F0_q = self._eval_cdf_interp(q0, knots, F0_knots)
            psi1 = dom_ind * (F1_q + (d / m_hat) * ((y <= q1).astype(np.float64) - F1_q) - tau)
            psi0 = dom_ind * (F0_q + ((1.0 - d) / (1.0 - m_hat)) * ((y <= q0).astype(np.float64) - F0_q) - tau)
            phi_mat[:, k] = (-psi1 / f1) + (psi0 / f0)

        theta_vec = q1_hat - q0_hat
        w_dom_norm = w / max(w_dom_sum, 1e-15)
        Z_inf = w_dom_norm[:, None] * phi_mat

        cov_taylor = design.taylor_cluster_covariance(Z_inf)
        cov_wiid = design.weighted_iid_covariance(Z_inf)

        # Unweighted i.i.d. variance.
        if dom_mask is not None:
            n_eff = int(np.sum(dom_mask))
            z_u = phi_mat[dom_mask] / float(n_eff)
        else:
            n_eff = n
            z_u = phi_mat / float(n_eff)
        diff_u = z_u - np.mean(z_u, axis=0, keepdims=True)
        cov_iid = (float(n_eff) / max(float(n_eff) - 1.0, 1.0)) * (diff_u.T @ diff_u)
        cov_iid = 0.5 * (cov_iid + cov_iid.T)

        cov_rep: Optional[np.ndarray] = None
        theta_reps_out: Optional[np.ndarray] = None
        if design.replicate_weights is not None and design.replicate_method != "taylor":
            r_count = design.n_replicates
            theta_reps = np.empty((r_count, q_dim), dtype=np.float64)
            w_dom_r = design.replicate_dot(dom_ind)  # (R,)
            if self.replicate_solver == "onestep":
                delta_r = design.replicate_dot(phi_mat).T / np.maximum(w_dom_r[:, None], 1e-15)
                theta_reps = theta_vec[None, :] + delta_r
            else:
                S1_reps = design.replicate_dot(c1).T  # (R, n_knots)
                S0_reps = design.replicate_dot(c0).T
                W_ord = design.replicate_weights[order, :]
                a1_ord = a1[order]
                a0_ord = a0[order]
                for r in range(r_count):
                    wr_ord = W_ord[:, r]
                    cum1_r = np.cumsum(wr_ord * a1_ord)
                    cum0_r = np.cumsum(wr_ord * a0_ord)
                    wd_r = float(w_dom_r[r])
                    for k, tau in enumerate(self.quantiles):
                        q1_r = self._bisect_quantile(tau, knots, S1_reps[r], y_sorted, cum1_r, wd_r)
                        q0_r = self._bisect_quantile(tau, knots, S0_reps[r], y_sorted, cum0_r, wd_r)
                        theta_reps[r, k] = q1_r - q0_r
            cov_rep = design.replicate_covariance(theta_vec, theta_reps)
            cov_primary = cov_rep
            var_method = design.replicate_method
            theta_reps_out = theta_reps[:, 0] if q_dim == 1 else theta_reps
        else:
            cov_primary = cov_taylor
            var_method = "taylor"

        se_vec = np.sqrt(np.maximum(np.diag(cov_primary), 0.0))
        se_tay0 = float(np.sqrt(max(cov_taylor[0, 0], 0.0)))
        se_iid0 = float(np.sqrt(max(cov_iid[0, 0], 0.0)))
        se_wiid0 = float(np.sqrt(max(cov_wiid[0, 0], 0.0)))
        se_rep0 = None if cov_rep is None else float(np.sqrt(max(cov_rep[0, 0], 0.0)))
        theta0 = float(theta_vec[0])
        se0 = float(se_vec[0])
        ci_low0, ci_high0, t_stat0, p_val0 = _inference_from_se(theta0, se0, df, self.alpha)
        deff0 = float((se0 / se_iid0) ** 2) if se_iid0 > 0.0 else 1.0

        wald_stat = wald_df = wald_p = None
        if q_dim > 1:
            inv_cov = np.linalg.pinv(cov_primary)
            wald_stat = float(theta_vec @ inv_cov @ theta_vec) / float(q_dim)
            wald_df = q_dim
            wald_p = float(stats.f.sf(wald_stat, dfn=q_dim, dfd=max(df - float(q_dim) + 1.0, 1.0)))

        nb = self.n_boot if n_boot is None else int(n_boot)
        sim_ci_low = sim_ci_high = sim_p_vals = sim_crit = None
        if nb > 0:
            boot = design.psu_multiplier_bootstrap(
                Z_inf,
                n_boot=nb,
                distribution=self.boot_dist,
                random_state=self.random_state,
                alpha=self.alpha,
            )
            sim_crit = float(boot["crit"])
            sim_ci_low = theta_vec - sim_crit * se_vec
            sim_ci_high = theta_vec + sim_crit * se_vec
            with np.errstate(divide="ignore", invalid="ignore"):
                t_vec = np.where(se_vec > 0.0, theta_vec / se_vec, np.inf)
            sim_p_vals = np.array(
                [float(np.mean(boot["max_t_draws"] >= abs(tv))) for tv in t_vec],
                dtype=np.float64,
            )

        pnames = [f"QTE({t:g})" for t in self.quantiles]
        model_lbl = f"QTE({self.quantiles[0]:g})" if q_dim == 1 else f"QTE({q_dim})"
        riesz = d / m_hat - (1.0 - d) / (1.0 - m_hat)

        return DMLResult(
            theta=theta0,
            se=se0,
            ci_low=ci_low0,
            ci_high=ci_high0,
            t_stat=t_stat0,
            p_value=p_val0,
            df=df,
            alpha=self.alpha,
            n_obs=design.n_obs,
            n_clusters=design.n_clusters,
            n_strata=design.n_strata,
            n_folds=len(sp),
            deff=deff0,
            se_iid=se_iid0,
            se_weighted_iid=se_wiid0,
            se_taylor=se_tay0,
            se_replicate=se_rep0,
            variance_method=var_method,
            model_type=model_lbl,
            score_values=phi_mat[:, 0] if q_dim == 1 else phi_mat,
            jacobian=-1.0,
            riesz_values=riesz,
            residual_y=y - np.where(d == 1.0, q1_hat[0], q0_hat[0]),
            residual_d=d,
            weights=design.weights,
            replicate_weights=design.replicate_weights,
            replicate_method=design.replicate_method,
            fay_rho=design.fay_rho,
            replicate_thetas=theta_reps_out,
            clusters=design.clusters,
            strata=design.strata,
            stratum_replicates=design.stratum_replicates,
            df_complete=df,
            influence_values=Z_inf[:, 0] if q_dim == 1 else Z_inf,
            domain_mask=dom_mask,
            domain_name=domain_name,
            n_obs_domain=n_dom,
            param_names=pnames,
            theta_vec=theta_vec,
            se_vec=se_vec,
            cov_matrix=cov_primary,
            cov_taylor=cov_taylor,
            cov_replicate=cov_rep,
            cov_iid=cov_iid,
            sim_ci_low=sim_ci_low,
            sim_ci_high=sim_ci_high,
            sim_p_values=sim_p_vals,
            sim_crit=sim_crit,
            wald_stat=wald_stat,
            wald_df=wald_df,
            wald_p_value=wald_p,
            n_repeats=1,
            meta={
                "quantiles": list(self.quantiles),
                "q1_hat": q1_hat.tolist(),
                "q0_hat": q0_hat.tolist(),
                "f1_hat": f1_hat.tolist(),
                "f0_hat": f0_hat.tolist(),
                "m_hat": m_hat,
                "replicate_solver": self.replicate_solver,
            },
        )

    def fit_plausible_values(
        self,
        Y_pvs: np.ndarray,
        D: np.ndarray,
        X: np.ndarray,
        design: SurveyDesign,
        subpop: Optional[np.ndarray] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit complex-survey QTE across ``M`` plausible values and pool via Rubin."""
        y_mat = np.asarray(Y_pvs, dtype=np.float64)
        if y_mat.ndim != 2 or y_mat.shape[0] != design.n_obs or y_mat.shape[1] < 2:
            raise ValueError("Y_pvs must have shape (n_obs, M >= 2).")
        splits = design.cluster_stratified_kfold(n_splits=self.n_folds, random_state=self.random_state)
        pv_res = [
            self.fit(y_mat[:, m], D, X, design, splits=splits, subpop=subpop, domain_name=domain_name)
            for m in range(y_mat.shape[1])
        ]
        df_com = design.domain_df(subpop) if subpop is not None else design.design_df
        return _pool_pv_results(pv_res, design, alpha=self.alpha, df_complete_override=df_com)

    def fit_df(
        self,
        df: Any,
        y: Union[str, Sequence[str]],
        d: str,
        x: Sequence[str],
        design: SurveyDesign,
        subpop: Optional[Union[str, np.ndarray]] = None,
        domain_name: Optional[str] = None,
    ) -> DMLResult:
        """Fit QTE directly from a ``pandas.DataFrame`` using column names."""
        X_arr = df[list(x)].to_numpy(dtype=np.float64)
        D_arr = df[d].to_numpy(dtype=np.float64)
        sub_mask = None
        if isinstance(subpop, str):
            sub_mask = df[subpop].to_numpy(dtype=bool)
            domain_name = domain_name or subpop
        elif subpop is not None:
            sub_mask = np.asarray(subpop, dtype=bool)
        if isinstance(y, str):
            return self.fit(
                df[y].to_numpy(dtype=np.float64),
                D_arr,
                X_arr,
                design,
                subpop=sub_mask,
                domain_name=domain_name,
            )
        return self.fit_plausible_values(
            df[list(y)].to_numpy(dtype=np.float64),
            D_arr,
            X_arr,
            design,
            subpop=sub_mask,
            domain_name=domain_name,
        )
