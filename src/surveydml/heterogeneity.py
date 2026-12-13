"""Complex-survey heterogeneous treatment effects (GATE and BLP) with simultaneous inference.

Estimates Group Average Treatment Effects (GATE) and Best Linear Predictors of
Conditional Average Treatment Effects (BLP; Chernozhukov et al. 2018; Semenova
and Chernozhukov 2021) directly from cross-fitted Neyman-orthogonal scores
stored in a :class:`~surveydml.types.DMLResult`, propagating stratified PSU
Taylor covariance, all seven linear replicate variance families, multi-PV Rubin
pooling, homogeneity Wald F-tests, and PSU-level multiplier bootstrap
simultaneous confidence bands.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .design import SurveyDesign, rubin_pool_multivariate
from .types import DMLResult, MultiParamResult


def _solve_weighted_linear_score(
    psi_a: np.ndarray,
    psi_b: np.ndarray,
    design: SurveyDesign,
    alpha: float,
    param_names: List[str],
    model_type: str,
    n_boot: int = 1000,
    boot_dist: str = "normal",
    random_state: int = 42,
    compute_homogeneity: bool = False,
    homogeneity_exclude_intercept: bool = False,
) -> Tuple[MultiParamResult, np.ndarray]:
    """Solve linear orthogonal score ``psi_a @ theta + psi_b = 0`` with joint survey inference."""
    n, q, _ = psi_a.shape
    w = design.weights
    w_sum = float(np.sum(w))
    w_norm = w / w_sum

    # Full-sample Jacobian J = E_w[psi_a] and RHS b = E_w[psi_b].
    J = np.einsum("n,nij->ij", w_norm, psi_a)
    b = np.einsum("n,ni->i", w_norm, psi_b)
    if np.linalg.cond(J) > 1e12:
        J_inv = np.linalg.pinv(J)
    else:
        J_inv = np.linalg.inv(J)
    theta = -(J_inv @ b)

    # Observation-level score psi_i(theta) and Taylor influence matrix Z_i.
    psi_val = np.einsum("nij,j->ni", psi_a, theta) + psi_b  # (n, q)
    Z_inf = -(w_norm[:, None] * (psi_val @ J_inv.T))  # (n, q)

    cov_taylor = design.taylor_cluster_covariance(Z_inf)
    cov_iid = design.weighted_iid_covariance(Z_inf)

    cov_rep: Optional[np.ndarray] = None
    theta_reps: Optional[np.ndarray] = None
    if design.replicate_weights is not None and design.replicate_method != "taylor":
        r_count = design.n_replicates
        psi_a_flat = psi_a.reshape(n, q * q)
        A_r = design.replicate_dot(psi_a_flat).T.reshape(r_count, q, q)
        b_r = design.replicate_dot(psi_b).T  # (R, q)
        theta_reps = np.empty((r_count, q), dtype=np.float64)
        for r in range(r_count):
            try:
                theta_reps[r] = -np.linalg.solve(A_r[r], b_r[r])
            except np.linalg.LinAlgError:
                theta_reps[r] = -(np.linalg.pinv(A_r[r]) @ b_r[r])
        cov_rep = design.replicate_covariance(theta, theta_reps)
        cov_primary = cov_rep
        var_method = design.replicate_method
    else:
        cov_primary = cov_taylor
        var_method = "taylor"

    se = np.sqrt(np.maximum(np.diag(cov_primary), 0.0))
    df = float(design.design_df)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(df, 1.0)))
    ci_low = theta - t_crit * se
    ci_high = theta + t_crit * se
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(se > 0.0, theta / se, np.inf)
    p_value = np.where(np.isfinite(t_stat), 2.0 * stats.t.sf(np.abs(t_stat), df=max(df, 1.0)), 0.0)
    deff = np.maximum(np.diag(cov_primary), 0.0) / np.maximum(np.diag(cov_iid), 1e-30)

    # PSU-level multiplier bootstrap simultaneous confidence bands.
    sim_ci_low = None
    sim_ci_high = None
    sim_p = None
    sim_crit = None
    sim_method = None
    if n_boot > 0 and q >= 1:
        boot = design.psu_multiplier_bootstrap(
            Z_inf,
            n_boot=n_boot,
            distribution=boot_dist,
            random_state=random_state,
            alpha=alpha,
        )
        sim_crit = float(boot["crit"])
        sim_ci_low = theta - sim_crit * se
        sim_ci_high = theta + sim_crit * se
        max_t_draws = boot["max_t_draws"]
        sim_p = np.array(
            [float(np.mean(max_t_draws >= abs(tv))) for tv in t_stat], dtype=np.float64
        )
        sim_method = f"psu_multiplier_{boot_dist}"

    # Overall joint Wald F-test H0: theta = 0.
    inv_cov = np.linalg.pinv(cov_primary)
    wald_chi2 = float(theta @ inv_cov @ theta)
    wald_f = wald_chi2 / float(q)
    df_denom = max(df - float(q) + 1.0, 1.0)
    wald_p = float(stats.f.sf(wald_f, dfn=q, dfd=df_denom))

    # Homogeneity / heterogeneity Wald F-test.
    hom_f = None
    hom_df = None
    hom_p = None
    if compute_homogeneity and q >= 2:
        if homogeneity_exclude_intercept:
            # H0: slope coefficients beta_1 = ... = beta_{q-1} = 0 (for BLP).
            L = np.zeros((q - 1, q), dtype=np.float64)
            for j in range(q - 1):
                L[j, j + 1] = 1.0
        else:
            # H0: theta_1 = theta_2 = ... = theta_q (for GATE).
            L = np.zeros((q - 1, q), dtype=np.float64)
            for j in range(q - 1):
                L[j, j] = 1.0
                L[j, j + 1] = -1.0
        diff_v = L @ theta
        cov_l = L @ cov_primary @ L.T
        chi2_h = float(diff_v @ np.linalg.pinv(cov_l) @ diff_v)
        hom_df = q - 1
        hom_f = chi2_h / float(hom_df)
        hom_p = float(stats.f.sf(hom_f, dfn=hom_df, dfd=max(df - float(hom_df) + 1.0, 1.0)))

    res = MultiParamResult(
        param_names=param_names,
        theta=theta,
        se=se,
        cov=cov_primary,
        ci_low=ci_low,
        ci_high=ci_high,
        t_stat=t_stat,
        p_value=p_value,
        df=df,
        alpha=alpha,
        deff=deff,
        n_obs=design.n_obs,
        n_clusters=design.n_clusters,
        n_strata=design.n_strata,
        model_type=model_type,
        variance_method=var_method,
        cov_taylor=cov_taylor,
        cov_replicate=cov_rep,
        cov_iid=cov_iid,
        sim_ci_low=sim_ci_low,
        sim_ci_high=sim_ci_high,
        sim_p_value=sim_p,
        sim_crit=sim_crit,
        sim_method=sim_method,
        wald_stat=wald_f,
        wald_df=q,
        wald_p_value=wald_p,
        homogeneity_wald_stat=hom_f,
        homogeneity_wald_df=hom_df,
        homogeneity_wald_p_value=hom_p,
    )
    return res, Z_inf


def _build_heterogeneity_scores(
    result: DMLResult,
    basis: np.ndarray,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct orthogonal linear score ``(psi_a, psi_b)`` for GATE or BLP.

    - For binary IRM-ATE (or any result carrying an orthogonal pseudo-outcome
      ``orthogonal_signal``), regresses ``Gamma_i`` on ``basis`` via design-weighted
      projection: ``psi_a = -B_i B_i'``, ``psi_b = B_i Gamma_i``.
    - For scalar PLR, uses the Robinson interaction orthogonal score
      ``U_i = d_tilde_i * B_i``, ``psi_a = -U_i U_i'``, ``psi_b = U_i * y_tilde_i``.
    """
    B = np.asarray(basis, dtype=np.float64)
    if B.ndim == 1:
        B = B[:, None]
    n, q = B.shape

    if result.model_type.startswith("IRM-ATE") and result.orthogonal_signal is not None:
        gamma = np.asarray(result.orthogonal_signal, dtype=np.float64).ravel()
        if gamma.size != n:
            raise ValueError("basis row count must match result.n_obs.")
        if mode == "gate":
            # Disjoint group indicators: B_i B_i' is diagonal with indicator on diag.
            psi_a = -np.einsum("ni,nj->nij", B, B)
        else:
            psi_a = -np.einsum("ni,nj->nij", B, B)
        psi_b = B * gamma[:, None]
        return psi_a, psi_b

    if result.model_type == "PLR":
        d_tilde = np.asarray(result.residual_d, dtype=np.float64).ravel()
        # Recover reduced-form outcome residual y_tilde = Y - l_hat = res_y + theta * d_tilde.
        y_tilde = np.asarray(result.residual_y, dtype=np.float64).ravel() + float(result.theta) * d_tilde
        if d_tilde.size != n:
            raise ValueError("basis row count must match result.n_obs.")
        U = B * d_tilde[:, None]  # (n, q)
        psi_a = -np.einsum("ni,nj->nij", U, U)
        psi_b = U * y_tilde[:, None]
        return psi_a, psi_b

    if result.orthogonal_signal is not None and np.asarray(result.orthogonal_signal).ndim == 1:
        gamma = np.asarray(result.orthogonal_signal, dtype=np.float64).ravel()
        psi_a = -np.einsum("ni,nj->nij", B, B)
        psi_b = B * gamma[:, None]
        return psi_a, psi_b

    raise ValueError(
        f"SurveyGATE/SurveyBLP supports scalar PLR and binary IRM-ATE results; got '{result.model_type}'."
    )


class SurveyGATE:
    """Design-based Group Average Treatment Effect (GATE) estimator.

    Computes subgroup-specific treatment effects, full cross-group design
    covariance matrices, an overall homogeneity Wald F-test
    (``H0: theta_1 = ... = theta_K``), and PSU-level multiplier bootstrap
    simultaneous confidence bands across all groups. Automatically pools across
    multiple plausible values via multivariate Rubin's rules when passed a
    multi-PV :class:`~surveydml.types.DMLResult`.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        n_boot: int = 1000,
        boot_dist: str = "normal",
        random_state: int = 42,
    ) -> None:
        self.alpha = float(alpha)
        self.n_boot = int(n_boot)
        self.boot_dist = boot_dist
        self.random_state = int(random_state)

    def fit(
        self,
        result: DMLResult,
        groups: np.ndarray,
        design: SurveyDesign,
        group_names: Optional[Dict[Any, str]] = None,
    ) -> MultiParamResult:
        """Estimate GATE across categorical ``groups`` from a fitted ``DMLResult``."""
        g_arr = np.asarray(groups)
        if g_arr.ndim != 1 or g_arr.size != design.n_obs:
            raise ValueError(f"groups must be a 1-D array of length {design.n_obs}.")
        uniq = np.unique(g_arr)
        if uniq.size < 2:
            raise ValueError("groups must contain at least 2 distinct categories.")
        k = uniq.size
        B = np.zeros((design.n_obs, k), dtype=np.float64)
        counts = np.empty(k, dtype=np.int64)
        names: List[str] = []
        gmap = group_names or {}
        for idx, lv in enumerate(uniq):
            m = g_arr == lv
            B[m, idx] = 1.0
            counts[idx] = int(np.sum(m))
            names.append(gmap.get(lv, str(lv)))

        return _fit_heterogeneity_core(
            result=result,
            basis=B,
            design=design,
            param_names=names,
            mode="gate",
            model_type=f"GATE({result.model_type})",
            alpha=self.alpha,
            n_boot=self.n_boot,
            boot_dist=self.boot_dist,
            random_state=self.random_state,
            compute_homogeneity=True,
            homogeneity_exclude_intercept=False,
            domain_counts=counts,
        )


class SurveyBLP:
    """Design-based Best Linear Predictor (BLP) of CATE under complex sampling.

    Projects the cross-fitted Neyman-orthogonal treatment effect signal onto
    user-specified effect-modifier features ``B(X)`` (optionally prepending an
    intercept), with exact complex-survey covariance, joint heterogeneity Wald
    F-test (``H0: beta_modifiers = 0``), and PSU multiplier simultaneous bands.
    """

    def __init__(
        self,
        add_intercept: bool = True,
        alpha: float = 0.05,
        n_boot: int = 1000,
        boot_dist: str = "normal",
        random_state: int = 42,
    ) -> None:
        self.add_intercept = bool(add_intercept)
        self.alpha = float(alpha)
        self.n_boot = int(n_boot)
        self.boot_dist = boot_dist
        self.random_state = int(random_state)

    def fit(
        self,
        result: DMLResult,
        modifiers: np.ndarray,
        design: SurveyDesign,
        modifier_names: Optional[Sequence[str]] = None,
    ) -> MultiParamResult:
        """Fit the design-weighted BLP on effect-modifier matrix ``modifiers``."""
        M = np.asarray(modifiers, dtype=np.float64)
        if M.ndim == 1:
            M = M[:, None]
        if M.shape[0] != design.n_obs:
            raise ValueError(f"modifiers must have {design.n_obs} rows.")
        p = M.shape[1]
        m_names = (
            list(modifier_names)
            if modifier_names is not None
            else [f"B_{j+1}" for j in range(p)]
        )
        if len(m_names) != p:
            raise ValueError("modifier_names length must match modifiers.shape[1].")
        if self.add_intercept:
            B = np.column_stack([np.ones(design.n_obs, dtype=np.float64), M])
            names = ["Intercept"] + m_names
        else:
            B = M
            names = m_names

        return _fit_heterogeneity_core(
            result=result,
            basis=B,
            design=design,
            param_names=names,
            mode="blp",
            model_type=f"BLP({result.model_type})",
            alpha=self.alpha,
            n_boot=self.n_boot,
            boot_dist=self.boot_dist,
            random_state=self.random_state,
            compute_homogeneity=self.add_intercept,
            homogeneity_exclude_intercept=self.add_intercept,
            domain_counts=None,
        )


def _fit_heterogeneity_core(
    result: DMLResult,
    basis: np.ndarray,
    design: SurveyDesign,
    param_names: List[str],
    mode: str,
    model_type: str,
    alpha: float,
    n_boot: int,
    boot_dist: str,
    random_state: int,
    compute_homogeneity: bool,
    homogeneity_exclude_intercept: bool,
    domain_counts: Optional[np.ndarray],
) -> MultiParamResult:
    """Dispatch single-outcome or multivariate Rubin-pooled GATE/BLP estimation."""
    if result.pv_results is None or len(result.pv_results) < 2:
        psi_a, psi_b = _build_heterogeneity_scores(result, basis, mode=mode)
        res, _ = _solve_weighted_linear_score(
            psi_a=psi_a,
            psi_b=psi_b,
            design=design,
            alpha=alpha,
            param_names=param_names,
            model_type=model_type,
            n_boot=n_boot,
            boot_dist=boot_dist,
            random_state=random_state,
            compute_homogeneity=compute_homogeneity,
            homogeneity_exclude_intercept=homogeneity_exclude_intercept,
        )
        res.domain_counts = domain_counts
        return res

    # Multi-PV Rubin pooling across all M plausible-value results.
    m_pvs = len(result.pv_results)
    q = basis.shape[1]
    thetas_m = np.empty((m_pvs, q), dtype=np.float64)
    covs_m = np.empty((m_pvs, q, q), dtype=np.float64)
    covs_tay_m = np.empty((m_pvs, q, q), dtype=np.float64)
    covs_iid_m = np.empty((m_pvs, q, q), dtype=np.float64)
    Z_bar = np.zeros((design.n_obs, q), dtype=np.float64)

    for m_idx, pv_res in enumerate(result.pv_results):
        psi_a, psi_b = _build_heterogeneity_scores(pv_res, basis, mode=mode)
        sub_res, z_m = _solve_weighted_linear_score(
            psi_a=psi_a,
            psi_b=psi_b,
            design=design,
            alpha=alpha,
            param_names=param_names,
            model_type=model_type,
            n_boot=0,
            compute_homogeneity=False,
        )
        thetas_m[m_idx] = sub_res.theta
        covs_m[m_idx] = sub_res.cov
        covs_tay_m[m_idx] = sub_res.cov_taylor if sub_res.cov_taylor is not None else sub_res.cov
        covs_iid_m[m_idx] = sub_res.cov_iid if sub_res.cov_iid is not None else sub_res.cov
        Z_bar += z_m / float(m_pvs)

    pooled = rubin_pool_multivariate(thetas_m, covs_m, df_complete=design.design_df, alpha=alpha)
    pooled_tay = rubin_pool_multivariate(
        thetas_m, covs_tay_m, df_complete=design.design_df, alpha=alpha
    )
    pooled_iid = rubin_pool_multivariate(
        thetas_m, covs_iid_m, df_complete=design.design_df, alpha=alpha
    )
    theta = pooled["theta"]
    cov_tot = pooled["cov"]
    se = pooled["se"]
    df_use = float(pooled["df"])
    deff = np.maximum(np.diag(cov_tot), 0.0) / np.maximum(np.diag(pooled_iid["cov"]), 1e-30)

    # Simultaneous critical value calibrated to the pooled Rubin correlation structure.
    sim_ci_low = None
    sim_ci_high = None
    sim_p = None
    sim_crit = None
    sim_method = None
    if n_boot > 0:
        rng = np.random.default_rng(random_state)
        corr = cov_tot / np.outer(np.maximum(se, 1e-30), np.maximum(se, 1e-30))
        corr = 0.5 * (corr + corr.T)
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 0.0)
        sqrt_corr = eigvecs @ np.diag(np.sqrt(eigvals))
        z_draws = rng.standard_normal((n_boot, q)) @ sqrt_corr.T
        chi2_draws = rng.chisquare(max(df_use, 1.0), size=n_boot)
        t_draws = np.abs(z_draws) / np.sqrt(chi2_draws[:, None] / max(df_use, 1.0))
        max_t = np.max(t_draws, axis=1)
        sim_crit = float(np.quantile(max_t, 1.0 - alpha))
        sim_ci_low = theta - sim_crit * se
        sim_ci_high = theta + sim_crit * se
        sim_p = np.array(
            [float(np.mean(max_t >= abs(tv))) for tv in pooled["t_stat"]], dtype=np.float64
        )
        sim_method = "multivariate_t_rubin"

    inv_cov = np.linalg.pinv(cov_tot)
    wald_f = float(theta @ inv_cov @ theta) / float(q)
    wald_p = float(stats.f.sf(wald_f, dfn=q, dfd=max(df_use - float(q) + 1.0, 1.0)))

    hom_f = None
    hom_df = None
    hom_p = None
    if compute_homogeneity and q >= 2:
        L = np.zeros((q - 1, q), dtype=np.float64)
        if homogeneity_exclude_intercept:
            for j in range(q - 1):
                L[j, j + 1] = 1.0
        else:
            for j in range(q - 1):
                L[j, j] = 1.0
                L[j, j + 1] = -1.0
        dv = L @ theta
        cl = L @ cov_tot @ L.T
        hom_df = q - 1
        hom_f = float(dv @ np.linalg.pinv(cl) @ dv) / float(hom_df)
        hom_p = float(stats.f.sf(hom_f, dfn=hom_df, dfd=max(df_use - float(hom_df) + 1.0, 1.0)))

    return MultiParamResult(
        param_names=param_names,
        theta=theta,
        se=se,
        cov=cov_tot,
        ci_low=pooled["ci_low"],
        ci_high=pooled["ci_high"],
        t_stat=pooled["t_stat"],
        p_value=pooled["p_value"],
        df=df_use,
        alpha=alpha,
        deff=deff,
        n_obs=design.n_obs,
        n_clusters=design.n_clusters,
        n_strata=design.n_strata,
        model_type=model_type,
        variance_method=result.variance_method,
        cov_taylor=pooled_tay["cov"],
        cov_replicate=cov_tot if result.variance_method != "taylor" else None,
        cov_iid=pooled_iid["cov"],
        sim_ci_low=sim_ci_low,
        sim_ci_high=sim_ci_high,
        sim_p_value=sim_p,
        sim_crit=sim_crit,
        sim_method=sim_method,
        wald_stat=wald_f,
        wald_df=q,
        wald_p_value=wald_p,
        homogeneity_wald_stat=hom_f,
        homogeneity_wald_df=hom_df,
        homogeneity_wald_p_value=hom_p,
        domain_counts=domain_counts,
        meta={"n_pvs": m_pvs, "fmi_vec": pooled["fmi_vec"].tolist()},
    )
