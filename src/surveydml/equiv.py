"""Independent numerical reference implementations for strict design and DML parity checks."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .design import SurveyDesign, rubin_pool
from .dml import SurveyDMLIRM, SurveyDMLPLIV, SurveyDMLPLR


def reference_weighted_fwl(
    Y: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Compute exact closed-form Horvitz-Thompson weighted Frisch-Waugh-Lovell slope."""
    y = np.asarray(Y, dtype=np.float64)
    d = np.asarray(D, dtype=np.float64)
    x = np.asarray(X, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    w = np.asarray(weights, dtype=np.float64)
    design_mat = np.column_stack([np.ones(y.size), d, x])
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(design_mat * sw[:, None], y * sw, rcond=None)
    return float(beta[1])


def reference_fay_brr_variance(
    theta_hat: float,
    theta_reps: np.ndarray,
    fay_rho: float = 0.5,
) -> float:
    """Independent scalar-loop implementation of Fay-adjusted BRR variance."""
    r_count = len(theta_reps)
    ss = sum((float(v) - float(theta_hat)) ** 2 for v in theta_reps)
    return ss / (float(r_count) * ((1.0 - float(fay_rho)) ** 2))


def reference_sdr_variance(
    theta_hat: float,
    theta_reps: np.ndarray,
) -> float:
    """Independent scalar-loop US Census Successive Difference Replication variance."""
    r_count = len(theta_reps)
    ss = sum((float(v) - float(theta_hat)) ** 2 for v in theta_reps)
    return (4.0 / float(r_count)) * ss


def reference_jkn_variance(
    theta_hat: float,
    theta_reps: np.ndarray,
    stratum_replicates: np.ndarray,
) -> float:
    """Independent scalar-loop stratified JKn jackknife variance."""
    by_st: Dict[int, list] = {}
    for rep_val, st_id in zip(theta_reps, stratum_replicates):
        by_st.setdefault(int(st_id), []).append(float(rep_val) - float(theta_hat))
    total = 0.0
    for diffs in by_st.values():
        r_h = len(diffs)
        if r_h > 1:
            total += ((r_h - 1.0) / float(r_h)) * sum(d * d for d in diffs)
    return float(total)


def reference_rubin_pool_manual(
    thetas: np.ndarray,
    variances: np.ndarray,
    df_complete: float,
) -> Dict[str, float]:
    """Independent pure-Python reference implementation of Rubin (1987) pooling."""
    m = len(thetas)
    th_bar = sum(float(v) for v in thetas) / m
    u_bar = sum(float(v) for v in variances) / m
    b_var = sum((float(v) - th_bar) ** 2 for v in thetas) / (m - 1)
    t_var = u_bar + (1.0 + 1.0 / m) * b_var
    lam = ((1.0 + 1.0 / m) * b_var) / t_var if t_var > 0.0 else 0.0
    r_m = ((1.0 + 1.0 / m) * b_var) / u_bar if u_bar > 0.0 else 0.0
    if b_var <= 1e-18:
        df_br = float(df_complete)
    else:
        nu_old = (m - 1.0) * ((1.0 + 1.0 / r_m) ** 2)
        nu_obs = ((df_complete + 1.0) / (df_complete + 3.0)) * df_complete * (1.0 - lam)
        df_br = 1.0 / (1.0 / nu_old + 1.0 / nu_obs)
    return {
        "theta": th_bar,
        "within_var": u_bar,
        "between_var": b_var,
        "total_var": t_var,
        "se": float(np.sqrt(t_var)),
        "df": df_br,
    }


def verify_all_equivalences(
    Y: np.ndarray,
    D_cont: np.ndarray,
    D_bin: np.ndarray,
    X: np.ndarray,
    design: SurveyDesign,
    Y_pvs: np.ndarray,
) -> Dict[str, float]:
    """Run all internal algebraic equivalence audits and return maximum absolute errors."""
    splits = design.cluster_stratified_kfold(n_splits=4, random_state=7)
    plr = SurveyDMLPLR(n_folds=4, random_state=7)
    res_plr = plr.fit(Y, D_cont, X, design, splits=splits)

    pliv = SurveyDMLPLIV(n_folds=4, random_state=7)
    res_pliv = pliv.fit(Y, D_cont, D_cont, X, design, splits=splits)
    pliv_plr_err = max(abs(res_plr.theta - res_pliv.theta), abs(res_plr.se - res_pliv.se))

    # Vector PLR (q=1) matches scalar PLR identically.
    res_plr_2d = plr.fit(Y, D_cont[:, None], X, design, splits=splits)
    vec_plr_err = max(abs(res_plr.theta - res_plr_2d.theta), abs(res_plr.se - res_plr_2d.se))

    # Chunked replicate dot matches full matrix dot identically.
    chunk_err = 0.0
    if design.replicate_weights is not None:
        full_dot = design.replicate_dot(res_plr.score_values)
        chunk_dot = design.replicate_dot(res_plr.score_values, chunk_size=7)
        chunk_err = float(np.max(np.abs(full_dot - chunk_dot)))

    fay_err = 0.0
    if res_plr.replicate_thetas is not None and res_plr.se_replicate is not None:
        if design.replicate_method == "fay":
            ref_var = reference_fay_brr_variance(
                res_plr.theta, res_plr.replicate_thetas, design.fay_rho
            )
            fay_err = abs(res_plr.se_replicate ** 2 - ref_var)
        elif design.replicate_method == "sdr":
            ref_var = reference_sdr_variance(res_plr.theta, res_plr.replicate_thetas)
            fay_err = abs(res_plr.se_replicate ** 2 - ref_var)

    res_pv = plr.fit_plausible_values(Y_pvs, D_cont, X, design)
    th_m = np.array([r.theta for r in res_pv.pv_results], dtype=np.float64)
    va_m = np.array([r.se ** 2 for r in res_pv.pv_results], dtype=np.float64)
    pkg_pool = rubin_pool(th_m, va_m, df_complete=design.design_df)
    ref_pool = reference_rubin_pool_manual(th_m, va_m, df_complete=design.design_df)
    rubin_err = max(
        abs(pkg_pool["theta"] - ref_pool["theta"]),
        abs(pkg_pool["se"] - ref_pool["se"]),
        abs(pkg_pool["df"] - ref_pool["df"]),
    )

    irm = SurveyDMLIRM(target="ATE", n_folds=4, random_state=7)
    res_irm = irm.fit(Y, D_bin, X, design, splits=splits)
    irm_score_zero_err = abs(
        float(np.dot(design.weights, res_irm.score_values) / np.sum(design.weights))
    )

    # Full-sample domain mask equals unmasked estimation identically.
    all_mask = np.ones(design.n_obs, dtype=bool)
    res_dom_all = plr.fit(Y, D_cont, X, design, splits=splits, subpop=all_mask)
    domain_identity_err = max(
        abs(res_plr.theta - res_dom_all.theta),
        abs(res_plr.se - res_dom_all.se),
        abs(res_plr.se_taylor - res_dom_all.se_taylor),
    )

    return {
        "fay_brr_var_max_err": float(fay_err),
        "rubin_pool_max_err": float(rubin_err),
        "pliv_z_eq_d_plr_max_err": float(pliv_plr_err),
        "irm_score_zero_max_err": float(irm_score_zero_err),
        "vector_plr_identity_max_err": float(vec_plr_err),
        "chunked_replicate_max_err": float(chunk_err),
        "domain_full_identity_max_err": float(domain_identity_err),
    }
