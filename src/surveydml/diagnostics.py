"""Design-effect decomposition, propensity overlap, and fold-balance diagnostics."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .design import SurveyDesign
from .types import DMLResult, DiagnosticReport


def compute_diagnostics(
    result: DMLResult,
    design: SurveyDesign,
    propensity: Optional[np.ndarray] = None,
    splits: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
) -> DiagnosticReport:
    """Compute complex-survey design effects, weight dispersion, and fold diagnostics.

    Decomposes overall ``DEFF_total = (SE_survey / SE_iid)^2`` into Kish's
    unequal-weighting factor ``DEFF_Kish = 1 + CV(w)^2`` and the residual
    clustering/stratification factor ``DEFF_cluster = DEFF_total / DEFF_Kish``.

    Args:
        result: Fitted :class:`~surveydml.types.DMLResult`.
        design: :class:`~surveydml.design.SurveyDesign` used for estimation.
        splits: Optional cross-fitting fold list to audit weight and PSU balance.

    Returns:
        Populated :class:`~surveydml.types.DiagnosticReport`.
    """
    w = design.weights
    w_mean = float(np.mean(w))
    w_cv = float(np.std(w, ddof=0) / w_mean) if w_mean > 0.0 else 0.0
    w_ratio = float(np.max(w) / max(float(np.min(w)), 1e-15))
    deff_kish = design.kish_deff()
    deff_total = float(result.deff)
    deff_cluster = float(deff_total / max(deff_kish, 1e-15))
    n_base = result.n_obs_domain if result.n_obs_domain is not None else design.n_obs
    effective_n = float(n_base / max(deff_total, 1e-15))
    effective_n_kish = float(n_base / max(deff_kish, 1e-15))
    se_ratio = float(result.se / max(result.se_iid, 1e-15))

    min_p: Optional[float] = None
    max_p: Optional[float] = None
    if propensity is not None:
        arr = np.asarray(propensity, dtype=np.float64)
        min_p = float(np.min(arr))
        max_p = float(np.max(arr))
    elif result.meta:
        for key in ("m_hat", "e_hat", "r_hat"):
            if key in result.meta and result.meta[key] is not None:
                arr = np.asarray(result.meta[key], dtype=np.float64)
                min_p = float(np.min(arr))
                max_p = float(np.max(arr))
                break
    elif result.model_type.startswith("IRM"):
        d = result.residual_d
        riesz = result.riesz_values
        if result.model_type == "IRM-ATE" and d.ndim == 1:
            p_est = np.where(d == 1.0, 1.0 / np.maximum(riesz, 1e-12), 1.0 + 1.0 / np.minimum(riesz, -1e-12))
            p_est = np.clip(p_est, 1e-6, 1.0 - 1e-6)
            min_p = float(np.min(p_est))
            max_p = float(np.max(p_est))

    fold_w_cv: Optional[float] = None
    fold_psu_min: Optional[int] = None
    fold_psu_max: Optional[int] = None
    if splits is not None and len(splits) >= 2:
        f_weights = np.array([float(np.sum(w[te])) for _, te in splits], dtype=np.float64)
        fold_w_cv = float(np.std(f_weights, ddof=0) / max(float(np.mean(f_weights)), 1e-15))
        psu_counts = [int(np.unique(design.clusters[te]).size) for _, te in splits]
        fold_psu_min = int(min(psu_counts))
        fold_psu_max = int(max(psu_counts))

    return DiagnosticReport(
        deff_total=deff_total,
        deff_kish=deff_kish,
        deff_cluster=deff_cluster,
        effective_n=effective_n,
        naive_se_ratio=se_ratio,
        weight_cv=w_cv,
        weight_max_ratio=w_ratio,
        min_propensity=min_p,
        max_propensity=max_p,
        n_obs=design.n_obs,
        n_clusters=design.n_clusters,
        n_strata=design.n_strata,
        lonely_strata_count=design.lonely_strata_count,
        effective_n_kish=effective_n_kish,
        fold_weight_cv=fold_w_cv,
        fold_psu_min=fold_psu_min,
        fold_psu_max=fold_psu_max,
    )
