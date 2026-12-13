"""Data structures and summary containers for surveydml."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SurveyDesignSpec:
    """Immutable specification of a complex multistage survey design.

    Attributes:
        weights: Positive sampling weights of shape ``(n_obs,)``.
        clusters: Optional primary sampling unit (PSU) identifiers of shape
            ``(n_obs,)``. If ``None``, each observation is treated as its own PSU.
        strata: Optional explicit stratum identifiers of shape ``(n_obs,)``.
        replicate_weights: Optional replicate weight matrix of shape
            ``(n_obs, n_replicates)`` for BRR, Fay-BRR, JK1, JKn, SDR,
            Rao-Wu bootstrap, or custom linear replication inference.
        replicate_method: Variance replication scheme: one of ``"fay"``,
            ``"brr"``, ``"jk1"``, ``"jkn"``, ``"sdr"``, ``"bootstrap"``,
            ``"custom"``, or ``"taylor"``.
        fay_rho: Fay perturbation factor in ``[0, 1)`` (e.g., ``0.5`` in PISA,
            ``0.3`` in PIAAC).
        stratum_replicates: Optional 1-D integer array of length ``n_replicates``
            mapping each replicate column to its stratum index for ``"jkn"``.
        fpc: Optional finite population correction array of shape ``(n_obs,)``
            containing stratum population PSU counts ``N_h >= g_h`` or sampling
            fractions ``f_h in (0, 1]``.
        lonely_psu: Strategy for single-PSU strata: ``"adjust"``, ``"average"``,
            ``"certainty"``, ``"remove"``, or ``"fail"``.
        rep_scale: Optional overall replicate variance multiplier for ``"custom"``
            or ``"bootstrap"`` replication.
        rep_rscales: Optional per-replicate multipliers of length ``n_replicates``.
        calibrated: Whether design weights have undergone post-stratification,
            raking, or GREG linear calibration.
    """

    weights: np.ndarray
    clusters: Optional[np.ndarray] = None
    strata: Optional[np.ndarray] = None
    replicate_weights: Optional[np.ndarray] = None
    replicate_method: str = "taylor"
    fay_rho: float = 0.5
    stratum_replicates: Optional[np.ndarray] = None
    fpc: Optional[np.ndarray] = None
    lonely_psu: str = "adjust"
    rep_scale: Optional[float] = None
    rep_rscales: Optional[np.ndarray] = None
    calibrated: bool = False


@dataclass
class DMLResult:
    """Result container for complex-survey Double/Debiased Machine Learning.

    Supports both scalar causal estimands and multi-dimensional parameter vectors
    while preserving scalar attributes (``theta``, ``se``, ``ci_low``, ``ci_high``)
    for single-parameter models.
    """

    theta: float
    se: float
    ci_low: float
    ci_high: float
    t_stat: float
    p_value: float
    df: float
    alpha: float
    n_obs: int
    n_clusters: int
    n_strata: int
    n_folds: int
    deff: float
    se_iid: float
    se_weighted_iid: float
    se_taylor: float
    se_replicate: Optional[float]
    variance_method: str
    model_type: str
    score_values: np.ndarray = field(repr=False)
    jacobian: float = field(repr=False)
    riesz_values: np.ndarray = field(repr=False)
    residual_y: np.ndarray = field(repr=False)
    residual_d: np.ndarray = field(repr=False)
    weights: np.ndarray = field(repr=False)
    replicate_weights: Optional[np.ndarray] = field(default=None, repr=False)
    replicate_method: str = "taylor"
    fay_rho: float = 0.5
    replicate_thetas: Optional[np.ndarray] = field(default=None, repr=False)
    pv_results: Optional[List["DMLResult"]] = field(default=None, repr=False)
    within_var: Optional[float] = None
    between_var: Optional[float] = None
    fmi: Optional[float] = None
    clusters: Optional[np.ndarray] = field(default=None, repr=False)
    strata: Optional[np.ndarray] = field(default=None, repr=False)
    stratum_replicates: Optional[np.ndarray] = field(default=None, repr=False)
    df_complete: Optional[float] = None
    residual_z: Optional[np.ndarray] = field(default=None, repr=False)
    # v1.0.0 extensions
    influence_values: Optional[np.ndarray] = field(default=None, repr=False)
    orthogonal_signal: Optional[np.ndarray] = field(default=None, repr=False)
    domain_mask: Optional[np.ndarray] = field(default=None, repr=False)
    domain_name: Optional[str] = None
    n_obs_domain: Optional[int] = None
    param_names: Optional[List[str]] = None
    theta_vec: Optional[np.ndarray] = field(default=None, repr=False)
    se_vec: Optional[np.ndarray] = field(default=None, repr=False)
    cov_matrix: Optional[np.ndarray] = field(default=None, repr=False)
    cov_taylor: Optional[np.ndarray] = field(default=None, repr=False)
    cov_replicate: Optional[np.ndarray] = field(default=None, repr=False)
    cov_iid: Optional[np.ndarray] = field(default=None, repr=False)
    sim_ci_low: Optional[np.ndarray] = field(default=None, repr=False)
    sim_ci_high: Optional[np.ndarray] = field(default=None, repr=False)
    sim_p_values: Optional[np.ndarray] = field(default=None, repr=False)
    sim_crit: Optional[float] = None
    wald_stat: Optional[float] = None
    wald_df: Optional[int] = None
    wald_p_value: Optional[float] = None
    n_repeats: int = 1
    meta: Dict[str, Any] = field(default_factory=dict, repr=False)

    def summary_dict(self) -> Dict[str, float]:
        """Return a JSON-serializable dictionary of scalar summary metrics."""
        out: Dict[str, float] = {
            "theta": float(self.theta),
            "se": float(self.se),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "t_stat": float(self.t_stat),
            "p_value": float(self.p_value),
            "df": float(self.df),
            "n_obs": float(self.n_obs),
            "n_clusters": float(self.n_clusters),
            "n_strata": float(self.n_strata),
            "deff": float(self.deff),
            "se_iid": float(self.se_iid),
            "se_weighted_iid": float(self.se_weighted_iid),
            "se_taylor": float(self.se_taylor),
        }
        if self.se_replicate is not None:
            out["se_replicate"] = float(self.se_replicate)
        if self.within_var is not None:
            out["within_var"] = float(self.within_var)
        if self.between_var is not None:
            out["between_var"] = float(self.between_var)
        if self.fmi is not None:
            out["fmi"] = float(self.fmi)
        if self.n_obs_domain is not None:
            out["n_obs_domain"] = float(self.n_obs_domain)
        if self.wald_stat is not None:
            out["wald_stat"] = float(self.wald_stat)
        if self.wald_p_value is not None:
            out["wald_p_value"] = float(self.wald_p_value)
        return out

    def to_multi_param(self) -> "MultiParamResult":
        """Promote this result to a unified ``MultiParamResult`` view."""
        if self.theta_vec is not None and self.cov_matrix is not None:
            th = np.asarray(self.theta_vec, dtype=np.float64)
            cov = np.asarray(self.cov_matrix, dtype=np.float64)
            names = self.param_names or [f"theta_{j}" for j in range(th.size)]
            se_v = np.sqrt(np.maximum(np.diag(cov), 0.0))
        else:
            th = np.array([float(self.theta)], dtype=np.float64)
            se_v = np.array([float(self.se)], dtype=np.float64)
            cov = np.array([[float(self.se) ** 2]], dtype=np.float64)
            names = self.param_names or ["theta"]
        t_crit = float(stats.t.ppf(1.0 - self.alpha / 2.0, df=max(self.df, 1.0)))
        ci_l = th - t_crit * se_v
        ci_h = th + t_crit * se_v
        with np.errstate(divide="ignore", invalid="ignore"):
            t_s = np.where(se_v > 0.0, th / se_v, np.inf)
        p_v = np.where(np.isfinite(t_s), 2.0 * stats.t.sf(np.abs(t_s), df=max(self.df, 1.0)), 0.0)
        deff_v = np.full(th.size, float(self.deff), dtype=np.float64)
        if self.cov_iid is not None:
            iid_diag = np.maximum(np.diag(self.cov_iid), 1e-30)
            deff_v = np.maximum(np.diag(cov), 0.0) / iid_diag
        return MultiParamResult(
            param_names=list(names),
            theta=th,
            se=se_v,
            cov=cov,
            ci_low=ci_l,
            ci_high=ci_h,
            t_stat=t_s,
            p_value=p_v,
            df=float(self.df),
            alpha=float(self.alpha),
            deff=deff_v,
            n_obs=int(self.n_obs),
            n_clusters=int(self.n_clusters),
            n_strata=int(self.n_strata),
            model_type=self.model_type,
            variance_method=self.variance_method,
            cov_taylor=self.cov_taylor,
            cov_replicate=self.cov_replicate,
            cov_iid=self.cov_iid,
            sim_ci_low=self.sim_ci_low,
            sim_ci_high=self.sim_ci_high,
            sim_p_value=self.sim_p_values,
            sim_crit=self.sim_crit,
            wald_stat=self.wald_stat,
            wald_df=self.wald_df,
            wald_p_value=self.wald_p_value,
            n_obs_domain=self.n_obs_domain,
            domain_name=self.domain_name,
        )

    def contrast(
        self,
        weights_vec: Sequence[float],
        alpha: Optional[float] = None,
    ) -> Dict[str, float]:
        """Evaluate a linear contrast ``c' theta`` with complex-survey inference."""
        return self.to_multi_param().contrast(weights_vec, alpha=alpha)

    def to_dataframe(self) -> Any:
        """Convert parameter estimates and inference metrics to a DataFrame (or list of dicts)."""
        return self.to_multi_param().to_dataframe()

    def summary(self, width: int = 76) -> str:
        """Format a compact publication-ready ASCII summary table (<= 76 cols)."""
        if self.theta_vec is not None and self.theta_vec.size > 1:
            return self.to_multi_param().summary(width=width)
        bar = "=" * width
        dash = "-" * width
        dom = f" [domain={self.domain_name}, n_dom={self.n_obs_domain}]" if self.domain_name else ""
        pv = f" | M={len(self.pv_results)} PVs (FMI={self.fmi:.3f})" if self.pv_results else ""
        lines = [
            bar,
            f"surveydml {self.model_type} ({self.variance_method}){dom}",
            f"N={self.n_obs:,} | PSUs={self.n_clusters:,} | Strata={self.n_strata:,} | df={self.df:.1f}{pv}",
            dash,
            f"{'Param':<14} {'Est':>10} {'SE':>9} {'t':>8} {'p':>9} {'95% CI':>21}",
            dash,
            (
                f"{(self.param_names[0] if self.param_names else 'theta'):<14} "
                f"{self.theta:10.4f} {self.se:9.4f} {self.t_stat:8.2f} "
                f"{self.p_value:9.4g} [{self.ci_low:8.4f}, {self.ci_high:8.4f}]"
            ),
            dash,
            (
                f"SE(Taylor)={self.se_taylor:.4f} | "
                f"SE(Rep)={'NA' if self.se_replicate is None else f'{self.se_replicate:.4f}'} | "
                f"SE(iid)={self.se_iid:.4f} | DEFF={self.deff:.2f}"
            ),
            bar,
        ]
        return "\n".join(lines)


@dataclass
class MultiParamResult:
    """Unified container for vector treatments, multi-valued IRM, domains, GATE, and BLP."""

    param_names: List[str]
    theta: np.ndarray
    se: np.ndarray
    cov: np.ndarray = field(repr=False)
    ci_low: np.ndarray
    ci_high: np.ndarray
    t_stat: np.ndarray
    p_value: np.ndarray
    df: float
    alpha: float
    deff: np.ndarray
    n_obs: int
    n_clusters: int
    n_strata: int
    model_type: str
    variance_method: str
    cov_taylor: Optional[np.ndarray] = field(default=None, repr=False)
    cov_replicate: Optional[np.ndarray] = field(default=None, repr=False)
    cov_iid: Optional[np.ndarray] = field(default=None, repr=False)
    sim_ci_low: Optional[np.ndarray] = None
    sim_ci_high: Optional[np.ndarray] = None
    sim_p_value: Optional[np.ndarray] = None
    sim_crit: Optional[float] = None
    sim_method: Optional[str] = None
    wald_stat: Optional[float] = None
    wald_df: Optional[int] = None
    wald_p_value: Optional[float] = None
    homogeneity_wald_stat: Optional[float] = None
    homogeneity_wald_df: Optional[int] = None
    homogeneity_wald_p_value: Optional[float] = None
    n_obs_domain: Optional[int] = None
    domain_name: Optional[str] = None
    domain_counts: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict, repr=False)

    def contrast(
        self,
        L: Union[Sequence[float], np.ndarray],
        alpha: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Test a linear contrast ``c' theta`` or joint linear restriction ``L theta = 0``.

        Args:
            L: 1-D vector of shape ``(q,)`` for a scalar contrast or 2-D matrix
                of shape ``(k, q)`` for a joint Wald F-test.
            alpha: Optional significance level override.

        Returns:
            Dictionary with contrast estimate(s), SE, CI, and Wald F / p-value.
        """
        a = self.alpha if alpha is None else float(alpha)
        arr = np.asarray(L, dtype=np.float64)
        q = self.theta.size
        if arr.ndim == 1:
            if arr.size != q:
                raise ValueError(f"Contrast vector must have length {q}.")
            est = float(np.dot(arr, self.theta))
            var = float(arr @ self.cov @ arr)
            se = float(np.sqrt(max(var, 0.0)))
            t_val = est / se if se > 0.0 else np.inf
            df_use = max(float(self.df), 1.0)
            t_crit = float(stats.t.ppf(1.0 - a / 2.0, df=df_use))
            p_val = float(2.0 * stats.t.sf(abs(t_val), df=df_use)) if np.isfinite(t_val) else 0.0
            return {
                "estimate": est,
                "se": se,
                "t_stat": float(t_val),
                "p_value": p_val,
                "ci_low": est - t_crit * se,
                "ci_high": est + t_crit * se,
                "df": df_use,
            }
        if arr.ndim == 2 and arr.shape[1] == q:
            k = arr.shape[0]
            est_v = arr @ self.theta
            cov_c = arr @ self.cov @ arr.T
            inv_c = np.linalg.pinv(cov_c)
            chi2_stat = float(est_v @ inv_c @ est_v)
            f_stat = chi2_stat / float(k)
            df_denom = max(float(self.df) - float(k) + 1.0, 1.0)
            p_val = float(stats.f.sf(f_stat, dfn=k, dfd=df_denom))
            return {
                "estimates": est_v,
                "se": np.sqrt(np.maximum(np.diag(cov_c), 0.0)),
                "cov": cov_c,
                "wald_chi2": chi2_stat,
                "wald_f": f_stat,
                "df_num": int(k),
                "df_denom": df_denom,
                "p_value": p_val,
            }
        raise ValueError(f"L must be 1-D of length {q} or 2-D with {q} columns.")

    def to_dataframe(self) -> Any:
        """Return parameter table as a ``pandas.DataFrame`` (or list of dicts if unavailable)."""
        rows: List[Dict[str, Any]] = []
        for j, name in enumerate(self.param_names):
            row: Dict[str, Any] = {
                "param": name,
                "theta": float(self.theta[j]),
                "se": float(self.se[j]),
                "t_stat": float(self.t_stat[j]),
                "p_value": float(self.p_value[j]),
                "ci_low": float(self.ci_low[j]),
                "ci_high": float(self.ci_high[j]),
                "deff": float(self.deff[j]),
            }
            if self.sim_ci_low is not None and self.sim_ci_high is not None:
                row["sim_ci_low"] = float(self.sim_ci_low[j])
                row["sim_ci_high"] = float(self.sim_ci_high[j])
            if self.sim_p_value is not None:
                row["sim_p_value"] = float(self.sim_p_value[j])
            if self.domain_counts is not None:
                row["n_domain"] = int(self.domain_counts[j])
            rows.append(row)
        try:
            import pandas as pd

            return pd.DataFrame(rows)
        except ImportError:
            return rows

    def summary_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dictionary."""
        out: Dict[str, Any] = {
            "model_type": self.model_type,
            "variance_method": self.variance_method,
            "param_names": list(self.param_names),
            "theta": [float(v) for v in self.theta],
            "se": [float(v) for v in self.se],
            "ci_low": [float(v) for v in self.ci_low],
            "ci_high": [float(v) for v in self.ci_high],
            "t_stat": [float(v) for v in self.t_stat],
            "p_value": [float(v) for v in self.p_value],
            "deff": [float(v) for v in self.deff],
            "df": float(self.df),
            "n_obs": int(self.n_obs),
            "n_clusters": int(self.n_clusters),
            "n_strata": int(self.n_strata),
        }
        if self.sim_ci_low is not None and self.sim_ci_high is not None:
            out["sim_ci_low"] = [float(v) for v in self.sim_ci_low]
            out["sim_ci_high"] = [float(v) for v in self.sim_ci_high]
            out["sim_crit"] = None if self.sim_crit is None else float(self.sim_crit)
        if self.sim_p_value is not None:
            out["sim_p_value"] = [float(v) for v in self.sim_p_value]
        if self.wald_stat is not None:
            out["wald_stat"] = float(self.wald_stat)
            out["wald_df"] = int(self.wald_df or 0)
            out["wald_p_value"] = float(self.wald_p_value or 0.0)
        if self.homogeneity_wald_stat is not None:
            out["homogeneity_wald_stat"] = float(self.homogeneity_wald_stat)
            out["homogeneity_wald_df"] = int(self.homogeneity_wald_df or 0)
            out["homogeneity_wald_p_value"] = float(self.homogeneity_wald_p_value or 0.0)
        return out

    def summary(self, width: int = 76) -> str:
        """Format a compact publication-ready ASCII table (<= 76 cols)."""
        bar = "=" * width
        dash = "-" * width
        has_sim = self.sim_ci_low is not None and self.sim_ci_high is not None
        lines = [
            bar,
            f"surveydml {self.model_type} ({self.variance_method})",
            f"N={self.n_obs:,} | PSUs={self.n_clusters:,} | Strata={self.n_strata:,} | df={self.df:.1f}",
            dash,
        ]
        if has_sim:
            lines.append(
                f"{'Parameter':<14} {'Est':>8} {'SE':>7} {'p':>8} {'Point 95% CI':>17} {'Simul 95% CI':>17}"
            )
        else:
            lines.append(
                f"{'Parameter':<16} {'Est':>10} {'SE':>8} {'t':>7} {'p':>9} {'95% CI':>21}"
            )
        lines.append(dash)
        for j, name in enumerate(self.param_names):
            nm = name[:14] if has_sim else name[:16]
            if has_sim:
                lines.append(
                    f"{nm:<14} {self.theta[j]:8.3f} {self.se[j]:7.3f} "
                    f"{self.p_value[j]:8.3g} [{self.ci_low[j]:6.2f},{self.ci_high[j]:6.2f}] "
                    f"[{self.sim_ci_low[j]:6.2f},{self.sim_ci_high[j]:6.2f}]"
                )
            else:
                lines.append(
                    f"{nm:<16} {self.theta[j]:10.4f} {self.se[j]:8.4f} "
                    f"{self.t_stat[j]:7.2f} {self.p_value[j]:9.4g} "
                    f"[{self.ci_low[j]:8.4f}, {self.ci_high[j]:8.4f}]"
                )
        lines.append(dash)
        footer_parts = []
        if self.wald_stat is not None and self.wald_p_value is not None:
            footer_parts.append(f"Joint Wald F={self.wald_stat:.2f} (p={self.wald_p_value:.3g})")
        if self.homogeneity_wald_stat is not None and self.homogeneity_wald_p_value is not None:
            footer_parts.append(
                f"Homog. F={self.homogeneity_wald_stat:.2f} (p={self.homogeneity_wald_p_value:.3g})"
            )
        if self.sim_crit is not None:
            footer_parts.append(f"c_sim={self.sim_crit:.3f}")
        if footer_parts:
            lines.append(" | ".join(footer_parts))
        lines.append(bar)
        return "\n".join(lines)


@dataclass
class DiagnosticReport:
    """Complex-survey causal diagnostics and design-effect audit report."""

    deff_total: float
    deff_kish: float
    deff_cluster: float
    effective_n: float
    naive_se_ratio: float
    weight_cv: float
    weight_max_ratio: float
    min_propensity: Optional[float] = None
    max_propensity: Optional[float] = None
    # v1.0.0 extensions
    n_obs: Optional[int] = None
    n_clusters: Optional[int] = None
    n_strata: Optional[int] = None
    lonely_strata_count: int = 0
    effective_n_kish: Optional[float] = None
    fold_weight_cv: Optional[float] = None
    fold_psu_min: Optional[int] = None
    fold_psu_max: Optional[int] = None

    def summary_dict(self) -> Dict[str, Optional[float]]:
        """Return a serializable dictionary of diagnostic metrics."""
        return {
            "deff_total": float(self.deff_total),
            "deff_kish": float(self.deff_kish),
            "deff_cluster": float(self.deff_cluster),
            "effective_n": float(self.effective_n),
            "naive_se_ratio": float(self.naive_se_ratio),
            "weight_cv": float(self.weight_cv),
            "weight_max_ratio": float(self.weight_max_ratio),
            "min_propensity": None if self.min_propensity is None else float(self.min_propensity),
            "max_propensity": None if self.max_propensity is None else float(self.max_propensity),
            "lonely_strata_count": float(self.lonely_strata_count),
            "effective_n_kish": None if self.effective_n_kish is None else float(self.effective_n_kish),
            "fold_weight_cv": None if self.fold_weight_cv is None else float(self.fold_weight_cv),
        }

    def summary(self) -> str:
        """Format a compact diagnostic report."""
        lines = [
            f"DEFF_total={self.deff_total:.2f} (Kish={self.deff_kish:.2f}, Cluster={self.deff_cluster:.2f})",
            f"Effective N={self.effective_n:,.1f} | SE ratio (design/iid)={self.naive_se_ratio:.2f}",
            f"Weights: CV={self.weight_cv:.3f}, max/min={self.weight_max_ratio:.1f} | Lonely strata={self.lonely_strata_count}",
        ]
        if self.min_propensity is not None and self.max_propensity is not None:
            lines.append(
                f"Propensity overlap: [{self.min_propensity:.4f}, {self.max_propensity:.4f}]"
            )
        return "\n".join(lines)
