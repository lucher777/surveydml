"""Complex-survey design specification, variance engines, calibration, and Rubin pooling."""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from .types import SurveyDesignSpec


def _encode_groups(arr: np.ndarray) -> np.ndarray:
    """Encode arbitrary 1-D group labels into contiguous integer codes."""
    _, codes = np.unique(arr, return_inverse=True)
    return codes.astype(np.int64, copy=False)


class SurveyDesign:
    """Encapsulates multistage complex-survey structure and variance estimation.

    Supports unequal sampling weights, explicit stratification, primary
    sampling unit (PSU) clustering, finite population corrections (FPC),
    all four CRAN ``survey`` lonely-PSU strategies (``"adjust"``, ``"average"``,
    ``"certainty"``, ``"remove"``, plus ``"fail"``), post-stratification and
    raking calibration variance projection, linear replicate variance engines
    (BRR, Fay-BRR, JK1, Stratified JKn, US Census SDR, Rao-Wu-Yue Bootstrap,
    and custom linear replication), stratified PSU Taylor covariance matrices,
    PSU-level multiplier bootstrap simultaneous inference, and atomic
    cluster-stratified cross-fitting splits.
    """

    VALID_REPLICATE_METHODS = {
        "fay",
        "brr",
        "jk1",
        "jkn",
        "sdr",
        "bootstrap",
        "custom",
        "taylor",
    }
    VALID_LONELY_PSU = {"adjust", "average", "certainty", "remove", "fail"}

    def __init__(
        self,
        weights: np.ndarray,
        clusters: Optional[np.ndarray] = None,
        strata: Optional[np.ndarray] = None,
        replicate_weights: Optional[np.ndarray] = None,
        replicate_method: str = "auto",
        fay_rho: float = 0.5,
        stratum_replicates: Optional[np.ndarray] = None,
        fpc: Optional[np.ndarray] = None,
        lonely_psu: str = "adjust",
        rep_scale: Optional[float] = None,
        rep_rscales: Optional[np.ndarray] = None,
        chunk_size: Optional[int] = None,
    ) -> None:
        """Initialize and validate a complex-survey design object.

        Args:
            weights: Positive finite sampling weights of shape ``(n_obs,)``.
            clusters: Optional PSU cluster identifiers of shape ``(n_obs,)``.
                Defaults to unique observation indices (unclustered).
            strata: Optional explicit stratum identifiers of shape ``(n_obs,)``.
                Defaults to a single stratum.
            replicate_weights: Optional replicate weight matrix of shape
                ``(n_obs, n_replicates)``.
            replicate_method: Variance method: ``"auto"``, ``"fay"``, ``"brr"``,
                ``"jk1"``, ``"jkn"``, ``"sdr"``, ``"bootstrap"``, ``"custom"``,
                or ``"taylor"``. When ``"auto"``, selects ``"fay"`` if
                ``replicate_weights`` is supplied and ``"taylor"`` otherwise.
            fay_rho: Fay perturbation factor in ``[0, 1)`` (default ``0.5``).
            stratum_replicates: Optional stratum index per replicate column for
                ``"jkn"`` stratified jackknife variance.
            fpc: Optional finite population correction of shape ``(n_obs,)``.
                Values ``> 1`` are interpreted as stratum population PSU counts
                ``N_h >= g_h`` (giving ``1 - g_h / N_h``); values in ``(0, 1]``
                are interpreted directly as stratum sampling fractions ``f_h``
                (giving ``1 - f_h``). ``np.inf`` denotes infinite population.
            lonely_psu: Handling of single-PSU strata: ``"adjust"`` (center on
                grand PSU mean, matching CRAN ``survey``), ``"average"`` (replace
                with mean variance of multi-PSU strata), ``"certainty"`` (zero
                contribution), ``"remove"`` (zero contribution with warning), or
                ``"fail"`` (raise ``ValueError``).
            rep_scale: Overall replicate multiplier ``c`` for ``"custom"`` or
                ``"bootstrap"`` replication (``Var = c * sum_r rscales[r] * d_r^2``).
            rep_rscales: Optional per-replicate multiplier vector of length ``R``.
            chunk_size: Optional column batch size for streaming replicate-weight
                matrix products on large ``(n_obs, R)`` arrays.
        """
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or w.size < 2:
            raise ValueError("weights must be a 1-D array with at least 2 observations.")
        if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("weights must be strictly positive and finite.")

        n_obs = w.size
        if clusters is None:
            psu = np.arange(n_obs, dtype=np.int64)
            self._has_explicit_clusters = False
        else:
            psu_raw = np.asarray(clusters)
            if psu_raw.ndim != 1 or psu_raw.size != n_obs:
                raise ValueError("clusters must be a 1-D array matching weights length.")
            psu = _encode_groups(psu_raw)
            self._has_explicit_clusters = True

        if strata is None:
            st = np.zeros(n_obs, dtype=np.int64)
            self._has_explicit_strata = False
        else:
            st_raw = np.asarray(strata)
            if st_raw.ndim != 1 or st_raw.size != n_obs:
                raise ValueError("strata must be a 1-D array matching weights length.")
            st = _encode_groups(st_raw)
            self._has_explicit_strata = True

        lp = lonely_psu.lower()
        if lp not in self.VALID_LONELY_PSU:
            raise ValueError(f"lonely_psu must be one of {sorted(self.VALID_LONELY_PSU)}.")

        w_reps: Optional[np.ndarray] = None
        if replicate_weights is not None:
            w_reps = np.asarray(replicate_weights, dtype=np.float64)
            if w_reps.ndim != 2 or w_reps.shape[0] != n_obs or w_reps.shape[1] < 2:
                raise ValueError(
                    "replicate_weights must have shape (n_obs, n_replicates) with >= 2 replicates."
                )
            if not np.all(np.isfinite(w_reps)) or np.any(w_reps < 0.0):
                raise ValueError("replicate_weights must be finite and non-negative.")
            if np.any(np.sum(w_reps, axis=0) <= 0.0):
                raise ValueError("Each replicate weight column must have positive sum.")

        method = replicate_method.lower()
        if method == "auto":
            method = "fay" if w_reps is not None else "taylor"
        if method not in self.VALID_REPLICATE_METHODS:
            raise ValueError(
                f"replicate_method must be one of {sorted(self.VALID_REPLICATE_METHODS)}."
            )
        if method != "taylor" and w_reps is None:
            raise ValueError(f"replicate_method='{method}' requires replicate_weights.")
        if not (0.0 <= fay_rho < 1.0):
            raise ValueError("fay_rho must lie in [0, 1).")

        st_reps: Optional[np.ndarray] = None
        if stratum_replicates is not None:
            st_reps = np.asarray(stratum_replicates)
            if w_reps is None or st_reps.ndim != 1 or st_reps.size != w_reps.shape[1]:
                raise ValueError("stratum_replicates must match the number of replicate columns.")
        elif method == "jkn":
            raise ValueError("replicate_method='jkn' requires stratum_replicates.")

        rscales_arr: Optional[np.ndarray] = None
        if rep_rscales is not None:
            rscales_arr = np.asarray(rep_rscales, dtype=np.float64)
            if w_reps is None or rscales_arr.ndim != 1 or rscales_arr.size != w_reps.shape[1]:
                raise ValueError("rep_rscales must match the number of replicate columns.")
            if not np.all(np.isfinite(rscales_arr)) or np.any(rscales_arr < 0.0):
                raise ValueError("rep_rscales must be finite and non-negative.")

        if method == "custom" and rep_scale is None and rscales_arr is None:
            raise ValueError("replicate_method='custom' requires rep_scale and/or rep_rscales.")

        fpc_arr: Optional[np.ndarray] = None
        if fpc is not None:
            fpc_arr = np.asarray(fpc, dtype=np.float64)
            if fpc_arr.ndim != 1 or fpc_arr.size != n_obs:
                raise ValueError("fpc must be a 1-D array matching weights length.")
            if np.any(np.isnan(fpc_arr)) or np.any(fpc_arr <= 0.0):
                raise ValueError("fpc entries must be strictly positive (or np.inf).")

        if chunk_size is not None and int(chunk_size) < 1:
            raise ValueError("chunk_size must be a positive integer.")

        self.weights: np.ndarray = w
        self.clusters: np.ndarray = psu
        self.strata: np.ndarray = st
        self.replicate_weights: Optional[np.ndarray] = w_reps
        self.replicate_method: str = method
        self.fay_rho: float = float(fay_rho)
        self.stratum_replicates: Optional[np.ndarray] = st_reps
        self.fpc: Optional[np.ndarray] = fpc_arr
        self.lonely_psu: str = lp
        self.rep_scale: Optional[float] = None if rep_scale is None else float(rep_scale)
        self.rep_rscales: Optional[np.ndarray] = rscales_arr
        self.chunk_size: Optional[int] = None if chunk_size is None else int(chunk_size)

        # Calibration residual-projection pipeline (post-stratification / raking / GREG).
        self._cal_steps: List[Dict[str, Any]] = []

        # Pair each cluster uniquely with its stratum for nested multistage designs.
        self._n_obs: int = n_obs
        self._n_clusters: int = int(np.unique(psu).size)
        self._n_strata: int = int(np.unique(st).size)
        pair_key = st * self._n_clusters + psu
        uniq_pairs, pair_codes = np.unique(pair_key, return_inverse=True)
        self._pair_codes: np.ndarray = pair_codes.astype(np.int64, copy=False)
        self._n_pairs: int = int(uniq_pairs.size)
        self._pair_strata: np.ndarray = (uniq_pairs // self._n_clusters).astype(np.int64)
        self._stratum_pair_counts: np.ndarray = np.bincount(
            self._pair_strata, minlength=self._n_strata
        ).astype(np.int64)

        # Compute per-stratum FPC factor f_h = (N_h - g_h) / N_h in [0, 1].
        self._stratum_fpc_factor: np.ndarray = self._compute_stratum_fpc()
        self._lonely_strata_count: int = int(
            np.sum((self._stratum_pair_counts == 1) & (self._stratum_fpc_factor > 1e-7))
        )
        if self.lonely_psu == "fail" and self._lonely_strata_count > 0:
            raise ValueError(
                f"Design has {self._lonely_strata_count} non-certainty single-PSU strata "
                "and lonely_psu='fail'."
            )

        self.spec = SurveyDesignSpec(
            weights=w,
            clusters=psu,
            strata=st,
            replicate_weights=w_reps,
            replicate_method=method,
            fay_rho=float(fay_rho),
            stratum_replicates=st_reps,
            fpc=fpc_arr,
            lonely_psu=lp,
            rep_scale=self.rep_scale,
            rep_rscales=rscales_arr,
            calibrated=False,
        )

    def _compute_stratum_fpc(self) -> np.ndarray:
        """Compute stratum-level finite population correction factors ``1 - f_h``."""
        factors = np.ones(self._n_strata, dtype=np.float64)
        if self.fpc is None:
            return factors
        for h in range(self._n_strata):
            idx = np.flatnonzero(self.strata == h)
            g_h = float(self._stratum_pair_counts[h])
            vals = self.fpc[idx]
            val = float(vals[0])
            if np.isinf(val):
                factors[h] = 1.0
            elif val <= 1.0:
                # Sampling fraction f_h in (0, 1].
                factors[h] = max(1.0 - val, 0.0)
            else:
                if val < g_h - 1e-9:
                    raise ValueError(
                        f"Stratum {h} has population PSU count fpc={val} < sampled PSUs g_h={g_h}."
                    )
                factors[h] = max((val - g_h) / val, 0.0)
        return factors

    @property
    def n_obs(self) -> int:
        """Return the number of observations in the survey sample."""
        return self._n_obs

    @property
    def n_clusters(self) -> int:
        """Return the number of unique primary sampling units (clusters)."""
        return self._n_clusters

    @property
    def n_pairs(self) -> int:
        """Return the number of unique nested (stratum, PSU) pairs."""
        return self._n_pairs

    @property
    def n_strata(self) -> int:
        """Return the number of unique explicit sampling strata."""
        return self._n_strata

    @property
    def n_replicates(self) -> int:
        """Return the number of replicate weight columns, or 0 if none."""
        return 0 if self.replicate_weights is None else int(self.replicate_weights.shape[1])

    @property
    def lonely_strata_count(self) -> int:
        """Return the number of non-certainty single-PSU strata."""
        return self._lonely_strata_count

    @property
    def is_calibrated(self) -> bool:
        """Return whether calibration residual projection is active."""
        return len(self._cal_steps) > 0

    @property
    def design_df(self) -> float:
        """Return design degrees of freedom for Student-t inference.

        Matches CRAN ``survey::degf`` conventions: ``n_pairs - n_strata`` for
        clustered Taylor designs (floored at 1), bounded by ``n_replicates`` for
        BRR/Fay/SDR/bootstrap designs, and ``n_obs - 1`` when unclustered.
        """
        if self.replicate_weights is not None and self.replicate_method in {
            "fay",
            "brr",
            "sdr",
            "bootstrap",
            "custom",
        }:
            if self._has_explicit_clusters and self._n_pairs > self._n_strata:
                return float(max(1, min(self._n_pairs - self._n_strata, self.n_replicates)))
            return float(max(1, self.n_replicates - (1 if self.replicate_method in {"jk1", "bootstrap"} else 0)))
        if self.replicate_weights is not None and self.replicate_method == "jk1":
            if self._has_explicit_clusters and self._n_pairs > self._n_strata:
                return float(max(1, min(self._n_pairs - self._n_strata, self.n_replicates - 1)))
            return float(max(1, self.n_replicates - 1))
        if self._has_explicit_clusters:
            return float(max(1, self._n_pairs - self._n_strata))
        return float(max(1, self._n_obs - 1))

    def kish_deff(self) -> float:
        """Compute Kish's unequal-weighting design effect ``1 + CV(w)^2``."""
        w = self.weights
        return float(w.size * np.sum(w * w) / (np.sum(w) ** 2))

    def weighted_mean(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        """Compute the Hajek weighted mean of a 1-D vector (optionally within a domain)."""
        arr = np.asarray(x, dtype=np.float64)
        if mask is None:
            return float(np.dot(self.weights, arr) / np.sum(self.weights))
        m = np.asarray(mask, dtype=bool)
        if m.shape != (self._n_obs,) or not np.any(m):
            raise ValueError("Domain mask must be a non-empty 1-D boolean array.")
        w_m = self.weights[m]
        return float(np.dot(w_m, arr[m]) / np.sum(w_m))

    def validate_domain_mask(self, subpop: np.ndarray) -> np.ndarray:
        """Validate a boolean subpopulation/domain indicator on the full design."""
        m = np.asarray(subpop, dtype=bool)
        if m.ndim != 1 or m.size != self._n_obs:
            raise ValueError(f"subpop mask must be a 1-D boolean array of length {self._n_obs}.")
        if int(np.sum(m)) < 2:
            raise ValueError("subpop domain must contain at least 2 observations.")
        return m

    def domain_df(self, subpop: np.ndarray) -> float:
        """Return design degrees of freedom for a subpopulation domain.

        Follows CRAN ``survey::degf(subset(des, ...))``: counts PSUs and strata
        that contain at least one in-domain observation.
        """
        m = self.validate_domain_mask(subpop)
        if self.replicate_weights is not None and self.replicate_method in {
            "fay",
            "brr",
            "sdr",
            "bootstrap",
            "custom",
        }:
            dom_pairs = int(np.unique(self._pair_codes[m]).size)
            dom_strata = int(np.unique(self.strata[m]).size)
            if self._has_explicit_clusters and dom_pairs > dom_strata:
                return float(max(1, min(dom_pairs - dom_strata, self.n_replicates)))
            return float(max(1, self.n_replicates))
        if self._has_explicit_clusters:
            dom_pairs = int(np.unique(self._pair_codes[m]).size)
            dom_strata = int(np.unique(self.strata[m]).size)
            return float(max(1, dom_pairs - dom_strata))
        return float(max(1, int(np.sum(m)) - 1))

    def _project_calibration_residuals(self, Z: np.ndarray) -> np.ndarray:
        """Project Taylor influence matrix ``Z`` through active calibration steps.

        Matches CRAN ``survey:::svyrecvar`` residual projection for
        post-stratification, multi-margin raking, and GREG linear calibration.
        """
        if not self._cal_steps:
            return Z
        X = np.asarray(Z, dtype=np.float64).copy()
        for step in self._cal_steps:
            kind = step["kind"]
            if kind == "poststrat":
                codes = step["codes"]
                n_groups = step["n_groups"]
                w_cal = step["w_cal"]
                w_old = step["w_old"]
                ratio = np.where(w_cal > 0.0, w_old / w_cal, 0.0)
                denom = np.bincount(codes, weights=w_old, minlength=n_groups)
                safe_denom = np.where(denom > 0.0, denom, 1.0)
                for col in range(X.shape[1]):
                    num = np.bincount(codes, weights=X[:, col] * ratio, minlength=n_groups)
                    gmean = num / safe_denom
                    X[:, col] -= gmean[codes] * w_cal
            elif kind == "raking":
                margins = step["margins"]
                n_iter = int(step.get("n_iter", 10))
                for _ in range(n_iter):
                    for m_info in margins:
                        codes = m_info["codes"]
                        n_g = m_info["n_groups"]
                        psw = m_info["weights"]
                        counts = np.bincount(codes, minlength=n_g).astype(np.float64)
                        safe_c = np.maximum(counts, 1.0)
                        for col in range(X.shape[1]):
                            y_unw = np.where(psw > 0.0, X[:, col] / psw, 0.0)
                            gmean = np.bincount(codes, weights=y_unw, minlength=n_g) / safe_c
                            X[:, col] -= psw * gmean[codes]
            elif kind == "greg":
                C_mat = step["C"]
                w_cal = step["w_cal"]
                sw = np.sqrt(w_cal)
                Cw = C_mat * sw[:, None]
                for col in range(X.shape[1]):
                    y_unw = np.where(w_cal > 0.0, X[:, col] / w_cal, 0.0)
                    beta, *_ = np.linalg.lstsq(Cw, y_unw * sw, rcond=None)
                    X[:, col] = (y_unw - C_mat @ beta) * w_cal
        return X

    def taylor_cluster_covariance(self, Z: np.ndarray) -> np.ndarray:
        """Compute exact stratified PSU-clustered Taylor covariance matrix.

        Args:
            Z: Linearized observation-level influence matrix of shape ``(n_obs,)``
                or ``(n_obs, q)``.

        Returns:
            Symmetric positive semi-definite covariance matrix of shape ``(q, q)``.
        """
        Z_arr = np.asarray(Z, dtype=np.float64)
        if Z_arr.ndim == 1:
            if Z_arr.size != self._n_obs:
                raise ValueError(f"Z must have length {self._n_obs}.")
            Z_mat = Z_arr[:, None]
        elif Z_arr.ndim == 2 and Z_arr.shape[0] == self._n_obs:
            Z_mat = Z_arr
        else:
            raise ValueError(f"Z must have shape ({self._n_obs},) or ({self._n_obs}, q).")

        Z_proj = self._project_calibration_residuals(Z_mat)
        q = Z_proj.shape[1]

        # Aggregate influence values to nested (stratum, PSU) pair totals: (n_pairs, q).
        pair_tot = np.zeros((self._n_pairs, q), dtype=np.float64)
        for col in range(q):
            pair_tot[:, col] = np.bincount(
                self._pair_codes, weights=Z_proj[:, col], minlength=self._n_pairs
            )

        # Grand mean across all (stratum, PSU) pairs for lonely_psu='adjust' (matches R survey).
        grand_mean = np.sum(Z_proj, axis=0) / float(self._n_pairs)

        # Per-stratum means across PSUs in each stratum.
        g_h = self._stratum_pair_counts.astype(np.float64)
        st_sum = np.zeros((self._n_strata, q), dtype=np.float64)
        for col in range(q):
            st_sum[:, col] = np.bincount(
                self._pair_strata, weights=pair_tot[:, col], minlength=self._n_strata
            )
        st_mean = st_sum / np.maximum(g_h[:, None], 1.0)

        # Compute stratum-by-stratum variance contributions.
        fpc_h = self._stratum_fpc_factor
        pair_g = g_h[self._pair_strata]
        pair_fpc = fpc_h[self._pair_strata]
        multi_pair = pair_g > 1.0

        # Multi-PSU strata contribution: f_h * (g_h / (g_h - 1)) * sum (z_hg - zbar_h)(z_hg - zbar_h)^T
        diff_multi = pair_tot - st_mean[self._pair_strata]
        scale_multi = np.where(
            multi_pair,
            pair_fpc * pair_g / np.maximum(pair_g - 1.0, 1.0),
            0.0,
        )
        cov_multi = (diff_multi * scale_multi[:, None]).T @ diff_multi

        if self._lonely_strata_count == 0:
            return 0.5 * (cov_multi + cov_multi.T)

        lonely_noncert = (~multi_pair) & (pair_fpc > 1e-7)
        if self.lonely_psu == "adjust":
            diff_lonely = pair_tot[lonely_noncert] - grand_mean[None, :]
            scale_lonely = pair_fpc[lonely_noncert]
            cov_lonely = (diff_lonely * scale_lonely[:, None]).T @ diff_lonely
            cov = cov_multi + cov_lonely
            return 0.5 * (cov + cov.T)

        if self.lonely_psu == "average":
            n_ok = int(self._n_strata - self._lonely_strata_count)
            if n_ok <= 0:
                warnings.warn(
                    "All non-certainty strata have only 1 PSU; falling back to lonely_psu='adjust'.",
                    UserWarning,
                    stacklevel=2,
                )
                diff_lonely = pair_tot[lonely_noncert] - grand_mean[None, :]
                scale_lonely = pair_fpc[lonely_noncert]
                cov = cov_multi + (diff_lonely * scale_lonely[:, None]).T @ diff_lonely
                return 0.5 * (cov + cov.T)
            # Exact CRAN survey:::onestage scaling: sum(valid_strata) * nstrat / nokstrat.
            cov = cov_multi * (float(self._n_strata) / float(n_ok))
            return 0.5 * (cov + cov.T)

        if self.lonely_psu == "certainty":
            return 0.5 * (cov_multi + cov_multi.T)

        if self.lonely_psu == "remove":
            warnings.warn(
                f"{self._lonely_strata_count} single-PSU stratum/strata ignored (lonely_psu='remove').",
                UserWarning,
                stacklevel=2,
            )
            return 0.5 * (cov_multi + cov_multi.T)

        raise ValueError(f"Unsupported lonely_psu strategy: {self.lonely_psu}")

    def taylor_cluster_bilinear(self, z1: np.ndarray, z2: np.ndarray) -> float:
        """Compute the exact stratified PSU-clustered Taylor bilinear covariance."""
        a = np.asarray(z1, dtype=np.float64)
        b = np.asarray(z2, dtype=np.float64)
        if a.shape != (self._n_obs,) or b.shape != (self._n_obs,):
            raise ValueError(f"z1 and z2 must be 1-D arrays of length {self._n_obs}.")
        cov = self.taylor_cluster_covariance(np.column_stack([a, b]))
        return float(cov[0, 1])

    def taylor_cluster_variance(self, psi: np.ndarray, jacobian: float) -> float:
        """Compute exact stratified PSU-clustered Taylor-linearized variance."""
        if not np.isfinite(jacobian) or abs(jacobian) < 1e-15:
            raise ValueError("jacobian must be finite and non-zero.")
        psi_arr = np.asarray(psi, dtype=np.float64)
        w_norm = self.weights / np.sum(self.weights)
        z = -(w_norm * psi_arr) / float(jacobian)
        cov = self.taylor_cluster_covariance(z)
        return float(max(cov[0, 0], 0.0))

    def weighted_iid_covariance(self, Z: np.ndarray) -> np.ndarray:
        """Compute weighted i.i.d. sandwich covariance ignoring PSU clustering."""
        Z_arr = np.asarray(Z, dtype=np.float64)
        Z_mat = Z_arr[:, None] if Z_arr.ndim == 1 else Z_arr
        n = Z_mat.shape[0]
        diff = Z_mat - np.mean(Z_mat, axis=0, keepdims=True)
        cov = (float(n) / max(float(n) - 1.0, 1.0)) * (diff.T @ diff)
        return 0.5 * (cov + cov.T)

    def weighted_iid_variance(self, psi: np.ndarray, jacobian: float) -> float:
        """Compute weighted i.i.d. sandwich variance ignoring PSU clustering."""
        psi_arr = np.asarray(psi, dtype=np.float64)
        w_norm = self.weights / np.sum(self.weights)
        z = -(w_norm * psi_arr) / float(jacobian)
        return float(max(self.weighted_iid_covariance(z)[0, 0], 0.0))

    def replicate_multipliers(
        self,
        n_replicates: int,
        method: Optional[str] = None,
        fay_rho: Optional[float] = None,
    ) -> np.ndarray:
        """Return per-replicate variance multipliers ``c_r`` of shape ``(R,)``.

        So that ``Cov_rep = sum_{r=1}^R c_r (theta^(r) - theta_hat)(theta^(r) - theta_hat)^T``.
        """
        m = (self.replicate_method if method is None else method).lower()
        rho = self.fay_rho if fay_rho is None else float(fay_rho)
        r_count = int(n_replicates)

        if m == "brr":
            return np.full(r_count, 1.0 / float(r_count), dtype=np.float64)
        if m == "fay":
            return np.full(
                r_count, 1.0 / (float(r_count) * ((1.0 - rho) ** 2)), dtype=np.float64
            )
        if m == "jk1":
            return np.full(r_count, (float(r_count) - 1.0) / float(r_count), dtype=np.float64)
        if m == "sdr":
            # Official US Census Bureau ACS/CPS Successive Difference Replication: 4 / R.
            return np.full(r_count, 4.0 / float(r_count), dtype=np.float64)
        if m == "bootstrap":
            scale = (1.0 / max(float(r_count) - 1.0, 1.0)) if self.rep_scale is None else self.rep_scale
            if self.rep_rscales is not None and self.rep_rscales.size == r_count:
                return scale * self.rep_rscales
            return np.full(r_count, scale, dtype=np.float64)
        if m == "custom":
            scale = 1.0 if self.rep_scale is None else float(self.rep_scale)
            if self.rep_rscales is not None and self.rep_rscales.size == r_count:
                return scale * self.rep_rscales
            return np.full(r_count, scale, dtype=np.float64)
        if m == "jkn":
            if self.stratum_replicates is None or self.stratum_replicates.size != r_count:
                raise ValueError("jkn variance requires stratum_replicates matching R.")
            c = np.zeros(r_count, dtype=np.float64)
            for st_id in np.unique(self.stratum_replicates):
                mask = self.stratum_replicates == st_id
                r_h = int(np.sum(mask))
                if r_h > 1:
                    c[mask] = (float(r_h) - 1.0) / float(r_h)
            return c
        raise ValueError(f"Unsupported replicate variance method: {m}")

    def replicate_covariance(
        self,
        theta_hat: np.ndarray,
        theta_reps: np.ndarray,
        method: Optional[str] = None,
        fay_rho: Optional[float] = None,
    ) -> np.ndarray:
        """Compute exact replicate-weight covariance matrix for vector estimates.

        Args:
            theta_hat: Full-sample estimate of shape ``(q,)`` (or scalar).
            theta_reps: Replicate estimates of shape ``(R, q)`` (or ``(R,)``).
            method: Optional override for ``self.replicate_method``.
            fay_rho: Optional override for ``self.fay_rho``.

        Returns:
            Symmetric positive semi-definite covariance matrix of shape ``(q, q)``.
        """
        th = np.atleast_1d(np.asarray(theta_hat, dtype=np.float64))
        reps = np.asarray(theta_reps, dtype=np.float64)
        if reps.ndim == 1:
            reps = reps[:, None]
        if reps.ndim != 2 or reps.shape[1] != th.size or reps.shape[0] < 2:
            raise ValueError(
                f"theta_reps must have shape (R >= 2, {th.size}), got {reps.shape}."
            )
        c = self.replicate_multipliers(reps.shape[0], method=method, fay_rho=fay_rho)
        diffs = reps - th[None, :]
        cov = (diffs * c[:, None]).T @ diffs
        return 0.5 * (cov + cov.T)

    def replicate_variance(
        self,
        theta_hat: float,
        theta_reps: np.ndarray,
        method: Optional[str] = None,
        fay_rho: Optional[float] = None,
    ) -> float:
        """Compute exact scalar replicate-weight variance from replicate estimates."""
        reps = np.asarray(theta_reps, dtype=np.float64)
        if reps.ndim != 1 or reps.size < 2:
            raise ValueError("theta_reps must be a 1-D array with at least 2 replicates.")
        cov = self.replicate_covariance(
            np.array([float(theta_hat)], dtype=np.float64),
            reps[:, None],
            method=method,
            fay_rho=fay_rho,
        )
        return float(max(cov[0, 0], 0.0))

    def replicate_dot(
        self,
        values: np.ndarray,
        chunk_size: Optional[int] = None,
    ) -> np.ndarray:
        """Compute ``values.T @ replicate_weights`` with optional memory-bounded chunking.

        Args:
            values: Array of shape ``(n_obs,)`` or ``(n_obs, k)``.
            chunk_size: Optional override for ``self.chunk_size``.

        Returns:
            Array of shape ``(R,)`` if ``values`` is 1-D, or ``(k, R)`` if 2-D.
        """
        if self.replicate_weights is None:
            raise ValueError("Design has no replicate_weights.")
        w_reps = self.replicate_weights
        r_count = w_reps.shape[1]
        cs = self.chunk_size if chunk_size is None else chunk_size
        v = np.asarray(values, dtype=np.float64)
        is_1d = v.ndim == 1
        if is_1d:
            v2 = v[:, None]
        else:
            v2 = v
        k = v2.shape[1]
        if cs is None or cs >= r_count:
            res = v2.T @ w_reps
        else:
            res = np.empty((k, r_count), dtype=np.float64)
            for start in range(0, r_count, cs):
                end = min(start + cs, r_count)
                res[:, start:end] = v2.T @ w_reps[:, start:end]
        return res[0] if is_1d else res

    def psu_multiplier_bootstrap(
        self,
        Z: np.ndarray,
        n_boot: int = 1000,
        distribution: str = "normal",
        random_state: int = 42,
        alpha: float = 0.05,
        se_override: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Design-compatible PSU-level multiplier bootstrap for simultaneous inference.

        Draws independent multipliers at the nested ``(stratum, PSU)`` level and
        applies them to stratum-centered, FPC-scaled PSU totals of ``Z`` so that
        the conditional covariance of each bootstrap draw equals the stratified
        PSU Taylor covariance matrix ``taylor_cluster_covariance(Z)`` exactly.

        Args:
            Z: Linearized observation-level influence matrix of shape ``(n_obs, q)``.
            n_boot: Number of multiplier bootstrap draws (default ``1000``).
            distribution: Multiplier distribution: ``"normal"`` (Gaussian),
                ``"rademacher"`` (``{-1, +1}``), or ``"mammen"`` (wild two-point).
            random_state: Deterministic seed.
            alpha: Familywise significance level (default ``0.05``).
            se_override: Optional length-``q`` SE vector to studentize the
                sup-t statistic (defaults to Taylor SE from ``Z``).

        Returns:
            Dictionary with ``crit`` (simultaneous critical value ``c_sim``),
            ``max_t_draws`` (shape ``(n_boot,)``), ``boot_draws`` (shape ``(n_boot, q)``),
            ``se`` (shape ``(q,)``), and ``distribution``.
        """
        Z_arr = np.asarray(Z, dtype=np.float64)
        Z_mat = Z_arr[:, None] if Z_arr.ndim == 1 else Z_arr
        if Z_mat.shape[0] != self._n_obs:
            raise ValueError(f"Z must have {self._n_obs} rows.")
        Z_proj = self._project_calibration_residuals(Z_mat)
        q = Z_proj.shape[1]

        pair_tot = np.zeros((self._n_pairs, q), dtype=np.float64)
        for col in range(q):
            pair_tot[:, col] = np.bincount(
                self._pair_codes, weights=Z_proj[:, col], minlength=self._n_pairs
            )

        g_h = self._stratum_pair_counts.astype(np.float64)
        fpc_h = self._stratum_fpc_factor
        st_sum = np.zeros((self._n_strata, q), dtype=np.float64)
        for col in range(q):
            st_sum[:, col] = np.bincount(
                self._pair_strata, weights=pair_tot[:, col], minlength=self._n_strata
            )
        st_mean = st_sum / np.maximum(g_h[:, None], 1.0)
        grand_mean = np.sum(Z_proj, axis=0) / float(self._n_pairs)

        pair_g = g_h[self._pair_strata]
        pair_fpc = fpc_h[self._pair_strata]
        multi_pair = pair_g > 1.0

        # Scale each PSU residual so sum_g (u_g u_g^T) matches cov_taylor exactly.
        centered = np.where(
            multi_pair[:, None],
            pair_tot - st_mean[self._pair_strata],
            pair_tot - grand_mean[None, :] if self.lonely_psu == "adjust" else 0.0,
        )
        scale_sq = np.where(
            multi_pair,
            pair_fpc * pair_g / np.maximum(pair_g - 1.0, 1.0),
            pair_fpc if self.lonely_psu == "adjust" else 0.0,
        )
        if self.lonely_psu == "average" and self._lonely_strata_count > 0:
            n_ok = max(self._n_strata - self._lonely_strata_count, 1)
            scale_sq = scale_sq * (float(self._n_strata) / float(n_ok))

        U = centered * np.sqrt(np.maximum(scale_sq, 0.0))[:, None]  # (n_pairs, q)
        cov_exact = U.T @ U
        se_use = (
            np.sqrt(np.maximum(np.diag(cov_exact), 1e-30))
            if se_override is None
            else np.maximum(np.asarray(se_override, dtype=np.float64), 1e-30)
        )

        rng = np.random.default_rng(random_state)
        dist = distribution.lower()
        if dist == "normal":
            xi = rng.standard_normal((int(n_boot), self._n_pairs))
        elif dist == "rademacher":
            xi = rng.choice(np.array([-1.0, 1.0]), size=(int(n_boot), self._n_pairs))
        elif dist == "mammen":
            s5 = np.sqrt(5.0)
            p_lo = (s5 + 1.0) / (2.0 * s5)
            v_lo = -(s5 - 1.0) / 2.0
            v_hi = (s5 + 1.0) / 2.0
            xi = np.where(rng.random((int(n_boot), self._n_pairs)) < p_lo, v_lo, v_hi)
        else:
            raise ValueError("distribution must be 'normal', 'rademacher', or 'mammen'.")

        draws = xi @ U  # (n_boot, q)
        t_draws = np.abs(draws) / se_use[None, :]
        max_t = np.max(t_draws, axis=1)
        crit = float(np.quantile(max_t, 1.0 - float(alpha)))
        return {
            "crit": crit,
            "max_t_draws": max_t,
            "boot_draws": draws,
            "se": se_use,
            "distribution": dist,
        }

    def calibrate_poststratify(
        self,
        strata_cal: np.ndarray,
        population_totals: Dict[Any, float],
        propagate_replicates: bool = True,
    ) -> "SurveyDesign":
        """Return a post-stratified ``SurveyDesign`` with exact calibration variance.

        Rescales full-sample weights (and optionally each replicate weight column)
        within post-stratum cells to match known population totals, and attaches
        CRAN-``survey``-equivalent post-stratification residual projection for
        Taylor linearization.

        Args:
            strata_cal: 1-D post-stratum labels of shape ``(n_obs,)``.
            population_totals: Mapping from each post-stratum label to its known
                population total ``N_c > 0``.
            propagate_replicates: If ``True`` and replicate weights are present,
                post-stratifies every replicate weight column identically.

        Returns:
            New calibrated ``SurveyDesign``.
        """
        labels = np.asarray(strata_cal)
        if labels.ndim != 1 or labels.size != self._n_obs:
            raise ValueError("strata_cal must be a 1-D array matching n_obs.")
        uniq, codes = np.unique(labels, return_inverse=True)
        n_g = uniq.size
        pop_vec = np.empty(n_g, dtype=np.float64)
        for idx_g, lbl in enumerate(uniq):
            if lbl not in population_totals:
                raise ValueError(f"Post-stratum '{lbl}' missing from population_totals.")
            val = float(population_totals[lbl])
            if val <= 0.0:
                raise ValueError("population_totals values must be strictly positive.")
            pop_vec[idx_g] = val

        w_old = self.weights.copy()
        cell_sum = np.bincount(codes, weights=w_old, minlength=n_g)
        if np.any(cell_sum <= 0.0):
            raise ValueError("Every post-stratum must have positive sample weight sum.")
        factors = pop_vec / cell_sum
        w_new = w_old * factors[codes]

        w_reps_new: Optional[np.ndarray] = None
        if self.replicate_weights is not None:
            w_reps_new = self.replicate_weights.copy()
            if propagate_replicates:
                for r in range(w_reps_new.shape[1]):
                    wr = w_reps_new[:, r]
                    cs = np.bincount(codes, weights=wr, minlength=n_g)
                    f_r = np.where(cs > 0.0, pop_vec / np.maximum(cs, 1e-30), 1.0)
                    w_reps_new[:, r] = wr * f_r[codes]

        new_des = self._clone_with_weights(w_new, w_reps_new)
        new_des._cal_steps = list(self._cal_steps) + [
            {
                "kind": "poststrat",
                "codes": codes.astype(np.int64, copy=False),
                "n_groups": int(n_g),
                "w_cal": w_new.copy(),
                "w_old": w_old.copy(),
            }
        ]
        new_des.spec = SurveyDesignSpec(
            weights=w_new,
            clusters=new_des.clusters,
            strata=new_des.strata,
            replicate_weights=w_reps_new,
            replicate_method=new_des.replicate_method,
            fay_rho=new_des.fay_rho,
            stratum_replicates=new_des.stratum_replicates,
            fpc=new_des.fpc,
            lonely_psu=new_des.lonely_psu,
            rep_scale=new_des.rep_scale,
            rep_rscales=new_des.rep_rscales,
            calibrated=True,
        )
        return new_des

    def calibrate_raking(
        self,
        margins: Sequence[Tuple[np.ndarray, Dict[Any, float]]],
        max_iter: int = 50,
        tol: float = 1e-9,
        propagate_replicates: bool = True,
    ) -> "SurveyDesign":
        """Return a raked (IPF-calibrated) ``SurveyDesign`` with calibration variance.

        Iteratively adjusts weights across multiple categorical marginal totals
        (Deming-Stephan iterative proportional fitting) and attaches alternating
        raking residual projections for Taylor linearization.

        Args:
            margins: Sequence of ``(labels_1d, pop_totals_dict)`` pairs.
            max_iter: Maximum raking iterations.
            tol: Relative convergence tolerance on marginal totals.
            propagate_replicates: Whether to rake each replicate weight column.

        Returns:
            New raked ``SurveyDesign``.
        """
        if len(margins) < 1:
            raise ValueError("margins must contain at least one margin specification.")
        parsed = []
        for labels_raw, pop_dict in margins:
            lbls = np.asarray(labels_raw)
            if lbls.ndim != 1 or lbls.size != self._n_obs:
                raise ValueError("Each margin label array must have length n_obs.")
            uniq, codes = np.unique(lbls, return_inverse=True)
            pop_vec = np.array([float(pop_dict[u]) for u in uniq], dtype=np.float64)
            if np.any(pop_vec <= 0.0):
                raise ValueError("All marginal population totals must be positive.")
            parsed.append((codes.astype(np.int64, copy=False), int(uniq.size), pop_vec))

        def _rake_vec(w_in: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
            w_cur = w_in.copy()
            last_margin_w: List[np.ndarray] = [w_cur.copy() for _ in parsed]
            for _ in range(max_iter):
                max_rel = 0.0
                margin_w_iter: List[np.ndarray] = []
                for codes, n_g, pop_vec in parsed:
                    cs = np.bincount(codes, weights=w_cur, minlength=n_g)
                    rel = float(np.max(np.abs(cs - pop_vec) / pop_vec))
                    max_rel = max(max_rel, rel)
                    fac = np.where(cs > 0.0, pop_vec / np.maximum(cs, 1e-30), 1.0)
                    w_cur = w_cur * fac[codes]
                    margin_w_iter.append(w_cur.copy())
                last_margin_w = margin_w_iter
                if max_rel < tol:
                    break
            return w_cur, last_margin_w

        w_new, last_margin_weights = _rake_vec(self.weights)
        w_reps_new: Optional[np.ndarray] = None
        if self.replicate_weights is not None:
            w_reps_new = self.replicate_weights.copy()
            if propagate_replicates:
                for r in range(w_reps_new.shape[1]):
                    w_reps_new[:, r], _ = _rake_vec(w_reps_new[:, r])

        new_des = self._clone_with_weights(w_new, w_reps_new)
        rake_margins = [
            {"codes": codes, "n_groups": n_g, "weights": mw}
            for (codes, n_g, _), mw in zip(parsed, last_margin_weights)
        ]
        new_des._cal_steps = list(self._cal_steps) + [
            {"kind": "raking", "margins": rake_margins, "n_iter": 10}
        ]
        new_des.spec = SurveyDesignSpec(
            weights=w_new,
            clusters=new_des.clusters,
            strata=new_des.strata,
            replicate_weights=w_reps_new,
            replicate_method=new_des.replicate_method,
            fay_rho=new_des.fay_rho,
            stratum_replicates=new_des.stratum_replicates,
            fpc=new_des.fpc,
            lonely_psu=new_des.lonely_psu,
            rep_scale=new_des.rep_scale,
            rep_rscales=new_des.rep_rscales,
            calibrated=True,
        )
        return new_des

    def _clone_with_weights(
        self,
        new_weights: np.ndarray,
        new_replicates: Optional[np.ndarray],
    ) -> "SurveyDesign":
        """Internal helper preserving design metadata with updated weights."""
        return SurveyDesign(
            weights=new_weights,
            clusters=self.clusters if self._has_explicit_clusters else None,
            strata=self.strata if self._has_explicit_strata else None,
            replicate_weights=new_replicates,
            replicate_method=self.replicate_method,
            fay_rho=self.fay_rho,
            stratum_replicates=self.stratum_replicates,
            fpc=self.fpc,
            lonely_psu=self.lonely_psu,
            rep_scale=self.rep_scale,
            rep_rscales=self.rep_rscales,
            chunk_size=self.chunk_size,
        )

    def cluster_stratified_kfold(
        self,
        n_splits: int = 5,
        random_state: int = 42,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate atomic cluster-stratified K-fold splits preventing PSU leakage.

        Every unique PSU is assigned atomically to a single validation fold while
        balancing cluster counts and weight mass across explicit strata.
        """
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        if n_splits > self._n_clusters:
            raise ValueError(
                f"n_splits ({n_splits}) cannot exceed number of clusters ({self._n_clusters})."
            )

        rng = np.random.default_rng(random_state)
        fold_of_cluster: Dict[int, int] = {}

        # Fast vectorized modal stratum per cluster and cluster size.
        cluster_sizes = np.bincount(self.clusters, minlength=self._n_clusters)
        order_c = np.argsort(self.clusters, kind="mergesort")
        sorted_c = self.clusters[order_c]
        sorted_s = self.strata[order_c]
        starts = np.searchsorted(sorted_c, np.arange(self._n_clusters))
        ends = np.append(starts[1:], self._n_obs)

        by_stratum: Dict[int, List[int]] = {}
        for cid in range(self._n_clusters):
            s_slice = sorted_s[starts[cid] : ends[cid]]
            if s_slice.size == 1 or np.all(s_slice == s_slice[0]):
                st_id = int(s_slice[0])
            else:
                vals, cnts = np.unique(s_slice, return_counts=True)
                st_id = int(vals[int(np.argmax(cnts))])
            by_stratum.setdefault(st_id, []).append(cid)

        fold_load = np.zeros(n_splits, dtype=np.int64)
        for st_id in sorted(by_stratum.keys()):
            cids = np.array(by_stratum[st_id], dtype=np.int64)
            rng.shuffle(cids)
            order = np.argsort(fold_load, kind="stable")
            for pos, cid in enumerate(cids):
                f = int(order[pos % n_splits])
                fold_of_cluster[int(cid)] = f
                fold_load[f] += int(cluster_sizes[cid])

        fold_lookup = np.array([fold_of_cluster[c] for c in range(self._n_clusters)], dtype=np.int64)
        fold_assign = fold_lookup[self.clusters]
        all_idx = np.arange(self._n_obs, dtype=np.int64)
        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        for k in range(n_splits):
            test_mask = fold_assign == k
            train_idx = all_idx[~test_mask]
            test_idx = all_idx[test_mask]
            if train_idx.size == 0 or test_idx.size == 0:
                raise RuntimeError("Empty fold produced during cluster-stratified splitting.")
            splits.append((train_idx, test_idx))
        return splits

    def to_rao_wu_bootstrap(
        self,
        n_replicates: int = 200,
        random_state: int = 42,
    ) -> "SurveyDesign":
        """Generate Rao-Wu-Yue rescaled multistage bootstrap replicate weights.

        Within each multi-PSU stratum ``h`` with ``g_h >= 2`` sampled PSUs, draws
        ``m_h = g_h - 1`` PSUs with replacement and rescales weights by
        ``w_i^(r) = w_i * [1 - sqrt(m_h/(g_h - 1)) * sqrt(fpc_h) + sqrt(m_h/(g_h - 1)) * sqrt(fpc_h) * (g_h / m_h) * m_{hg}^*(r)]``
        which for ``m_h = g_h - 1`` simplifies to ``w_i * [(1 - sqrt(fpc_h)) + sqrt(fpc_h) * (g_h / (g_h - 1)) * m_{hg}^*(r)]``
        (Rao, Wu & Yue, 1992).

        Args:
            n_replicates: Number of bootstrap replicate columns ``R >= 2``.
            random_state: Deterministic seed.

        Returns:
            New ``SurveyDesign`` with ``replicate_method="bootstrap"`` and
            ``rep_scale = 1 / (R - 1)``.
        """
        r_count = int(n_replicates)
        if r_count < 2:
            raise ValueError("n_replicates must be at least 2.")
        rng = np.random.default_rng(random_state)
        w_reps = np.repeat(self.weights[:, None], r_count, axis=1)

        # Group pair indices by stratum.
        for h in range(self._n_strata):
            pairs_h = np.flatnonzero(self._pair_strata == h)
            g_h = pairs_h.size
            if g_h < 2:
                continue
            m_h = g_h - 1
            sqrt_fpc = float(np.sqrt(max(self._stratum_fpc_factor[h], 0.0)))
            scale_mult = sqrt_fpc * (float(g_h) / float(m_h))
            base_shift = 1.0 - sqrt_fpc

            # Draw (r_count, m_h) PSU indices in [0, g_h) and count selections.
            draws = rng.integers(0, g_h, size=(r_count, m_h))
            counts = np.zeros((g_h, r_count), dtype=np.float64)
            for r in range(r_count):
                counts[:, r] = np.bincount(draws[r], minlength=g_h)
            factors = base_shift + scale_mult * counts  # (g_h, r_count)

            # Map pair factors back to observation indices in stratum h.
            obs_h = np.flatnonzero(self.strata == h)
            local_pair_pos = np.searchsorted(pairs_h, self._pair_codes[obs_h])
            w_reps[obs_h, :] *= factors[local_pair_pos, :]

        return SurveyDesign(
            weights=self.weights,
            clusters=self.clusters if self._has_explicit_clusters else None,
            strata=self.strata if self._has_explicit_strata else None,
            replicate_weights=w_reps,
            replicate_method="bootstrap",
            fpc=self.fpc,
            lonely_psu=self.lonely_psu,
            rep_scale=1.0 / float(r_count - 1),
            chunk_size=self.chunk_size,
        )

    @classmethod
    def from_iea_jrr(
        cls,
        weights: np.ndarray,
        jkzone: np.ndarray,
        jkrep: np.ndarray,
        clusters: Optional[np.ndarray] = None,
        country: Optional[np.ndarray] = None,
        chunk_size: Optional[int] = None,
    ) -> "SurveyDesign":
        """Construct an official IEA paired-zone Stratified JKn (JRR) design.

        Implements the symmetric paired jackknife repeated replication scheme
        used by IEA TIMSS and PIRLS.
        """
        w = np.asarray(weights, dtype=np.float64)
        z_raw = np.asarray(jkzone)
        r_raw = np.asarray(jkrep, dtype=np.int64)
        if country is not None:
            c_raw = np.asarray(country)
            zone_keys = np.array([f"{c}_{z}" for c, z in zip(c_raw, z_raw)], dtype=object)
        else:
            zone_keys = z_raw
        _, z_codes = np.unique(zone_keys, return_inverse=True)
        n_zones = int(z_codes.max()) + 1

        rep_cols: List[np.ndarray] = []
        st_reps: List[int] = []
        for z in range(n_zones):
            in_z = z_codes == z
            m0 = in_z & (r_raw == 0)
            m1 = in_z & (r_raw == 1)
            if np.any(m0) and np.any(m1):
                w0 = w.copy()
                w0[m0] = 0.0
                w0[m1] *= 2.0
                w1 = w.copy()
                w1[m1] = 0.0
                w1[m0] *= 2.0
                rep_cols.append(w0)
                rep_cols.append(w1)
                st_reps.append(z)
                st_reps.append(z)
        if len(rep_cols) < 2:
            raise ValueError("No valid paired (jkrep=0 and jkrep=1) jackknife zones found.")
        w_reps = np.column_stack(rep_cols)
        psu = (z_codes * 2 + (r_raw == 1).astype(np.int64)) if clusters is None else clusters
        return cls(
            weights=w,
            clusters=psu,
            strata=z_codes,
            replicate_weights=w_reps,
            replicate_method="jkn",
            stratum_replicates=np.asarray(st_reps, dtype=np.int64),
            chunk_size=chunk_size,
        )

    @classmethod
    def from_piaac(
        cls,
        weights: np.ndarray,
        replicate_weights: np.ndarray,
        vemethod: str = "FAY",
        fay_rho: float = 0.3,
        clusters: Optional[np.ndarray] = None,
        strata: Optional[np.ndarray] = None,
        n_active_replicates: Optional[int] = None,
        chunk_size: Optional[int] = None,
    ) -> "SurveyDesign":
        """Construct an official OECD PIAAC Cycle 1/2 survey design.

        Supports all three PIAAC variance schemes indicated by ``VEMETHOD``:
        ``"FAY"`` (Fay-BRR with ``fay_rho=0.3``), ``"JK1"`` (unstratified
        jackknife), and ``"JK2"`` (paired-stratum jackknife with ``c_r = 1``).
        Automatically trims inactive replicate columns when ``n_active_replicates``
        (``VENREPS``) is smaller than ``replicate_weights.shape[1]`` (e.g., USA
        uses 44 active replicates out of 80 columns in PIAAC Cycle 2).
        """
        w_reps = np.asarray(replicate_weights, dtype=np.float64)
        if n_active_replicates is not None:
            r_act = int(n_active_replicates)
            if r_act < 2 or r_act > w_reps.shape[1]:
                raise ValueError("n_active_replicates must be in [2, R].")
            w_reps = w_reps[:, :r_act]
        vm = vemethod.strip().upper()
        if vm in {"FAY", "FAY-BRR", "BRR"}:
            return cls(
                weights=weights,
                clusters=clusters,
                strata=strata,
                replicate_weights=w_reps,
                replicate_method="fay" if vm != "BRR" else "brr",
                fay_rho=float(fay_rho),
                chunk_size=chunk_size,
            )
        if vm == "JK1":
            return cls(
                weights=weights,
                clusters=clusters,
                strata=strata,
                replicate_weights=w_reps,
                replicate_method="jk1",
                chunk_size=chunk_size,
            )
        if vm == "JK2":
            # OECD PIAAC JK2 uses factor c_r = 1.0 per replicate (one deleted per pair).
            return cls(
                weights=weights,
                clusters=clusters,
                strata=strata,
                replicate_weights=w_reps,
                replicate_method="custom",
                rep_scale=1.0,
                chunk_size=chunk_size,
            )
        raise ValueError(f"Unsupported PIAAC VEMETHOD '{vemethod}'; expected FAY, JK1, or JK2.")

    @classmethod
    def from_dataframe(
        cls,
        df: Any,
        weight_col: str,
        cluster_col: Optional[str] = None,
        strata_col: Optional[str] = None,
        rep_cols: Optional[Sequence[str]] = None,
        rep_prefix: Optional[str] = None,
        replicate_method: str = "auto",
        fay_rho: float = 0.5,
        stratum_replicates: Optional[np.ndarray] = None,
        fpc_col: Optional[str] = None,
        lonely_psu: str = "adjust",
        rep_scale: Optional[float] = None,
        rep_rscales: Optional[np.ndarray] = None,
        chunk_size: Optional[int] = None,
    ) -> "SurveyDesign":
        """Construct a ``SurveyDesign`` directly from a ``pandas.DataFrame``."""
        w = df[weight_col].to_numpy(dtype=np.float64)
        psu = None if cluster_col is None else df[cluster_col].to_numpy()
        st = None if strata_col is None else df[strata_col].to_numpy()
        fpc = None if fpc_col is None else df[fpc_col].to_numpy(dtype=np.float64)
        w_reps = None
        if rep_cols is not None:
            w_reps = df[list(rep_cols)].to_numpy(dtype=np.float64)
        elif rep_prefix is not None:
            matched = [c for c in df.columns if str(c).startswith(rep_prefix)]
            if len(matched) < 2:
                raise ValueError(f"Found fewer than 2 columns starting with '{rep_prefix}'.")
            w_reps = df[matched].to_numpy(dtype=np.float64)
        return cls(
            weights=w,
            clusters=psu,
            strata=st,
            replicate_weights=w_reps,
            replicate_method=replicate_method,
            fay_rho=fay_rho,
            stratum_replicates=stratum_replicates,
            fpc=fpc,
            lonely_psu=lonely_psu,
            rep_scale=rep_scale,
            rep_rscales=rep_rscales,
            chunk_size=chunk_size,
        )


def rubin_pool(
    thetas: np.ndarray,
    variances: np.ndarray,
    df_complete: float,
    alpha: float = 0.05,
) -> dict:
    """Combine M plausible-value or multiple-imputation estimates via Rubin's rules.

    Computes pooled point estimate, within-imputation variance ``U_bar``,
    between-imputation variance ``B``, total variance ``T = U_bar + (1 + 1/M) B``,
    fraction of missing information (FMI), and Barnard-Rubin (1999) small-sample
    adjusted degrees of freedom.
    """
    th = np.asarray(thetas, dtype=np.float64)
    u = np.asarray(variances, dtype=np.float64)
    if th.ndim != 1 or u.ndim != 1 or th.size != u.size or th.size < 2:
        raise ValueError("thetas and variances must be 1-D arrays of equal length M >= 2.")
    if np.any(u < 0.0) or not np.all(np.isfinite(u)) or not np.all(np.isfinite(th)):
        raise ValueError("thetas must be finite and variances must be finite and non-negative.")
    if df_complete <= 0.0:
        raise ValueError("df_complete must be strictly positive.")

    m = float(th.size)
    theta_bar = float(np.mean(th))
    u_bar = float(np.mean(u))
    b_var = float(np.sum((th - theta_bar) ** 2) / (m - 1.0))
    total_var = u_bar + (1.0 + 1.0 / m) * b_var
    se = float(np.sqrt(max(total_var, 0.0)))

    if total_var <= 0.0 or b_var <= 1e-18:
        df_br = float(df_complete)
        fmi = 0.0
    else:
        lam = ((1.0 + 1.0 / m) * b_var) / total_var
        r_m = ((1.0 + 1.0 / m) * b_var) / max(u_bar, 1e-18)
        nu_old = (m - 1.0) * ((1.0 + 1.0 / r_m) ** 2) if u_bar > 0.0 else (m - 1.0)
        nu_obs = ((df_complete + 1.0) / (df_complete + 3.0)) * df_complete * max(1.0 - lam, 1e-12)
        df_br = float(1.0 / (1.0 / nu_old + 1.0 / nu_obs))
        fmi = float((r_m + 2.0 / (df_br + 3.0)) / (r_m + 1.0))

    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_br))
    ci_low = theta_bar - t_crit * se
    ci_high = theta_bar + t_crit * se
    t_stat = theta_bar / se if se > 0.0 else np.inf
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=df_br)) if np.isfinite(t_stat) else 0.0

    return {
        "theta": theta_bar,
        "se": se,
        "total_var": float(total_var),
        "within_var": u_bar,
        "between_var": b_var,
        "fmi": fmi,
        "df": df_br,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "t_stat": float(t_stat),
        "p_value": p_value,
    }


def rubin_pool_multivariate(
    thetas: np.ndarray,
    covariances: np.ndarray,
    df_complete: float,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Multivariate Rubin (1987) pooling for M plausible-value parameter vectors.

    Args:
        thetas: Matrix of shape ``(M, q)`` of per-imputation parameter vectors.
        covariances: Tensor of shape ``(M, q, q)`` of per-imputation covariance matrices.
        df_complete: Complete-data survey degrees of freedom.
        alpha: Two-sided significance level.

    Returns:
        Dictionary containing pooled ``theta``, ``cov``, ``within_cov``,
        ``between_cov``, ``se``, ``df`` (minimum coordinate Barnard-Rubin df),
        ``df_vec``, ``ci_low``, ``ci_high``, ``t_stat``, and ``p_value``.
    """
    th = np.asarray(thetas, dtype=np.float64)
    covs = np.asarray(covariances, dtype=np.float64)
    if th.ndim != 2 or covs.ndim != 3 or th.shape[0] != covs.shape[0] or th.shape[0] < 2:
        raise ValueError("thetas must have shape (M>=2, q) and covariances (M, q, q).")
    m, q = th.shape
    if covs.shape[1:] != (q, q):
        raise ValueError(f"covariances must have shape ({m}, {q}, {q}).")

    theta_bar = np.mean(th, axis=0)
    u_bar = np.mean(covs, axis=0)
    diffs = th - theta_bar[None, :]
    b_cov = (diffs.T @ diffs) / float(m - 1)
    t_cov = u_bar + (1.0 + 1.0 / float(m)) * b_cov
    t_cov = 0.5 * (t_cov + t_cov.T)
    se = np.sqrt(np.maximum(np.diag(t_cov), 0.0))

    df_vec = np.empty(q, dtype=np.float64)
    fmi_vec = np.empty(q, dtype=np.float64)
    for j in range(q):
        scalar_p = rubin_pool(th[:, j], np.maximum(covs[:, j, j], 0.0), df_complete, alpha=alpha)
        df_vec[j] = scalar_p["df"]
        fmi_vec[j] = scalar_p["fmi"]
    df_joint = float(np.min(df_vec))

    t_crit = stats.t.ppf(1.0 - alpha / 2.0, df=df_vec)
    ci_low = theta_bar - t_crit * se
    ci_high = theta_bar + t_crit * se
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(se > 0.0, theta_bar / se, np.inf)
    p_value = np.where(np.isfinite(t_stat), 2.0 * stats.t.sf(np.abs(t_stat), df=df_vec), 0.0)

    return {
        "theta": theta_bar,
        "cov": t_cov,
        "within_cov": u_bar,
        "between_cov": b_cov,
        "se": se,
        "df": df_joint,
        "df_vec": df_vec,
        "fmi_vec": fmi_vec,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "t_stat": t_stat,
        "p_value": p_value,
    }
