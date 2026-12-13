"""Pluggable Neyman-orthogonal score abstractions for complex-survey DML.

Every causal model in ``surveydml`` implements the linear Neyman-orthogonal score
protocol::

    psi(W; theta, eta) = psi_a(W; eta) @ theta + psi_b(W; eta)

where ``theta`` is a parameter vector of length ``q >= 1``, ``psi_a`` has shape
``(n_obs, q, q)`` (or ``(n_obs,)`` for ``q == 1``), and ``psi_b`` has shape
``(n_obs, q)`` (or ``(n_obs,)`` for ``q == 1``). Any user-defined subclass of
:class:`OrthogonalScore` automatically inherits atomic cluster-stratified
cross-fitting, all seven linear replicate variance engines, stratified PSU
Taylor covariance with FPC/lonely-PSU/calibration support, unbiased subpopulation
domain estimation, multivariate Rubin PV pooling, and PSU multiplier bootstrap
simultaneous inference.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import clone


def fit_with_optional_weight(estimator: Any, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Any:
    """Fit a scikit-learn estimator or Pipeline, routing ``sample_weight`` safely."""
    est = clone(estimator)
    if hasattr(est, "steps") and len(est.steps) > 0:
        last_name = est.steps[-1][0]
        try:
            est.fit(X, y, **{f"{last_name}__sample_weight": w})
            return est
        except (TypeError, ValueError):
            pass
    try:
        est.fit(X, y, sample_weight=w)
        return est
    except (TypeError, ValueError):
        pass
    est.fit(X, y)
    return est


def predict_proba_clipped(estimator: Any, X: np.ndarray, trim: float = 0.01) -> np.ndarray:
    """Predict binary or multi-class probabilities clipped to ``[trim, 1 - trim]``."""
    if hasattr(estimator, "predict_proba"):
        probs = np.asarray(estimator.predict_proba(X), dtype=np.float64)
        if probs.ndim == 2 and probs.shape[1] == 2:
            return np.clip(probs[:, 1], trim, 1.0 - trim)
        if probs.ndim == 2 and probs.shape[1] > 2:
            clipped = np.clip(probs, trim, 1.0 - trim)
            return clipped / np.sum(clipped, axis=1, keepdims=True)
        return np.clip(probs.ravel(), trim, 1.0 - trim)
    pred = np.asarray(estimator.predict(X), dtype=np.float64).ravel()
    return np.clip(pred, trim, 1.0 - trim)


@dataclass
class ScoreOutput:
    """Evaluated linear Neyman-orthogonal score components on a sample."""

    psi_a: np.ndarray  # shape (n_obs, q, q)
    psi_b: np.ndarray  # shape (n_obs, q)
    param_names: List[str]
    model_type: str
    residual_y: np.ndarray
    residual_d: np.ndarray
    riesz_values: np.ndarray
    residual_z: Optional[np.ndarray] = None
    orthogonal_signal: Optional[np.ndarray] = None
    meta: Optional[Dict[str, Any]] = None


class OrthogonalScore(ABC):
    """Abstract base protocol for pluggable linear Neyman-orthogonal scores.

    Subclasses implement :meth:`cross_fit_nuisances` and :meth:`evaluate`
    to define any linear orthogonal score ``psi_a(W) theta + psi_b(W) = 0``.
    """

    model_type: str = "CUSTOM"

    @abstractmethod
    def cross_fit_nuisances(
        self,
        data: Dict[str, np.ndarray],
        weights: np.ndarray,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """Fit nuisance models out-of-fold and return prediction arrays."""

    @abstractmethod
    def evaluate(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> ScoreOutput:
        """Evaluate ``psi_a`` and ``psi_b`` from data and cross-fitted nuisances."""


class PLRScore(OrthogonalScore):
    """Partially linear regression orthogonal score supporting scalar or vector ``D``."""

    def __init__(
        self,
        ml_l: Any,
        ml_m: Any,
        param_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.ml_l = ml_l
        self.ml_m = ml_m
        self._param_names = None if param_names is None else list(param_names)
        self.model_type = "PLR"

    def cross_fit_nuisances(
        self,
        data: Dict[str, np.ndarray],
        weights: np.ndarray,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """Cross-fit outcome ``l_hat`` and treatment ``m_hat`` nuisance regressors."""
        Y = data["Y"]
        D = data["D"]
        X = data["X"]
        n = Y.size
        D2 = D[:, None] if D.ndim == 1 else D
        q = D2.shape[1]

        l_hat = np.empty(n, dtype=np.float64)
        m_hat = np.empty((n, q), dtype=np.float64)
        for train_idx, test_idx in splits:
            w_tr = weights[train_idx]
            X_tr, X_te = X[train_idx], X[test_idx]
            mod_l = fit_with_optional_weight(self.ml_l, X_tr, Y[train_idx], w_tr)
            l_hat[test_idx] = np.asarray(mod_l.predict(X_te), dtype=np.float64).ravel()
            for j in range(q):
                mod_m = fit_with_optional_weight(self.ml_m, X_tr, D2[train_idx, j], w_tr)
                m_hat[test_idx, j] = np.asarray(mod_m.predict(X_te), dtype=np.float64).ravel()
        return {"l_hat": l_hat, "m_hat": m_hat}

    def evaluate(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> ScoreOutput:
        """Evaluate Robinson partially linear orthogonal score components."""
        Y = data["Y"]
        D = data["D"]
        D2 = D[:, None] if D.ndim == 1 else D
        n, q = D2.shape

        y_tilde = Y - nuisances["l_hat"]
        d_tilde = D2 - nuisances["m_hat"]  # (n, q)

        psi_a = -np.einsum("ni,nj->nij", d_tilde, d_tilde)  # (n, q, q)
        psi_b = d_tilde * y_tilde[:, None]  # (n, q)

        # Riesz representer for first coordinate (scalar compatibility).
        w_norm = weights / np.sum(weights)
        denom0 = float(np.dot(w_norm, d_tilde[:, 0] ** 2))
        riesz = d_tilde[:, 0] / max(denom0, 1e-15)

        names = self._param_names or (["D"] if q == 1 else [f"D_{j+1}" for j in range(q)])
        return ScoreOutput(
            psi_a=psi_a,
            psi_b=psi_b,
            param_names=list(names),
            model_type="PLR" if q == 1 else f"PLR({q})",
            residual_y=y_tilde,
            residual_d=d_tilde[:, 0] if q == 1 else d_tilde,
            riesz_values=riesz,
            orthogonal_signal=None,
            meta={"y_tilde": y_tilde, "d_tilde": d_tilde},
        )


class PLIVScore(OrthogonalScore):
    """Partially linear instrumental variables orthogonal score (scalar or vector ``D, Z``)."""

    def __init__(
        self,
        ml_l: Any,
        ml_m: Any,
        ml_r: Any,
        param_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.ml_l = ml_l
        self.ml_m = ml_m
        self.ml_r = ml_r
        self._param_names = None if param_names is None else list(param_names)
        self.model_type = "PLIV"

    def cross_fit_nuisances(
        self,
        data: Dict[str, np.ndarray],
        weights: np.ndarray,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """Cross-fit PLIV outcome, treatment, and instrument nuisance regressors."""
        Y = data["Y"]
        D = data["D"]
        Z = data["Z"]
        X = data["X"]
        n = Y.size
        D2 = D[:, None] if D.ndim == 1 else D
        Z2 = Z[:, None] if Z.ndim == 1 else Z
        if D2.shape != Z2.shape:
            raise ValueError("PLIV requires D and Z to have identical shape (n,) or (n, q).")
        q = D2.shape[1]

        l_hat = np.empty(n, dtype=np.float64)
        m_hat = np.empty((n, q), dtype=np.float64)
        r_hat = np.empty((n, q), dtype=np.float64)
        for train_idx, test_idx in splits:
            w_tr = weights[train_idx]
            X_tr, X_te = X[train_idx], X[test_idx]
            mod_l = fit_with_optional_weight(self.ml_l, X_tr, Y[train_idx], w_tr)
            l_hat[test_idx] = np.asarray(mod_l.predict(X_te), dtype=np.float64).ravel()
            for j in range(q):
                mod_m = fit_with_optional_weight(self.ml_m, X_tr, D2[train_idx, j], w_tr)
                m_hat[test_idx, j] = np.asarray(mod_m.predict(X_te), dtype=np.float64).ravel()
                mod_r = fit_with_optional_weight(self.ml_r, X_tr, Z2[train_idx, j], w_tr)
                r_hat[test_idx, j] = np.asarray(mod_r.predict(X_te), dtype=np.float64).ravel()
        return {"l_hat": l_hat, "m_hat": m_hat, "r_hat": r_hat}

    def evaluate(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> ScoreOutput:
        """Evaluate partially linear IV orthogonal score components."""
        Y = data["Y"]
        D = data["D"]
        Z = data["Z"]
        D2 = D[:, None] if D.ndim == 1 else D
        Z2 = Z[:, None] if Z.ndim == 1 else Z
        n, q = D2.shape

        y_tilde = Y - nuisances["l_hat"]
        d_tilde = D2 - nuisances["m_hat"]
        z_tilde = Z2 - nuisances["r_hat"]

        psi_a = -np.einsum("ni,nj->nij", z_tilde, d_tilde)
        psi_b = z_tilde * y_tilde[:, None]

        w_norm = weights / np.sum(weights)
        denom0 = float(np.dot(w_norm, z_tilde[:, 0] * d_tilde[:, 0]))
        riesz = z_tilde[:, 0] / (denom0 if abs(denom0) > 1e-15 else 1e-15)

        names = self._param_names or (["D"] if q == 1 else [f"D_{j+1}" for j in range(q)])
        return ScoreOutput(
            psi_a=psi_a,
            psi_b=psi_b,
            param_names=list(names),
            model_type="PLIV" if q == 1 else f"PLIV({q})",
            residual_y=y_tilde,
            residual_d=d_tilde[:, 0] if q == 1 else d_tilde,
            residual_z=z_tilde[:, 0] if q == 1 else z_tilde,
            riesz_values=riesz,
            meta={"y_tilde": y_tilde, "d_tilde": d_tilde, "z_tilde": z_tilde},
        )


class IRMScore(OrthogonalScore):
    """Interactive regression model AIPW score for binary or multi-valued treatments.

    Supports:
    - ``target="ATE"``: binary population average treatment effect.
    - ``target="ATTE"``: binary average treatment effect on the treated.
    - ``target="multi_ATE"``: categorical multi-valued treatment contrasting every
      non-baseline level ``d_k`` against ``baseline`` simultaneously.
    """

    def __init__(
        self,
        ml_g: Any,
        ml_m: Any,
        target: str = "ATE",
        trim: float = 0.01,
        baseline: Optional[Any] = None,
        level_names: Optional[Dict[Any, str]] = None,
    ) -> None:
        t = target.upper()
        if t == "MULTI_ATE":
            self.target = "MULTI_ATE"
        elif t in {"ATE", "ATTE"}:
            self.target = t
        else:
            raise ValueError("target must be 'ATE', 'ATTE', or 'multi_ATE'.")
        if not (0.0 < trim < 0.5):
            raise ValueError("trim must lie in (0, 0.5).")
        self.ml_g = ml_g
        self.ml_m = ml_m
        self.trim = float(trim)
        self.baseline = baseline
        self.level_names = level_names or {}
        self.model_type = f"IRM-{self.target}"

    def cross_fit_nuisances(
        self,
        data: Dict[str, np.ndarray],
        weights: np.ndarray,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """Cross-fit outcome regressions and propensity classifier for binary or multi-valued IRM."""
        Y = data["Y"]
        D = data["D"]
        X = data["X"]
        n = Y.size

        if self.target in {"ATE", "ATTE"}:
            d_bin = np.asarray(D, dtype=np.float64).ravel()
            uniq = np.unique(d_bin)
            if not np.all(np.isin(uniq, [0.0, 1.0])) or uniq.size < 2:
                raise ValueError("IRM requires binary treatment D with both 0 and 1 values.")
            g0_hat = np.empty(n, dtype=np.float64)
            g1_hat = np.empty(n, dtype=np.float64)
            m_hat = np.empty(n, dtype=np.float64)
            for train_idx, test_idx in splits:
                X_tr, X_te = X[train_idx], X[test_idx]
                Y_tr, D_tr, w_tr = Y[train_idx], d_bin[train_idx], weights[train_idx]
                idx0 = D_tr == 0.0
                idx1 = D_tr == 1.0
                if not np.any(idx0) or not np.any(idx1):
                    raise ValueError("Each training fold must contain both D=0 and D=1 units.")
                mod_g0 = fit_with_optional_weight(self.ml_g, X_tr[idx0], Y_tr[idx0], w_tr[idx0])
                g0_hat[test_idx] = np.asarray(mod_g0.predict(X_te), dtype=np.float64).ravel()
                if self.target == "ATE":
                    mod_g1 = fit_with_optional_weight(self.ml_g, X_tr[idx1], Y_tr[idx1], w_tr[idx1])
                    g1_hat[test_idx] = np.asarray(mod_g1.predict(X_te), dtype=np.float64).ravel()
                else:
                    g1_hat[test_idx] = 0.0
                mod_m = fit_with_optional_weight(self.ml_m, X_tr, D_tr.astype(np.int64), w_tr)
                m_hat[test_idx] = predict_proba_clipped(mod_m, X_te, trim=self.trim)
            return {"g0_hat": g0_hat, "g1_hat": g1_hat, "m_hat": m_hat}

        # Multi-valued treatment IRM.
        levels = np.unique(D)
        if levels.size < 2:
            raise ValueError("Multi-valued IRM requires at least 2 distinct treatment levels.")
        base = levels[0] if self.baseline is None else self.baseline
        if base not in levels:
            raise ValueError(f"baseline={base!r} not found in treatment levels {levels.tolist()}.")
        ordered_levels = [base] + [lv for lv in levels if lv != base]
        k_levels = len(ordered_levels)
        d_codes = np.empty(n, dtype=np.int64)
        for idx_l, lv in enumerate(ordered_levels):
            d_codes[D == lv] = idx_l

        g_hat = np.empty((n, k_levels), dtype=np.float64)
        e_hat = np.empty((n, k_levels), dtype=np.float64)
        for train_idx, test_idx in splits:
            X_tr, X_te = X[train_idx], X[test_idx]
            Y_tr, Dc_tr, w_tr = Y[train_idx], d_codes[train_idx], weights[train_idx]
            for lv_idx in range(k_levels):
                mask_lv = Dc_tr == lv_idx
                if not np.any(mask_lv):
                    raise ValueError(f"Training fold missing treatment level {ordered_levels[lv_idx]!r}.")
                mod_g = fit_with_optional_weight(self.ml_g, X_tr[mask_lv], Y_tr[mask_lv], w_tr[mask_lv])
                g_hat[test_idx, lv_idx] = np.asarray(mod_g.predict(X_te), dtype=np.float64).ravel()
            mod_m = fit_with_optional_weight(self.ml_m, X_tr, Dc_tr, w_tr)
            if hasattr(mod_m, "predict_proba"):
                probs = np.asarray(mod_m.predict_proba(X_te), dtype=np.float64)
                classes = list(mod_m.classes_)
                aligned = np.full((test_idx.size, k_levels), self.trim, dtype=np.float64)
                for col_i, cls_v in enumerate(classes):
                    aligned[:, int(cls_v)] = probs[:, col_i]
                aligned = np.clip(aligned, self.trim, 1.0 - self.trim)
                e_hat[test_idx] = aligned / np.sum(aligned, axis=1, keepdims=True)
            else:
                raise TypeError("Multi-valued IRM requires a classifier with predict_proba().")

        return {
            "g_hat": g_hat,
            "e_hat": e_hat,
            "d_codes": d_codes,
            "ordered_levels": np.array(ordered_levels, dtype=object),
        }

    def evaluate(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> ScoreOutput:
        """Evaluate binary ATE/ATTE or multi-valued AIPW orthogonal scores."""
        Y = data["Y"]
        D = data["D"]
        n = Y.size
        w_norm = weights / np.sum(weights)

        if self.target == "ATE":
            d_bin = np.asarray(D, dtype=np.float64).ravel()
            g0, g1, m = nuisances["g0_hat"], nuisances["g1_hat"], nuisances["m_hat"]
            gamma = (g1 - g0) + d_bin * (Y - g1) / m - (1.0 - d_bin) * (Y - g0) / (1.0 - m)
            psi_a = -np.ones((n, 1, 1), dtype=np.float64)
            psi_b = gamma[:, None]
            riesz = d_bin / m - (1.0 - d_bin) / (1.0 - m)
            res_y = Y - np.where(d_bin == 1.0, g1, g0)
            return ScoreOutput(
                psi_a=psi_a,
                psi_b=psi_b,
                param_names=["ATE"],
                model_type="IRM-ATE",
                residual_y=res_y,
                residual_d=d_bin,
                riesz_values=riesz,
                orthogonal_signal=gamma,
                meta={"m_hat": m, "g0_hat": g0, "g1_hat": g1},
            )

        if self.target == "ATTE":
            d_bin = np.asarray(D, dtype=np.float64).ravel()
            g0, m = nuisances["g0_hat"], nuisances["m_hat"]
            # Linear score: psi(W; theta) = -D * theta + [D(Y - g0) - (1-D) * m/(1-m) * (Y - g0)].
            # Exact for both full-sample, subpopulation domains, Taylor, and replicate weights.
            psi_b_vec = d_bin * (Y - g0) - (1.0 - d_bin) * (m / (1.0 - m)) * (Y - g0)
            psi_a = -d_bin[:, None, None]
            psi_b = psi_b_vec[:, None]
            p1 = max(float(np.dot(w_norm, d_bin)), 1e-15)
            riesz = (d_bin - (1.0 - d_bin) * (m / (1.0 - m))) / p1
            res_y = Y - g0
            return ScoreOutput(
                psi_a=psi_a,
                psi_b=psi_b,
                param_names=["ATTE"],
                model_type="IRM-ATTE",
                residual_y=res_y,
                residual_d=d_bin,
                riesz_values=riesz,
                orthogonal_signal=psi_b_vec / p1,
                meta={"m_hat": m, "g0_hat": g0, "p1_hat": p1},
            )

        # Multi-valued IRM: contrasts vs baseline (index 0).
        g_hat = nuisances["g_hat"]  # (n, K)
        e_hat = nuisances["e_hat"]  # (n, K)
        d_codes = nuisances["d_codes"]
        ordered_levels = nuisances["ordered_levels"]
        k_levels = len(ordered_levels)
        q = k_levels - 1

        gamma_levels = np.empty((n, k_levels), dtype=np.float64)
        for lv in range(k_levels):
            ind = (d_codes == lv).astype(np.float64)
            gamma_levels[:, lv] = g_hat[:, lv] + ind * (Y - g_hat[:, lv]) / e_hat[:, lv]

        psi_b = gamma_levels[:, 1:] - gamma_levels[:, [0]]  # (n, q)
        psi_a = np.broadcast_to(-np.eye(q, dtype=np.float64)[None, :, :], (n, q, q)).copy()

        base_lbl = self.level_names.get(ordered_levels[0], str(ordered_levels[0]))
        names = [
            f"{self.level_names.get(lv, str(lv))} vs {base_lbl}"
            for lv in ordered_levels[1:]
        ]
        res_y = Y - g_hat[np.arange(n), d_codes]
        riesz0 = (d_codes == 1).astype(np.float64) / e_hat[:, 1] - (
            d_codes == 0
        ).astype(np.float64) / e_hat[:, 0]
        return ScoreOutput(
            psi_a=psi_a,
            psi_b=psi_b,
            param_names=names,
            model_type=f"IRM-multi_ATE({q})",
            residual_y=res_y,
            residual_d=d_codes.astype(np.float64),
            riesz_values=riesz0,
            orthogonal_signal=psi_b,
            meta={"e_hat": e_hat, "g_hat": g_hat, "levels": ordered_levels.tolist()},
        )


class IIVMScore(OrthogonalScore):
    """Interactive instrumental variable model (binary LATE) Neyman-orthogonal score.

    Implements Chernozhukov et al. (2018, Section 5.2) for binary treatment
    ``D in {0, 1}`` and binary instrument ``Z in {0, 1}``::

        psi_a(W) = -(m1(X) - m0(X) + Z(D - m1(X))/r(X) - (1-Z)(D - m0(X))/(1-r(X)))
        psi_b(W) =  (g1(X) - g0(X) + Z(Y - g1(X))/r(X) - (1-Z)(Y - g0(X))/(1-r(X)))

    where ``r(X) = P(Z=1|X)``, ``g_z(X) = E[Y|Z=z, X]``, and
    ``m_z(X) = P(D=1|Z=z, X)``. Supports optional one-sided noncompliance
    (``subgroups={"always_takers": False}`` or ``{"never_takers": False}``).
    """

    def __init__(
        self,
        ml_g: Any,
        ml_m: Any,
        ml_r: Any,
        trim: float = 0.01,
        always_takers: bool = True,
        never_takers: bool = True,
    ) -> None:
        if not (0.0 < trim < 0.5):
            raise ValueError("trim must lie in (0, 0.5).")
        self.ml_g = ml_g
        self.ml_m = ml_m
        self.ml_r = ml_r
        self.trim = float(trim)
        self.always_takers = bool(always_takers)
        self.never_takers = bool(never_takers)
        self.model_type = "IIVM-LATE"

    def cross_fit_nuisances(
        self,
        data: Dict[str, np.ndarray],
        weights: np.ndarray,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """Cross-fit reduced-form outcome, treatment compliance, and instrument propensity."""
        Y = data["Y"]
        D = np.asarray(data["D"], dtype=np.float64).ravel()
        Z = np.asarray(data["Z"], dtype=np.float64).ravel()
        X = data["X"]
        n = Y.size

        if not np.all(np.isin(np.unique(D), [0.0, 1.0])) or np.unique(D).size < 2:
            raise ValueError("IIVM requires binary treatment D in {0, 1} with both values.")
        if not np.all(np.isin(np.unique(Z), [0.0, 1.0])) or np.unique(Z).size < 2:
            raise ValueError("IIVM requires binary instrument Z in {0, 1} with both values.")

        g0_hat = np.empty(n, dtype=np.float64)
        g1_hat = np.empty(n, dtype=np.float64)
        m0_hat = np.zeros(n, dtype=np.float64)
        m1_hat = np.ones(n, dtype=np.float64)
        r_hat = np.empty(n, dtype=np.float64)

        for train_idx, test_idx in splits:
            X_tr, X_te = X[train_idx], X[test_idx]
            Y_tr, D_tr, Z_tr, w_tr = (
                Y[train_idx],
                D[train_idx],
                Z[train_idx],
                weights[train_idx],
            )
            z0 = Z_tr == 0.0
            z1 = Z_tr == 1.0
            if not np.any(z0) or not np.any(z1):
                raise ValueError("Each training fold must contain both Z=0 and Z=1 observations.")

            mod_g0 = fit_with_optional_weight(self.ml_g, X_tr[z0], Y_tr[z0], w_tr[z0])
            mod_g1 = fit_with_optional_weight(self.ml_g, X_tr[z1], Y_tr[z1], w_tr[z1])
            g0_hat[test_idx] = np.asarray(mod_g0.predict(X_te), dtype=np.float64).ravel()
            g1_hat[test_idx] = np.asarray(mod_g1.predict(X_te), dtype=np.float64).ravel()

            if self.always_takers:
                if np.unique(D_tr[z0]).size < 2:
                    m0_hat[test_idx] = float(np.mean(D_tr[z0]))
                else:
                    mod_m0 = fit_with_optional_weight(
                        self.ml_m, X_tr[z0], D_tr[z0].astype(np.int64), w_tr[z0]
                    )
                    m0_hat[test_idx] = predict_proba_clipped(mod_m0, X_te, trim=1e-6)
            if self.never_takers:
                if np.unique(D_tr[z1]).size < 2:
                    m1_hat[test_idx] = float(np.mean(D_tr[z1]))
                else:
                    mod_m1 = fit_with_optional_weight(
                        self.ml_m, X_tr[z1], D_tr[z1].astype(np.int64), w_tr[z1]
                    )
                    m1_hat[test_idx] = predict_proba_clipped(mod_m1, X_te, trim=1e-6)

            mod_r = fit_with_optional_weight(self.ml_r, X_tr, Z_tr.astype(np.int64), w_tr)
            r_hat[test_idx] = predict_proba_clipped(mod_r, X_te, trim=self.trim)

        return {
            "g0_hat": g0_hat,
            "g1_hat": g1_hat,
            "m0_hat": m0_hat,
            "m1_hat": m1_hat,
            "r_hat": r_hat,
        }

    def evaluate(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> ScoreOutput:
        """Evaluate binary interactive IV (LATE) orthogonal score components."""
        Y = data["Y"]
        D = np.asarray(data["D"], dtype=np.float64).ravel()
        Z = np.asarray(data["Z"], dtype=np.float64).ravel()
        g0, g1 = nuisances["g0_hat"], nuisances["g1_hat"]
        m0, m1 = nuisances["m0_hat"], nuisances["m1_hat"]
        r = nuisances["r_hat"]

        gamma_y = (g1 - g0) + Z * (Y - g1) / r - (1.0 - Z) * (Y - g0) / (1.0 - r)
        gamma_d = (m1 - m0) + Z * (D - m1) / r - (1.0 - Z) * (D - m0) / (1.0 - r)

        w_norm = weights / np.sum(weights)
        compliance = float(np.dot(w_norm, gamma_d))
        riesz = (Z / r - (1.0 - Z) / (1.0 - r)) / (compliance if abs(compliance) > 1e-15 else 1e-15)
        res_y = Y - np.where(Z == 1.0, g1, g0)
        return ScoreOutput(
            psi_a=-gamma_d[:, None, None],
            psi_b=gamma_y[:, None],
            param_names=["LATE"],
            model_type="IIVM-LATE",
            residual_y=res_y,
            residual_d=D,
            residual_z=Z,
            riesz_values=riesz,
            orthogonal_signal=gamma_y / (compliance if abs(compliance) > 1e-15 else 1e-15),
            meta={
                "r_hat": r,
                "compliance_rate": compliance,
                "itt_y": float(np.dot(w_norm, gamma_y)),
            },
        )


def _predict_outcome_any(estimator: Any, X: np.ndarray, binary_outcome: bool) -> np.ndarray:
    """Predict conditional outcome mean using ``predict_proba`` for binary classifiers."""
    if binary_outcome and hasattr(estimator, "predict_proba"):
        return predict_proba_clipped(estimator, X, trim=1e-6)
    return np.asarray(estimator.predict(X), dtype=np.float64).ravel()


class NonlinearOrthogonalScore(ABC):
    """Abstract base protocol for smooth nonlinear Neyman-orthogonal Z-estimation scores.

    Subclasses define a smooth vector moment equation::

        E_w[ I_D * psi(W_i; theta_0, eta_0) ] = 0,   theta_0 in R^q

    by implementing :meth:`cross_fit_nuisances`, :meth:`initial_guess`, and
    :meth:`score`. The Jacobian :meth:`jacobian` defaults to central finite
    differences and may be overridden for exact analytical derivatives.
    """

    model_type: str = "CUSTOM-NONLINEAR"

    @abstractmethod
    def cross_fit_nuisances(
        self,
        data: Dict[str, np.ndarray],
        weights: np.ndarray,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """Fit nuisance models out-of-fold and return prediction arrays."""

    @abstractmethod
    def initial_guess(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
        subpop_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return a 1-D starting parameter vector ``theta_init`` of length ``q``."""

    @abstractmethod
    def score(
        self,
        theta: np.ndarray,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> np.ndarray:
        """Evaluate per-observation score matrix ``psi(W_i; theta, eta)`` of shape ``(n, q)``."""

    def jacobian(
        self,
        theta: np.ndarray,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
        eps: float = 1e-6,
    ) -> np.ndarray:
        """Evaluate per-observation Jacobian ``d psi / d theta`` of shape ``(n, q, q)``.

        Defaults to second-order central finite differences; subclasses may
        override with exact analytical derivatives.
        """
        th = np.asarray(theta, dtype=np.float64).ravel()
        q = th.size
        base = np.asarray(self.score(th, data, nuisances, weights), dtype=np.float64)
        n = base.shape[0]
        jac = np.empty((n, q, q), dtype=np.float64)
        for j in range(q):
            step = eps * max(abs(float(th[j])), 1.0)
            th_p = th.copy()
            th_m = th.copy()
            th_p[j] += step
            th_m[j] -= step
            s_p = np.asarray(self.score(th_p, data, nuisances, weights), dtype=np.float64)
            s_m = np.asarray(self.score(th_m, data, nuisances, weights), dtype=np.float64)
            if s_p.ndim == 1:
                s_p = s_p[:, None]
                s_m = s_m[:, None]
            jac[:, :, j] = (s_p - s_m) / (2.0 * step)
        return jac

    def get_param_names(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        q: int,
    ) -> List[str]:
        """Return parameter display names of length ``q``."""
        return [f"theta_{j + 1}" for j in range(q)]

    def diagnostics_arrays(
        self,
        theta: np.ndarray,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> Dict[str, Any]:
        """Return optional residual, Riesz, and metadata arrays for diagnostics."""
        n = next(iter(data.values())).shape[0]
        return {
            "residual_y": np.zeros(n, dtype=np.float64),
            "residual_d": np.zeros(n, dtype=np.float64),
            "riesz_values": np.ones(n, dtype=np.float64),
            "meta": {},
        }


def _cross_fit_binary_aipw(
    ml_g: Any,
    ml_m: Any,
    trim: float,
    data: Dict[str, np.ndarray],
    weights: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, np.ndarray]:
    """Cross-fit AIPW potential-outcome pseudo-outcomes ``gamma0`` and ``gamma1``."""
    Y = np.asarray(data["Y"], dtype=np.float64).ravel()
    D = np.asarray(data["D"], dtype=np.float64).ravel()
    X = np.asarray(data["X"], dtype=np.float64)
    n = Y.size
    uniq_d = np.unique(D)
    if not np.all(np.isin(uniq_d, [0.0, 1.0])) or uniq_d.size < 2:
        raise ValueError("Binary treatment D must contain both 0 and 1 values.")
    uniq_y = np.unique(Y)
    is_bin_y = bool(np.all(np.isin(uniq_y, [0.0, 1.0])) and uniq_y.size == 2)

    g0_hat = np.empty(n, dtype=np.float64)
    g1_hat = np.empty(n, dtype=np.float64)
    m_hat = np.empty(n, dtype=np.float64)
    for train_idx, test_idx in splits:
        X_tr, X_te = X[train_idx], X[test_idx]
        Y_tr, D_tr, w_tr = Y[train_idx], D[train_idx], weights[train_idx]
        idx0 = D_tr == 0.0
        idx1 = D_tr == 1.0
        if not np.any(idx0) or not np.any(idx1):
            raise ValueError("Each training fold must contain both D=0 and D=1 observations.")
        y_fit0 = Y_tr[idx0].astype(np.int64) if (is_bin_y and hasattr(ml_g, "predict_proba")) else Y_tr[idx0]
        y_fit1 = Y_tr[idx1].astype(np.int64) if (is_bin_y and hasattr(ml_g, "predict_proba")) else Y_tr[idx1]
        mod_g0 = fit_with_optional_weight(ml_g, X_tr[idx0], y_fit0, w_tr[idx0])
        mod_g1 = fit_with_optional_weight(ml_g, X_tr[idx1], y_fit1, w_tr[idx1])
        g0_hat[test_idx] = _predict_outcome_any(mod_g0, X_te, is_bin_y)
        g1_hat[test_idx] = _predict_outcome_any(mod_g1, X_te, is_bin_y)
        mod_m = fit_with_optional_weight(ml_m, X_tr, D_tr.astype(np.int64), w_tr)
        m_hat[test_idx] = predict_proba_clipped(mod_m, X_te, trim=trim)

    gamma1 = g1_hat + D * (Y - g1_hat) / m_hat
    gamma0 = g0_hat + (1.0 - D) * (Y - g0_hat) / (1.0 - m_hat)
    return {
        "g0_hat": g0_hat,
        "g1_hat": g1_hat,
        "m_hat": m_hat,
        "gamma0": gamma0,
        "gamma1": gamma1,
    }


class LogRiskRatioScore(NonlinearOrthogonalScore):
    """Nonlinear Neyman-orthogonal score for the Causal Log-Risk Ratio.

    Targets ``theta_0 = log(E[Y(1)] / E[Y(0)])`` for positive or binary outcomes
    ``Y`` and binary treatment ``D in {0, 1}`` via the exact smooth score::

        psi(W_i; theta, eta) = Gamma_i^(1) - exp(theta) * Gamma_i^(0) = 0

    where ``Gamma_i^(d)`` are cross-fitted AIPW potential-outcome pseudo-outcomes.
    """

    def __init__(self, ml_g: Any, ml_m: Any, trim: float = 0.02) -> None:
        if not (0.0 < trim < 0.5):
            raise ValueError("trim must lie in (0, 0.5).")
        self.ml_g = ml_g
        self.ml_m = ml_m
        self.trim = float(trim)
        self.model_type = "NL-LogRR"

    def cross_fit_nuisances(
        self,
        data: Dict[str, np.ndarray],
        weights: np.ndarray,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """Cross-fit outcome regressions and propensity scores for AIPW pseudo-outcomes."""
        return _cross_fit_binary_aipw(self.ml_g, self.ml_m, self.trim, data, weights, splits)

    def initial_guess(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
        subpop_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute exact closed-form log-ratio warm start."""
        w = weights if subpop_mask is None else weights * subpop_mask.astype(np.float64)
        w_sum = max(float(np.sum(w)), 1e-15)
        mu1 = float(np.dot(w, nuisances["gamma1"]) / w_sum)
        mu0 = float(np.dot(w, nuisances["gamma0"]) / w_sum)
        if mu1 <= 0.0 or mu0 <= 0.0:
            raise ValueError(
                f"LogRiskRatioScore requires positive potential outcome means (got mu1={mu1:.4g}, mu0={mu0:.4g})."
            )
        return np.array([np.log(mu1 / mu0)], dtype=np.float64)

    def score(
        self,
        theta: np.ndarray,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> np.ndarray:
        """Evaluate ``Gamma^(1) - exp(theta) * Gamma^(0)``."""
        th = float(np.asarray(theta, dtype=np.float64).ravel()[0])
        val = nuisances["gamma1"] - np.exp(np.clip(th, -30.0, 30.0)) * nuisances["gamma0"]
        return val[:, None]

    def jacobian(
        self,
        theta: np.ndarray,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
        eps: float = 1e-6,
    ) -> np.ndarray:
        """Evaluate analytical derivative ``-exp(theta) * Gamma^(0)``."""
        th = float(np.asarray(theta, dtype=np.float64).ravel()[0])
        der = -np.exp(np.clip(th, -30.0, 30.0)) * nuisances["gamma0"]
        return der[:, None, None]

    def get_param_names(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        q: int,
    ) -> List[str]:
        """Return parameter name ``['log_RR']``."""
        return ["log_RR"]

    def diagnostics_arrays(
        self,
        theta: np.ndarray,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> Dict[str, Any]:
        """Return residuals, Riesz representer, and risk-ratio metadata."""
        Y = np.asarray(data["Y"], dtype=np.float64).ravel()
        D = np.asarray(data["D"], dtype=np.float64).ravel()
        g0, g1, m = nuisances["g0_hat"], nuisances["g1_hat"], nuisances["m_hat"]
        th0 = float(np.asarray(theta, dtype=np.float64).ravel()[0])
        w_n = weights / float(np.sum(weights))
        mu1 = float(np.dot(w_n, nuisances["gamma1"]))
        mu0 = float(np.dot(w_n, nuisances["gamma0"]))
        return {
            "residual_y": Y - np.where(D == 1.0, g1, g0),
            "residual_d": D,
            "riesz_values": D / (m * max(mu1, 1e-12)) - (1.0 - D) / ((1.0 - m) * max(mu0, 1e-12)),
            "meta": {
                "risk_ratio": float(np.exp(th0)),
                "mu1_hat": mu1,
                "mu0_hat": mu0,
                "m_hat": m,
            },
        }


class LogOddsRatioScore(NonlinearOrthogonalScore):
    """Nonlinear 2-D Neyman-orthogonal score for the Causal Log-Odds Ratio.

    Targets ``theta = (log_OR, logit_mu0)`` for binary outcomes ``Y in {0, 1}``
    and binary treatment ``D in {0, 1}`` via the joint smooth Z-system::

        psi_1(W_i; theta) = Gamma_i^(1) - expit(alpha + log_OR) = 0
        psi_2(W_i; theta) = Gamma_i^(0) - expit(alpha) = 0
    """

    def __init__(self, ml_g: Any, ml_m: Any, trim: float = 0.02) -> None:
        if not (0.0 < trim < 0.5):
            raise ValueError("trim must lie in (0, 0.5).")
        self.ml_g = ml_g
        self.ml_m = ml_m
        self.trim = float(trim)
        self.model_type = "NL-LogOR"

    @staticmethod
    def _expit(z: float) -> float:
        zc = float(np.clip(z, -30.0, 30.0))
        return float(1.0 / (1.0 + np.exp(-zc)))

    def cross_fit_nuisances(
        self,
        data: Dict[str, np.ndarray],
        weights: np.ndarray,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """Cross-fit binary outcome probabilities and propensity scores."""
        return _cross_fit_binary_aipw(self.ml_g, self.ml_m, self.trim, data, weights, splits)

    def initial_guess(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
        subpop_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute exact closed-form logit warm start for ``(log_OR, logit_mu0)``."""
        w = weights if subpop_mask is None else weights * subpop_mask.astype(np.float64)
        w_sum = max(float(np.sum(w)), 1e-15)
        mu1 = float(np.dot(w, nuisances["gamma1"]) / w_sum)
        mu0 = float(np.dot(w, nuisances["gamma0"]) / w_sum)
        if not (0.0 < mu1 < 1.0 and 0.0 < mu0 < 1.0):
            raise ValueError(
                f"LogOddsRatioScore requires potential outcome probabilities in (0, 1) (got mu1={mu1:.4g}, mu0={mu0:.4g})."
            )
        a0 = float(np.log(mu0 / (1.0 - mu0)))
        a1 = float(np.log(mu1 / (1.0 - mu1)))
        return np.array([a1 - a0, a0], dtype=np.float64)

    def score(
        self,
        theta: np.ndarray,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> np.ndarray:
        """Evaluate joint 2-D score ``(Gamma^(1) - p1, Gamma^(0) - p0)``."""
        th = np.asarray(theta, dtype=np.float64).ravel()
        p1 = self._expit(th[1] + th[0])
        p0 = self._expit(th[1])
        return np.column_stack([nuisances["gamma1"] - p1, nuisances["gamma0"] - p0])

    def jacobian(
        self,
        theta: np.ndarray,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
        eps: float = 1e-6,
    ) -> np.ndarray:
        """Evaluate exact analytical 2x2 Jacobian of the logistic AIPW system."""
        th = np.asarray(theta, dtype=np.float64).ravel()
        p1 = self._expit(th[1] + th[0])
        p0 = self._expit(th[1])
        v1 = -p1 * (1.0 - p1)
        v0 = -p0 * (1.0 - p0)
        n = nuisances["gamma1"].size
        jac = np.empty((n, 2, 2), dtype=np.float64)
        jac[:, 0, 0] = v1
        jac[:, 0, 1] = v1
        jac[:, 1, 0] = 0.0
        jac[:, 1, 1] = v0
        return jac

    def get_param_names(
        self,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        q: int,
    ) -> List[str]:
        """Return parameter names ``['log_OR', 'logit_mu0']``."""
        return ["log_OR", "logit_mu0"]

    def diagnostics_arrays(
        self,
        theta: np.ndarray,
        data: Dict[str, np.ndarray],
        nuisances: Dict[str, np.ndarray],
        weights: np.ndarray,
    ) -> Dict[str, Any]:
        """Return residuals, Riesz representer, and odds-ratio metadata."""
        Y = np.asarray(data["Y"], dtype=np.float64).ravel()
        D = np.asarray(data["D"], dtype=np.float64).ravel()
        g0, g1, m = nuisances["g0_hat"], nuisances["g1_hat"], nuisances["m_hat"]
        th = np.asarray(theta, dtype=np.float64).ravel()
        p1 = self._expit(th[1] + th[0])
        p0 = self._expit(th[1])
        return {
            "residual_y": Y - np.where(D == 1.0, g1, g0),
            "residual_d": D,
            "riesz_values": D / (m * max(p1 * (1.0 - p1), 1e-12))
            - (1.0 - D) / ((1.0 - m) * max(p0 * (1.0 - p0), 1e-12)),
            "meta": {
                "odds_ratio": float(np.exp(th[0])),
                "mu1_hat": p1,
                "mu0_hat": p0,
                "m_hat": m,
            },
        }
