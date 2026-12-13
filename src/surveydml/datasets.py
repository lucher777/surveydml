"""Built-in complex-survey synthetic data generators with exact ground truth."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy.linalg import hadamard

from .design import SurveyDesign


def _make_fay_brr_weights(
    weights: np.ndarray,
    strata: np.ndarray,
    clusters: np.ndarray,
    fay_rho: float = 0.5,
) -> np.ndarray:
    """Construct balanced Fay-BRR replicate weights via a Hadamard matrix."""
    uniq_st = np.unique(strata)
    h_count = uniq_st.size
    # Smallest power of 2 strictly > h_count so we drop the all-ones row 0.
    r_size = 4
    while r_size <= h_count:
        r_size *= 2
    H_mat = hadamard(r_size)[1 : h_count + 1, :]
    n_obs = weights.size
    w_reps = np.empty((n_obs, r_size), dtype=np.float64)

    # Split PSUs within each stratum into two balanced half-samples.
    half_ind = np.zeros(n_obs, dtype=np.int64)
    st_code = np.searchsorted(uniq_st, strata)
    for h_idx, st_id in enumerate(uniq_st):
        in_h = strata == st_id
        psus_h = np.unique(clusters[in_h])
        half_cut = max(1, psus_h.size // 2)
        second_half = set(psus_h[half_cut:].tolist())
        mask_2 = in_h & np.isin(clusters, list(second_half))
        half_ind[mask_2] = 1

    for r in range(r_size):
        signs = H_mat[st_code, r]
        factor = np.where(
            half_ind == 0,
            np.where(signs > 0, 1.0 + (1.0 - fay_rho), fay_rho),
            np.where(signs > 0, fay_rho, 1.0 + (1.0 - fay_rho)),
        )
        w_reps[:, r] = weights * factor
    return w_reps


def _make_sdr_weights(
    weights: np.ndarray,
    clusters: np.ndarray,
    n_replicates: int = 32,
    seed: int = 42,
) -> np.ndarray:
    """Construct US-Census-style Successive Difference Replication (SDR) weights."""
    r_size = 4
    while r_size < int(n_replicates):
        r_size *= 2
    H_mat = hadamard(r_size)
    uniq_psu, psu_codes = np.unique(clusters, return_inverse=True)
    g_count = uniq_psu.size
    rng = np.random.default_rng(seed)
    perm = rng.permutation(g_count)
    inv_perm = np.argsort(perm)
    ordered_codes = inv_perm[psu_codes]

    # Adjacent Hadamard row differences scaled by 2^{-3/2} so Var = (4/R) sum (d_r)^2.
    row_a = H_mat[ordered_codes % r_size, :]
    row_b = H_mat[(ordered_codes + 1) % r_size, :]
    factors = 1.0 + (row_a - row_b) / (2.0 * np.sqrt(2.0))
    return weights[:, None] * np.maximum(factors, 0.0)


def simulate_complex_survey(
    n_strata: int = 12,
    clusters_per_stratum: int = 4,
    obs_per_cluster: int = 20,
    n_features: int = 6,
    theta_true: float = 1.5,
    treatment_type: str = "continuous",
    icc: float = 0.20,
    informative_strength: float = 0.4,
    n_pvs: int = 1,
    pv_noise_sd: float = 0.5,
    fay_rho: float = 0.5,
    replicate_method: str = "fay",
    include_iv: bool = False,
    include_heterogeneity: bool = False,
    fpc_multiplier: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a stratified multistage complex survey with exact causal ground truth.

    Supports continuous PLR, binary IRM (ATE/ATTE), categorical multi-valued IRM
    (``treatment_type="multivalued"``), binary interactive IV (``treatment_type="iivm"``),
    endogenous continuous IV (``include_iv=True``), known subgroup/linear CATE
    heterogeneity (``include_heterogeneity=True``), Fay-BRR / SDR / Rao-Wu bootstrap
    replicate weights, finite population corrections, and multiple plausible values.

    Args:
        n_strata: Number of explicit strata ``H``.
        clusters_per_stratum: Sampled PSUs per stratum ``g_h >= 2``.
        obs_per_cluster: Sampled units per PSU.
        n_features: Number of observed covariates ``p >= 3``.
        theta_true: Structural treatment effect (for continuous/binary/IIVM).
        treatment_type: ``"continuous"``, ``"binary"``, ``"multivalued"``, or ``"iivm"``.
        icc: Intraclass correlation of outcome errors in ``[0, 0.9)``.
        n_pvs: Number of plausible values ``M >= 1``.
        fay_rho: Fay factor when ``replicate_method="fay"``.
        replicate_method: ``"fay"``, ``"sdr"``, ``"bootstrap"``, or ``"taylor"``.
        include_iv: If ``True``, also returns an endogenous continuous treatment
            ``D_iv``, exogenous instrument ``Z_iv``, and ``Y_iv`` / ``Y_iv_pvs``.
        include_heterogeneity: If ``True``, introduces subgroup CATE variation
            across a 4-level group variable ``groups`` and continuous modifier
            ``X[:, 0]`` with known ground truth ``gate_true`` and ``blp_true``.
        fpc_multiplier: Optional multiplier ``>= 2`` setting population stratum
            PSU counts ``N_h = fpc_multiplier * clusters_per_stratum``.
        seed: Deterministic RNG seed.

    Returns:
        Dictionary containing ``Y``, ``D``, ``X``, ``design``, ``theta_true``,
        ``subpop`` (balanced domain mask), and optional ``Y_pvs``, ``Z``,
        ``groups``, ``gate_true``, ``blp_true``, and ``D_iv``/``Z_iv``/``Y_iv``.
    """
    if int(n_strata) < 2:
        raise ValueError("n_strata must be at least 2.")
    if int(clusters_per_stratum) < 2 or int(clusters_per_stratum) % 2 != 0:
        raise ValueError("clusters_per_stratum must be an even integer >= 2.")
    if not (0.0 <= float(icc) < 0.9):
        raise ValueError("icc must lie in [0, 0.9).")
    rng = np.random.default_rng(seed)
    n_psu = int(n_strata) * int(clusters_per_stratum)
    n_obs = n_psu * int(obs_per_cluster)
    p = max(int(n_features), 3)

    strata = np.repeat(np.arange(n_strata, dtype=np.int64), clusters_per_stratum * obs_per_cluster)
    clusters = np.repeat(np.arange(n_psu, dtype=np.int64), obs_per_cluster)

    # Stratum + cluster + unit covariates.
    st_shift = rng.normal(0.0, 0.4, size=n_strata)[strata]
    psu_shift = rng.normal(0.0, 0.35, size=n_psu)[clusters]
    X = rng.normal(0.0, 1.0, size=(n_obs, p))
    X[:, 0] += 0.5 * st_shift + 0.3 * psu_shift
    X[:, 1] += 0.3 * st_shift

    # Informative unequal sampling weights.
    inf_s = float(informative_strength)
    log_w = 0.25 * st_shift + inf_s * (0.45 * X[:, 0] + 0.25 * X[:, 1]) + rng.normal(0.0, 0.25, size=n_obs)
    weights = np.exp(log_w)
    weights = weights / np.mean(weights)

    # Confounding surface g0(X) with smooth linear and mild nonlinear terms.
    g0 = 0.7 * X[:, 0] + 0.5 * X[:, 1] + 0.25 * np.sin(X[:, 0]) + 0.2 * X[:, 2]

    # Clustered error structure with target ICC.
    icc_c = float(np.clip(icc, 0.0, 0.89))
    u_psu = rng.normal(0.0, np.sqrt(icc_c), size=n_psu)[clusters]
    e_unit = rng.normal(0.0, np.sqrt(1.0 - icc_c), size=n_obs)
    eps_y = u_psu + e_unit

    # Subgroup / modifier structure for GATE, BLP, and Domain estimation.
    groups = np.digitize(X[:, 0], bins=np.quantile(X[:, 0], [0.25, 0.5, 0.75]))
    subpop = X[:, 1] > 0.0

    # Individual treatment effect (constant or heterogeneous).
    if include_heterogeneity:
        # True CATE(X) = theta_true + 0.6 * X_0
        tau_i = float(theta_true) + 0.6 * X[:, 0]
        gate_true = np.array(
            [
                float(np.average(tau_i[groups == g], weights=weights[groups == g]))
                for g in range(4)
            ],
            dtype=np.float64,
        )
        blp_true = np.array([float(theta_true), 0.6], dtype=np.float64)
    else:
        tau_i = np.full(n_obs, float(theta_true), dtype=np.float64)
        gate_true = np.full(4, float(theta_true), dtype=np.float64)
        blp_true = np.array([float(theta_true), 0.0], dtype=np.float64)

    tt = treatment_type.lower()
    Z_out: Optional[np.ndarray] = None
    theta_target: Any = float(theta_true)
    if tt == "continuous":
        m0 = 0.6 * X[:, 0] - 0.35 * X[:, 1] + 0.25 * X[:, 2]
        D = m0 + 0.3 * rng.normal(0.0, 1.0, size=n_psu)[clusters] + rng.normal(0.0, 0.8, size=n_obs)
        Y = tau_i * D + g0 + eps_y
    elif tt == "binary":
        logits = 0.6 * X[:, 0] - 0.5 * X[:, 1] + 0.3 * X[:, 2]
        prop = 1.0 / (1.0 + np.exp(-logits))
        D = rng.binomial(1, np.clip(prop, 0.1, 0.9)).astype(np.float64)
        Y = tau_i * D + g0 + eps_y
    elif tt == "multivalued":
        # 3-level treatment {0, 1, 2} with true effects [theta_true, 2 * theta_true] vs 0.
        l1 = 0.5 * X[:, 0] - 0.3 * X[:, 1]
        l2 = -0.4 * X[:, 0] + 0.5 * X[:, 2]
        logits = np.column_stack([np.zeros(n_obs), l1, l2])
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        u_draw = rng.random(n_obs)
        cdf = np.cumsum(probs, axis=1)
        D = (u_draw[:, None] > cdf).sum(axis=1).astype(np.int64)
        eff_vec = np.array([0.0, float(theta_true), 2.0 * float(theta_true)], dtype=np.float64)
        Y = eff_vec[D] + g0 + eps_y
        theta_target = eff_vec[1:].copy()
    elif tt == "iivm":
        # Binary instrument Z -> binary treatment D (monotone compliance ~0.55) -> Y.
        z_logits = 0.4 * X[:, 0] - 0.3 * X[:, 1]
        r_true = 1.0 / (1.0 + np.exp(-z_logits))
        Z_out = rng.binomial(1, np.clip(r_true, 0.15, 0.85)).astype(np.float64)
        unobs = rng.normal(0.0, 0.7, size=n_obs)
        # Latent index with positive monotonicity in Z.
        d_lat = -0.7 + 1.8 * Z_out + 0.4 * X[:, 0] - 0.3 * X[:, 1] + 0.9 * unobs + rng.normal(0.0, 0.6, size=n_obs)
        D = (d_lat > 0.0).astype(np.float64)
        Y = float(theta_true) * D + g0 + 0.9 * unobs + eps_y
    else:
        raise ValueError(
            "treatment_type must be 'continuous', 'binary', 'multivalued', or 'iivm'."
        )

    fpc_arr: Optional[np.ndarray] = None
    if fpc_multiplier is not None:
        fpc_arr = np.full(n_obs, float(fpc_multiplier) * float(clusters_per_stratum), dtype=np.float64)

    rm = replicate_method.lower()
    if rm == "fay":
        w_reps = _make_fay_brr_weights(weights, strata, clusters, fay_rho=fay_rho)
        design = SurveyDesign(
            weights=weights,
            clusters=clusters,
            strata=strata,
            replicate_weights=w_reps,
            replicate_method="fay",
            fay_rho=fay_rho,
            fpc=fpc_arr,
        )
    elif rm == "sdr":
        w_reps = _make_sdr_weights(weights, clusters, n_replicates=max(32, n_strata * 2), seed=seed)
        design = SurveyDesign(
            weights=weights,
            clusters=clusters,
            strata=strata,
            replicate_weights=w_reps,
            replicate_method="sdr",
            fpc=fpc_arr,
        )
    elif rm == "bootstrap":
        base_des = SurveyDesign(weights=weights, clusters=clusters, strata=strata, fpc=fpc_arr)
        design = base_des.to_rao_wu_bootstrap(n_replicates=100, random_state=seed)
    elif rm == "taylor":
        design = SurveyDesign(weights=weights, clusters=clusters, strata=strata, fpc=fpc_arr)
    else:
        raise ValueError("replicate_method must be 'fay', 'sdr', 'bootstrap', or 'taylor'.")

    out: Dict[str, Any] = {
        "Y": Y,
        "D": D,
        "X": X,
        "weights": weights,
        "clusters": clusters,
        "strata": strata,
        "replicate_weights": design.replicate_weights,
        "design": design,
        "theta_true": theta_target,
        "groups": groups,
        "subpop": subpop,
        "gate_true": gate_true,
        "blp_true": blp_true,
    }
    if Z_out is not None:
        out["Z"] = Z_out

    if int(n_pvs) > 1:
        Y_pvs = Y[:, None] + rng.normal(0.0, float(pv_noise_sd), size=(n_obs, int(n_pvs)))
        out["Y_pvs"] = Y_pvs

    if include_iv:
        u_endog = rng.normal(0.0, 0.9, size=n_obs)
        Z_iv = 0.4 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0.0, 1.0, size=n_obs)
        D_iv = 0.85 * Z_iv + 0.4 * X[:, 1] + 0.9 * u_endog + rng.normal(0.0, 0.4, size=n_obs)
        Y_iv = 2.0 * D_iv + g0 + 1.0 * u_endog + eps_y
        out["Z_iv"] = Z_iv
        out["D_iv"] = D_iv
        out["Y_iv"] = Y_iv
        out["theta_iv_true"] = 2.0
        if int(n_pvs) > 1:
            out["Y_iv_pvs"] = Y_iv[:, None] + rng.normal(0.0, 0.5, size=(n_obs, int(n_pvs)))

    return out
