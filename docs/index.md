# surveydml

**Design-Based Double/Debiased Machine Learning for Complex Surveys in Python**

`surveydml` (`v1.0.0`, MIT license) unites official complex-survey design theory with Neyman-orthogonal double/debiased machine learning (DML) atop `NumPy`, `SciPy`, and `scikit-learn`.

## Key Capabilities

- **Unified `SurveyDesign` Variance Engine**:
  - Stratified PSU Taylor covariance matrices with Finite Population Corrections (`fpc`), all four CRAN `survey` `lonely_psu` modes (`adjust`, `average`, `certainty`, `remove`), and nested `(stratum, PSU)` indexing;
  - Post-stratification (`calibrate_poststratify`) and multi-margin IPF raking (`calibrate_raking`) calibration variance projections;
  - Seven linear replicate variance families (`brr`, `fay`, `jk1`, `jkn`, `sdr`, `bootstrap`, `custom`) with memory-bounded streaming (`chunk_size`), official IEA TIMSS/PIRLS (`from_iea_jrr`) and OECD PIAAC (`from_piaac`) constructors, and multistage Rao-Wu-Yue bootstrap synthesis (`to_rao_wu_bootstrap`);
  - Unbiased subpopulation/domain estimation (`subpop=`, `fit_by_domain()`) and scalar/multivariate Rubin--Barnard--Rubin plausible-value (PV) pooling.
- **Pluggable Linear, Nonlinear & Quantile Orthogonal Estimators**:
  - Linear orthogonal scores (`OrthogonalScore` + `BaseSurveyDML` / `CustomSurveyDML`): scalar & vector `SurveyDMLPLR`, scalar & vector `SurveyDMLPLIV`, binary & multi-valued `SurveyDMLIRM` (`ATE`, `ATTE`, `multi_ATE`), and binary interactive IV `SurveyDMLIIVM` (`LATE`);
  - Smooth nonlinear Neyman-orthogonal Z-estimation (`NonlinearOrthogonalScore` + `SurveyDMLNonlinear`) via damped Newton-Raphson with exact warm-started Newton or fast 1-step replicate perturbation (`LogRiskRatioScore`, `LogOddsRatioScore`, or custom subclasses with automatic central finite-difference Jacobians);
  - Complex-survey multi-quantile treatment effects (`SurveyDMLQTE`) with fast $O(R \log n)$ replicate bisection and simultaneous PSU multiplier bands.
- **Heterogeneous Treatment Effects & Diagnostics**:
  - Design-weighted `SurveyGATE` and `SurveyBLP` with homogeneity Wald $F$-tests, `.contrast(L)` linear tests, and PSU-level multiplier bootstrap simultaneous confidence bands;
  - `compute_diagnostics()` (Kish vs. cluster DEFF decomposition, effective $N$, fold-balance checks) and optional `plot_effects()` forest plots.
- **20-Way CRAN R 4.5.2 Parity**:
  - Verified to machine precision ($\le 2.89 \times 10^{-15}$ SE error) against CRAN R 4.5.2 `survey` (`v4.5`) and `mitools` (`v2.7`).

## Installation

```bash
pip install "git+https://github.com/lucher777/surveydml.git@v1.0.0"
```

For optional `pandas` DataFrame helpers and `matplotlib` forest plots:

```bash
pip install "surveydml[full] @ git+https://github.com/lucher777/surveydml.git@v1.0.0"
```

## Quick Start

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from surveydml import (
    SurveyDesign, SurveyDMLPLR, SurveyGATE, simulate_complex_survey
)

sim = simulate_complex_survey(
    n_strata=20, clusters_per_stratum=4, obs_per_cluster=25,
    include_heterogeneity=True, n_pvs=5, seed=42,
)
hgb = HistGradientBoostingRegressor(max_depth=4, max_iter=80, random_state=42)
res = SurveyDMLPLR(ml_l=hgb, ml_m=hgb, n_folds=5).fit_plausible_values(
    sim["Y_pvs"], sim["D"], sim["X"], sim["design"]
)
print(res.summary())

gate = SurveyGATE(n_boot=2000).fit(res, sim["groups"], sim["design"])
print(gate.summary())
```
