# surveydml

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-1.0.0-green.svg)](pyproject.toml)
[![CI](https://github.com/lucher777/surveydml/actions/workflows/ci.yml/badge.svg)](https://github.com/lucher777/surveydml/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-mkdocs-blue.svg)](https://lucher777.github.io/surveydml/)

**Design-Based Double/Debiased Machine Learning for Complex Surveys in Python.**

`surveydml` integrates complex-survey design theory with Neyman-orthogonal double machine learning (DML) in a `scikit-learn`-native, pluggable object-oriented Python framework.

## Key Capabilities (v1.0.0)

- **Unified Complex-Survey Design Engine (`SurveyDesign`):**
  - Stratified PSU Taylor covariance matrices with finite population corrections (`fpc`) and all four CRAN `survey` lonely-PSU strategies (`adjust`, `average`, `certainty`, `remove`, plus `fail`).
  - Seven linear replicate variance engines with memory-bounded chunked perturbation (`chunk_size`): BRR, Fay-BRR, JK1, Stratified JKn (including official IEA TIMSS/PIRLS `from_iea_jrr`), OECD PIAAC `from_piaac` (FAY/JK1/JK2), US Census Successive Difference Replication (`sdr`), Rao-Wu-Yue multistage bootstrap (`to_rao_wu_bootstrap`), and `custom` linear scales.
  - Weight calibration with exact calibration variance projection: `calibrate_poststratify` and multi-margin IPF `calibrate_raking`.
  - Unbiased subpopulation/domain estimation (`subpop=` and joint `fit_by_domain`) without dropping strata or PSUs.
  - Scalar and multivariate Rubin (1987) / Barnard-Rubin (1999) pooling across multiple plausible values (`fit_plausible_values`).
- **Pluggable Neyman-Orthogonal Score Architecture (`OrthogonalScore` + `BaseSurveyDML`):**
  - `SurveyDMLPLR`: scalar or vector-valued continuous treatments with joint Wald tests and linear contrasts.
  - `SurveyDMLPLIV`: scalar or vector-valued partially linear instrumental variables.
  - `SurveyDMLIRM`: binary `ATE`, binary `ATTE`, and categorical multi-valued `multi_ATE`.
  - `SurveyDMLIIVM`: binary interactive instrumental variables (`LATE`) with compliance diagnostics.
  - `CustomSurveyDML`: drop in any ~15-line `OrthogonalScore` subclass to inherit all survey variance engines, subpopulation domains, PV pooling, and simultaneous inference.
  - `SurveyDMLNonlinear`: general damped Newton-Raphson complex-survey Z-estimation engine for smooth `NonlinearOrthogonalScore` equations (`LogRiskRatioScore`, `LogOddsRatioScore`, or user-defined nonlinear scores with automatic finite-difference Jacobians).
  - `SurveyDMLQTE`: complex-survey multi-quantile treatment effects (`QTE(tau)`) with $O(R \log n)$ replicate bisection and simultaneous confidence bands across quantiles.
- **Heterogeneous Effects & Simultaneous Inference:**
  - `SurveyGATE` (Group Average Treatment Effects) and `SurveyBLP` (Best Linear Predictor of CATE) with homogeneity Wald F-tests and PSU-level multiplier bootstrap simultaneous confidence bands (`normal`, `rademacher`, `mammen`).
- **20-Way Cross-Language Precision & Native DataFrame Support:**
  - Verified against CRAN R 4.5.2 `survey` (`v4.5`) and `mitools` (`v2.7`) to machine precision ($\le 2.89 \times 10^{-15}$ SE error) across Taylor, FPC, all four lonely-PSU modes, post-stratification, multi-margin raking, subpopulation domains, BRR, Fay-BRR, JK1, JKn, SDR, Rubin pooling, vector PLR/GATE covariances, and nonlinear Z-estimation.
  - Direct `SurveyDesign.from_dataframe()`, `fit_df()`, `.summary()`, `.to_dataframe()`, `.contrast()`, and `plot_effects()`.

## Installation

```bash
pip install "git+https://github.com/lucher777/surveydml.git@v1.0.0"
```

For optional `pandas` DataFrame helpers and `matplotlib` forest plots:

```bash
pip install "surveydml[full] @ git+https://github.com/lucher777/surveydml.git@v1.0.0"
```

Or from a local clone for development:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from surveydml import (
    SurveyDMLPLR,
    SurveyGATE,
    compute_diagnostics,
    simulate_complex_survey,
)

sim = simulate_complex_survey(
    n_strata=12, clusters_per_stratum=4, obs_per_cluster=20,
    n_pvs=5, include_heterogeneity=True, seed=2026,
)
hgb = HistGradientBoostingRegressor(max_depth=4, max_iter=80, random_state=42)
est = SurveyDMLPLR(ml_l=hgb, ml_m=hgb, n_folds=5, random_state=42)
res = est.fit_plausible_values(sim["Y_pvs"], sim["D"], sim["X"], sim["design"])
print(res.summary())

gate = SurveyGATE(n_boot=1000).fit(res, sim["groups"], sim["design"])
print(gate.summary())
print(compute_diagnostics(res, sim["design"]).summary())
```

## Testing

```bash
pytest -v
```
