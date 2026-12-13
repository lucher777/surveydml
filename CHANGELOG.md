# Changelog

## 1.0.0 (2026-12-13)

### Architecture & Score Extensibility
- Introduced pluggable `OrthogonalScore` protocol (`PLRScore`, `PLIVScore`, `IRMScore`, `IIVMScore`) and unified `BaseSurveyDML` / `CustomSurveyDML` engine.
- Added general smooth nonlinear Z-estimation protocol (`NonlinearOrthogonalScore` with automatic central finite-difference Jacobian fallback) and `SurveyDMLNonlinear` damped Newton-Raphson engine (`LogRiskRatioScore`, `LogOddsRatioScore`).
- Added complex-survey multi-quantile treatment effects (`SurveyDMLQTE`) with monotone conditional CDF cross-fitting and $O(R \log n)$ replicate bisection.
- Added `MultiParamResult` container with `.contrast()`, joint Wald F-tests, homogeneity tests, `.to_dataframe()`, `.summary()`, and optional `plot_effects()`.
- Added MkDocs Material online documentation site configuration (`mkdocs.yml`, `.github/workflows/docs.yml`).

### Survey Design & Variance Engines
- Added finite population corrections (`fpc`) and all four CRAN `survey` lonely-PSU strategies (`adjust`, `average`, `certainty`, `remove`, plus `fail`).
- Added US Census Successive Difference Replication (`sdr`), Rao-Wu-Yue multistage survey bootstrap (`to_rao_wu_bootstrap`), `custom` linear replicate scaling (`rep_scale`/`rep_rscales`), and OECD PIAAC constructor (`SurveyDesign.from_piaac` supporting FAY/JK1/JK2).
- Added weight calibration with exact Taylor residual projection and replicate propagation (`calibrate_poststratify` and `calibrate_raking`).
- Added memory-bounded streaming replicate perturbation via `chunk_size`.
- Added unbiased subpopulation/domain estimation (`subpop=` and `fit_by_domain()`) preserving all strata and PSUs.
- Added multivariate Rubin pooling (`rubin_pool_multivariate`) and PSU-level multiplier bootstrap simultaneous confidence bands (`psu_multiplier_bootstrap`).
- Added native `pandas.DataFrame` entry points (`SurveyDesign.from_dataframe`, `fit_df`).

### Causal Estimators & Heterogeneity
- Extended `SurveyDMLPLR` and `SurveyDMLPLIV` to vector-valued treatments (`D in R^q`).
- Extended `SurveyDMLIRM` with categorical multi-valued treatment support (`target="multi_ATE"`).
- Added `SurveyDMLIIVM` for binary interactive instrumental variable (`LATE`) estimation.
- Added `SurveyGATE` and `SurveyBLP` for heterogeneous treatment effects with simultaneous inference and multi-PV pooling.

## 0.1.0 (2026-12-10)

- Initial release with `SurveyDesign`, `SurveyDMLPLR`, `SurveyDMLPLIV`, `SurveyDMLIRM` (binary ATE/ATTE), `from_iea_jrr`, `rubin_pool`, `compute_diagnostics`, and `verify_all_equivalences`.
