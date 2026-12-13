# API Reference (`surveydml v1.0.0`)

## Survey Design & Variance Engines (`surveydml.design`)

- `SurveyDesign(weights, clusters=None, strata=None, replicate_weights=None, replicate_method="auto", fay_rho=0.5, stratum_replicates=None, fpc=None, lonely_psu="adjust", rep_scale=None, rep_rscales=None, chunk_size=None)`
  - Supported `replicate_method`: `"taylor"`, `"brr"`, `"fay"`, `"jk1"`, `"jkn"`, `"sdr"`, `"bootstrap"`, `"custom"`.
  - Supported `lonely_psu`: `"adjust"`, `"average"`, `"certainty"`, `"remove"`, `"fail"`.
  - Constructors: `SurveyDesign.from_iea_jrr(...)`, `SurveyDesign.from_piaac(...)`, `SurveyDesign.from_dataframe(...)`, `design.to_rao_wu_bootstrap(...)`.
  - Calibration: `design.calibrate_poststratify(strata_cal, population_totals)`, `design.calibrate_raking(margins)`.
  - Variance & Inference: `taylor_cluster_covariance(Z)`, `replicate_covariance(theta_hat, theta_reps)`, `psu_multiplier_bootstrap(Z, n_boot=1000, distribution="normal")`, `domain_df(subpop)`, `cluster_stratified_kfold(n_splits=5)`.
- `rubin_pool(thetas, variances, df_complete, alpha=0.05)`
- `rubin_pool_multivariate(thetas, covariances, df_complete, alpha=0.05)`

## Pluggable Orthogonal Scores (`surveydml.scores`)

- `OrthogonalScore` (abstract base class): implement `cross_fit_nuisances(data, weights, splits)` and `evaluate(data, nuisances, weights) -> ScoreOutput`.
- Built-in linear scores: `PLRScore`, `PLIVScore`, `IRMScore`, `IIVMScore`.
- `NonlinearOrthogonalScore` (abstract base class): implement `cross_fit_nuisances(...)`, `initial_guess(...)`, and `score(theta, ...)`; `jacobian(...)` defaults to second-order central finite differences and may be overridden for analytical derivatives.
- Built-in smooth nonlinear scores: `LogRiskRatioScore` (Causal Log-Risk Ratio) and `LogOddsRatioScore` (2-D Causal Log-Odds Ratio).

## Estimators (`surveydml.dml`)

Linear estimators inherit from `BaseSurveyDML` and support `.fit(..., subpop=None)`, `.fit_by_domain(...)`, `.fit_plausible_values(...)`, and `.fit_df(...)`:

- `SurveyDMLPLR`: scalar or vector-valued continuous treatments.
- `SurveyDMLPLIV`: scalar or vector-valued instrumental variables.
- `SurveyDMLIRM`: binary `"ATE"`, binary `"ATTE"`, or categorical `"multi_ATE"`.
- `SurveyDMLIIVM`: binary interactive instrumental variables (`LATE`).
- `CustomSurveyDML(score)`: wraps any custom linear `OrthogonalScore`.
- `SurveyDMLNonlinear(score)`: general damped Newton-Raphson complex-survey Z-estimation engine (`replicate_solver="newton"` or `"onestep"`, `subpop=`, `fit_plausible_values()`, `n_boot`).
- `SurveyDMLQTE(quantiles=...)`: complex-survey single- or multi-quantile treatment effects (`QTE(tau)`) with monotone conditional CDF cross-fitting, fast $O(R \log n)$ replicate bisection (`replicate_solver="bisect"` or `"onestep"`), simultaneous PSU multiplier bands, `.contrast()`, and `fit_df()`.

## Heterogeneous Effects (`surveydml.heterogeneity`)

- `SurveyGATE(alpha=0.05, n_boot=1000, boot_dist="normal").fit(result, groups, design)`
- `SurveyBLP(add_intercept=True, alpha=0.05, n_boot=1000).fit(result, modifiers, design)`

## Containers, Diagnostics, Simulation & Plotting

- `DMLResult`, `MultiParamResult` (`.summary()`, `.to_dataframe()`, `.contrast(L)`), `DiagnosticReport`.
- `compute_diagnostics(result, design, propensity=None, splits=None)`
- `verify_all_equivalences(Y, D_cont, D_bin, X, design, Y_pvs)`
- `simulate_complex_survey(...)`
- `plot_effects(result, show_simultaneous=True, show_iid=False)`
