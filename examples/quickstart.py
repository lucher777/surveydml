"""Quickstart example for surveydml v1.0.0."""
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from surveydml import SurveyDMLPLR, compute_diagnostics, simulate_complex_survey

sim = simulate_complex_survey(n_strata=12, clusters_per_stratum=4, obs_per_cluster=20, n_pvs=3, seed=42)
ridge = make_pipeline(StandardScaler(), RidgeCV())
res = SurveyDMLPLR(ml_l=ridge, ml_m=ridge, n_folds=5, random_state=42).fit_plausible_values(
    sim["Y_pvs"], sim["D"], sim["X"], sim["design"]
)
diag = compute_diagnostics(res, sim["design"])
print(f"theta={res.theta:.3f}, Fay SE={res.se:.3f}, Taylor SE={res.se_taylor:.3f}, DEFF={res.deff:.2f}")
print(f"Kish DEFF={diag.deff_kish:.2f}, Cluster DEFF={diag.deff_cluster:.2f}, eff_n={diag.effective_n:.0f}")
