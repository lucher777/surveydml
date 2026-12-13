# Tutorial: Complex-Survey DML Workflows with `surveydml v1.0.0`

## 1. Subpopulation / Domain Estimation

Always pass `subpop=` rather than subsetting the input table before constructing `SurveyDesign`:

```python
from surveydml import SurveyDMLPLR, simulate_complex_survey

sim = simulate_complex_survey(n_strata=12, clusters_per_stratum=4, obs_per_cluster=20, seed=42)
est = SurveyDMLPLR(n_folds=5)
res_dom = est.fit(sim["Y"], sim["D"], sim["X"], sim["design"], subpop=sim["subpop"], domain_name="X1>0")
print(res_dom.summary())
```

## 2. Heterogeneous Treatment Effects (GATE & BLP) with Simultaneous Bands

```python
from surveydml import SurveyBLP, SurveyDMLIRM, SurveyGATE

sim = simulate_complex_survey(
    n_strata=12, clusters_per_stratum=4, obs_per_cluster=25,
    treatment_type="binary", include_heterogeneity=True, n_pvs=5, seed=7,
)
res = SurveyDMLIRM(target="ATE", n_folds=5).fit_plausible_values(
    sim["Y_pvs"], sim["D"], sim["X"], sim["design"]
)
gate = SurveyGATE(n_boot=1000).fit(res, sim["groups"], sim["design"])
blp = SurveyBLP(n_boot=1000).fit(res, sim["X"][:, [0]], sim["design"], modifier_names=["X0"])
print(gate.summary())
print(blp.summary())
```

## 3. Extending `surveydml` with a Custom `OrthogonalScore`

```python
import numpy as np
from surveydml import CustomSurveyDML, OrthogonalScore, ScoreOutput

class WeightedMeanScore(OrthogonalScore):
    model_type = "CUSTOM-MEAN"
    def cross_fit_nuisances(self, data, weights, splits):
        return {}
    def evaluate(self, data, nuisances, weights):
        Y = data["Y"]
        return ScoreOutput(
            psi_a=-np.ones((Y.size, 1, 1)),
            psi_b=Y[:, None],
            param_names=["mean_Y"],
            model_type=self.model_type,
            residual_y=Y,
            residual_d=np.ones_like(Y),
            riesz_values=np.ones_like(Y),
        )

res = CustomSurveyDML(WeightedMeanScore()).fit({"Y": sim["Y"]}, sim["design"])
print(res.summary())
```
