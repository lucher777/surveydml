"""surveydml: Design-Based Double/Debiased Machine Learning for Complex Surveys in Python."""

from .datasets import simulate_complex_survey
from .design import SurveyDesign, rubin_pool, rubin_pool_multivariate
from .diagnostics import compute_diagnostics
from .dml import (
    BaseSurveyDML,
    CustomSurveyDML,
    SurveyDMLIIVM,
    SurveyDMLIRM,
    SurveyDMLNonlinear,
    SurveyDMLPLIV,
    SurveyDMLPLR,
    SurveyDMLQTE,
)
from .equiv import (
    reference_fay_brr_variance,
    reference_jkn_variance,
    reference_rubin_pool_manual,
    reference_sdr_variance,
    reference_weighted_fwl,
    verify_all_equivalences,
)
from .heterogeneity import SurveyBLP, SurveyGATE
from .plotting import plot_effects
from .scores import (
    IIVMScore,
    IRMScore,
    LogOddsRatioScore,
    LogRiskRatioScore,
    NonlinearOrthogonalScore,
    OrthogonalScore,
    PLIVScore,
    PLRScore,
    ScoreOutput,
)
from .types import DMLResult, DiagnosticReport, MultiParamResult, SurveyDesignSpec

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "SurveyDesign",
    "SurveyDesignSpec",
    "BaseSurveyDML",
    "CustomSurveyDML",
    "SurveyDMLPLR",
    "SurveyDMLPLIV",
    "SurveyDMLIRM",
    "SurveyDMLIIVM",
    "SurveyDMLNonlinear",
    "SurveyDMLQTE",
    "SurveyGATE",
    "SurveyBLP",
    "OrthogonalScore",
    "NonlinearOrthogonalScore",
    "ScoreOutput",
    "PLRScore",
    "PLIVScore",
    "IRMScore",
    "IIVMScore",
    "LogRiskRatioScore",
    "LogOddsRatioScore",
    "DMLResult",
    "MultiParamResult",
    "DiagnosticReport",
    "rubin_pool",
    "rubin_pool_multivariate",
    "compute_diagnostics",
    "simulate_complex_survey",
    "plot_effects",
    "reference_weighted_fwl",
    "reference_fay_brr_variance",
    "reference_sdr_variance",
    "reference_jkn_variance",
    "reference_rubin_pool_manual",
    "verify_all_equivalences",
]
