"""Command-line interface for surveydml."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .datasets import simulate_complex_survey
from .diagnostics import compute_diagnostics
from .dml import SurveyDMLPLR


def main(argv: Optional[List[str]] = None) -> int:
    """Run the ``surveydml`` command-line interface."""
    parser = argparse.ArgumentParser(
        prog="surveydml",
        description="Complex-Survey Double/Debiased Machine Learning CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="Print surveydml version.")
    sub.add_parser("demo", help="Run a simulated complex-survey PLR demo.")

    args = parser.parse_args(argv)
    if args.command == "version":
        print(json.dumps({"version": __version__}, indent=2))
        return 0
    if args.command == "demo":
        sim = simulate_complex_survey(n_strata=12, clusters_per_stratum=4, obs_per_cluster=15)
        est = SurveyDMLPLR(n_folds=4, random_state=42)
        res = est.fit(sim["Y"], sim["D"], sim["X"], sim["design"])
        diag = compute_diagnostics(res, sim["design"])
        print(json.dumps({"dml": res.summary_dict(), "diagnostics": diag.summary_dict()}, indent=2))
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
