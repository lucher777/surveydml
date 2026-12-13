"""Lightweight optional plotting helpers for complex-survey DML results."""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np

from .types import DMLResult, MultiParamResult


def plot_effects(
    result: Union[DMLResult, MultiParamResult],
    ax: Optional[Any] = None,
    show_simultaneous: bool = True,
    show_iid: bool = False,
    zero_line: bool = True,
    title: Optional[str] = None,
) -> Any:
    """Plot point estimates with pointwise and optional simultaneous confidence intervals.

    Requires optional dependency ``matplotlib``.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plot_effects requires matplotlib (pip install matplotlib)."
        ) from exc

    mp = result.to_multi_param() if isinstance(result, DMLResult) else result
    q = mp.theta.size
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, max(2.4, 0.55 * q + 1.2)))

    y_pos = np.arange(q)[::-1]
    if zero_line:
        ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9, zorder=1)

    if show_simultaneous and mp.sim_ci_low is not None and mp.sim_ci_high is not None:
        ax.hlines(
            y_pos,
            mp.sim_ci_low,
            mp.sim_ci_high,
            color="#9ECAE1",
            linewidth=4.2,
            label="Simultaneous CI",
            zorder=2,
        )

    ax.hlines(
        y_pos,
        mp.ci_low,
        mp.ci_high,
        color="#1F77B4",
        linewidth=2.0,
        label=f"Design {mp.variance_method} CI",
        zorder=3,
    )

    if show_iid and mp.cov_iid is not None:
        se_iid = np.sqrt(np.maximum(np.diag(mp.cov_iid), 0.0))
        ax.hlines(
            y_pos - 0.18,
            mp.theta - 1.96 * se_iid,
            mp.theta + 1.96 * se_iid,
            color="#888888",
            linewidth=1.2,
            linestyle=":",
            label="Naive i.i.d. CI",
            zorder=2,
        )

    ax.scatter(
        mp.theta,
        y_pos,
        color="#0B3C5D",
        edgecolor="white",
        linewidth=0.7,
        s=42,
        zorder=4,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(mp.param_names)
    ax.set_xlabel("Treatment effect estimate")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#EAECEF", linewidth=0.6)
    ax.legend(frameon=False, loc="best")
    if title:
        ax.set_title(title)
    return ax
