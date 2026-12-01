"""Figures of the convergence analysis.

Every function returns the created :class:`matplotlib.figure.Figure` and does
not save or close it (see :mod:`viv_rom.gpod.convergence_figures`). Only
drawing happens here: the numbers come from
:class:`~viv_rom.gpod.convergence.ConvergenceResult`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.figure import Figure

from viv_rom.gpod.convergence import ConvergenceResult, CriterionInfo
from viv_rom.parameters import (canonical_value, parameter_label,
                                sweep_parameter)


def _grid(criteria: Sequence[CriterionInfo], sharey: bool = False
          ) -> tuple[Figure, list[tuple[CriterionInfo, plt.Axes]]]:
    """One panel per criterion: a row per quantity and error space (the
    part of the key before the metric), a column per metric."""
    rows: dict[str, list[CriterionInfo]] = {}
    for c in criteria:
        rows.setdefault(c.key.rsplit("/", 1)[0], []).append(c)
    n_cols = max(len(r) for r in rows.values())
    fig, axes = plt.subplots(len(rows), n_cols, squeeze=False, sharex=True,
                             sharey=sharey,
                             figsize=(5.5 * n_cols, 3.6 * len(rows)))
    panels = []
    for ax_row, row in zip(axes, rows.values()):
        panels += list(zip(row, ax_row))
        for ax in ax_row[len(row):]:
            ax.set_visible(False)
    return fig, panels


def _style_cases_axis(ax: plt.Axes, result: ConvergenceResult) -> None:
    ax.set_xticks(result.n_cases)
    ax.grid(alpha=.8, zorder=0)


def _step_labels(result: ConvergenceResult) -> list[str]:
    """Tick label of every step: the number of simulations in the basis and,
    below it, the sweep value that was added (``"3\\n+14"``)."""
    return [f"{step.n_cases}\n+{step.added:g}" for step in result.steps]


def _bottom_axes(panels: Sequence[tuple[CriterionInfo, plt.Axes]]
                 ) -> list[plt.Axes]:
    """The lowest visible panel of every column (the ones that carry the
    tick labels and the x label of a figure with shared x axes)."""
    lowest: dict[int, plt.Axes] = {}
    for _, ax in panels:
        spec = ax.get_subplotspec()
        col = spec.colspan.start
        if col not in lowest or spec.rowspan.start > \
                lowest[col].get_subplotspec().rowspan.start:
            lowest[col] = ax
    return list(lowest.values())


def plot_modes_vs_cases(result: ConvergenceResult) -> Figure:
    """Modes the basis needs versus the number of simulations in it.

    One panel per criterion. Solid: modes needed for the simulations *in*
    the basis; dash-dotted: for the whole pool (also those not yet in the
    basis; no marker where the tolerance is not reached). The other lines
    are the limits for the simulations in the basis, all capped at the
    modes of the basis:

    * ``max_i r_i`` (dotted, grey): the simulations share one subspace;
    * ``sum_i r_i`` (dotted, red): their subspaces are mutually orthogonal;
    * the ranked bound (dashed, dark red): orthogonal subspaces, where the
      pooled POD merges the local spectra and so may rank unneeded modes of
      one simulation above needed ones of another. The shaded region between
      it and ``sum_i r_i`` is the cost of that ranking.

    Between ``max_i r_i`` and ``sum_i r_i`` the basis is partly shared. The
    tick labels give the number of simulations and, below it, the sweep value
    that was added at that step.
    """
    fig, panels = _grid(result.criteria)
    n = result.n_cases
    for c, ax in panels:
        top, total = result.local_max(c.key), result.local_sum(c.key)
        ranked = result.local_ranked(c.key)
        # (A cap at the modes of the basis can push ``sum_i r_i`` below
        # ``max_i r_i``, which is not a region worth shading.)
        shared = (top >= 0) & (total >= top)
        ax.fill_between(n[shared], top[shared], total[shared], color="0.85",
                        zorder=1, label="partly shared subspaces")
        ranking = (total >= 0) & (ranked >= 0)
        ax.fill_between(n[ranking], total[ranking], ranked[ranking],
                        color="C3", alpha=.18, lw=0, zorder=1,
                        label="cost of the ranking")
        for counts, style, label, kw in (
                (top, ":", r"shared subspace: $\max_i r_i$", dict(c="0.3")),
                (total, ":", r"orthogonal: $\sum_i r_i$", dict(c="C3")),
                (ranked, "--", "orthogonal, ranked", dict(c="darkred")),
                (result.pool_required(c.key), "d-.", "basis, whole pool",
                 dict(c="C1", ms=4)),
                (result.basis_required(c.key), "o-", "basis, its simulations",
                 dict(c="C0", ms=4))):
            ax.plot(n, np.where(counts < 0, np.nan, counts), style,
                    label=label, zorder=3, **kw)
        ax.set_title(c.title, fontsize=10)
        ax.set_ylabel("Number of modes")
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        _style_cases_axis(ax, result)

    # Tick labels with the simulation added at each step. The panels share
    # their x axis, so only the lowest panel of a column shows them, and one
    # label per step in two short lines never overlaps its neighbours; with
    # many steps the font shrinks.
    spec = sweep_parameter(result.parameter)
    font = 8 if len(n) <= 16 else 6.5
    for ax in _bottom_axes(panels):
        ax.set_xticklabels(_step_labels(result), fontsize=font)
        ax.tick_params(labelbottom=True)
        ax.set_xlabel(f"Simulations in the basis, and the {spec.title} "
                      f"[{spec.unit}] added at the step (+)")
    handles, labels = panels[0][1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def plot_unseen_error(result: ConvergenceResult) -> Figure:
    """Largest error among the simulations that are *not* in the basis,
    versus the number of simulations in it.

    One panel per criterion; one line per number of modes ``r`` of
    ``result.report_ranks``. The line is the tolerance of the criterion.
    """
    fig, panels = _grid(result.criteria)
    n = result.n_cases
    for c, ax in panels:
        for r in result.report_ranks:
            err = result.unseen_error(c.key, r)
            worst = np.array([np.nan if np.all(np.isnan(e)) else np.nanmax(e)
                              for e in err])
            ax.semilogy(n, np.maximum(worst, 1e-16), "o-", ms=4,
                        label=f"r = {r}")
        ax.axhline(c.tolerance, color="k", ls="--", lw=1, label="tolerance")
        ax.set_title(c.title, fontsize=10)
        ax.set_ylabel("Largest error, unseen simulations")
        _style_cases_axis(ax, result)
        ax.legend(fontsize=7)
    for _, ax in panels:
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("Simulations in the basis")
    fig.tight_layout()
    return fig


def plot_error_map(result: ConvergenceResult, key: str | None = None,
                   rank: int | None = None) -> Figure:
    """Error of every simulation of the pool at every step.

    Rows are the sweep values, columns the simulations in the basis; a dot
    marks a simulation that is part of the basis (and is reproduced well by
    construction). The colour is the error of ``key`` (default: the
    selection criterion) with ``rank`` modes (default: the largest of
    ``result.report_ranks``).
    """
    key = key or result.selection
    rank = rank or result.report_ranks[-1]
    err = result.error_at(key, rank).T                  # (n_pool, n_steps)
    member = np.array([result.included_mask(i)
                       for i in range(len(result.steps))]).T
    positive = err[np.isfinite(err) & (err > 0)]
    lo = max(positive.min(), 1e-8) if positive.size else 1e-8
    hi = positive.max() if positive.size else 1.0
    fig, ax = plt.subplots(figsize=(max(7.0, 2.5 + 0.55 * err.shape[1]),
                                    2.0 + 0.32 * err.shape[0]))
    norm = colors.LogNorm(vmin=lo, vmax=max(hi, lo * 10))
    image = ax.imshow(np.clip(err, lo, None), aspect="auto", origin="lower",
                      cmap="viridis_r", norm=norm, interpolation="nearest")
    rows, cols = np.nonzero(member)
    ax.scatter(cols, rows, s=14, c="w", edgecolors="k", linewidths=.5,
               zorder=3, label="in the basis")
    ax.set_xticks(range(err.shape[1]), result.n_cases)
    ax.set_yticks(range(err.shape[0]), [f"{v:g}" for v in result.values])
    ax.set_xlabel("Simulations in the basis")
    ax.set_ylabel(parameter_label(result.parameter))
    info = result.criterion(key)
    ax.set_title(f"{info.label}\nwith r = {rank} modes", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    fig.colorbar(image, ax=ax, label="Error")
    fig.tight_layout()
    return fig


def plot_greedy_path(result: ConvergenceResult) -> Figure:
    """The order in which the simulations enter the basis.

    Every simulation of the pool is a point at the step it is added; the
    colour is the error that got it chosen (projection onto the basis before
    it was added, for the selection criterion), the star the first one.
    """
    index = {canonical_value(v): i for i, v in enumerate(result.values)}
    chosen = [np.nan] + [result.steps[i - 1].selection_error[index[s.added]]
                         for i, s in enumerate(result.steps) if i > 0]
    chosen = np.array(chosen)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(result.order, np.arange(1, len(result.steps) + 1), "-", c="0.7",
            zorder=1)
    ok = np.isfinite(chosen) & (chosen > 0)
    norm = colors.LogNorm(vmin=chosen[ok].min(), vmax=chosen[ok].max()) \
        if ok.any() and chosen[ok].min() < chosen[ok].max() else None
    points = ax.scatter(result.order[1:], np.arange(2, len(result.steps) + 1),
                        c=chosen[1:], cmap="viridis_r", norm=norm, s=60,
                        zorder=3, edgecolors="k", linewidths=.5)
    ax.scatter(result.order[:1], [1], marker="*", s=200, c="gold",
               edgecolors="k", zorder=4, label="start")
    ax.set_xlabel(parameter_label(result.parameter))
    ax.set_ylabel("Step at which the simulation is added")
    ax.set_yticks(np.arange(1, len(result.steps) + 1))
    ax.set_xticks(result.values)
    ax.grid(alpha=.8, zorder=0)
    ax.legend(fontsize=8)
    ax.set_title("Worst-first order of the simulations "
                 f"({result.criterion(result.selection).label})", fontsize=10)
    if len(result.steps) > 1:
        fig.colorbar(points, ax=ax, label="Error when chosen")
    fig.tight_layout()
    return fig
