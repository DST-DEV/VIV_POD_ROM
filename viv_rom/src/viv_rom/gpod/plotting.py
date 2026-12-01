"""Figures for the global POD.

Every function returns the created :class:`matplotlib.figure.Figure` and does
not save or close it (see :func:`viv_rom.gpod.figures.write_figures`). The
global modes and spectra reuse the single-case plots of
:mod:`viv_rom.pod.plotting`. Only drawing happens here: the numbers come from
the result containers and :mod:`viv_rom.gpod.diagnostics`.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from typing import Sequence

from viv_rom.gpod.comparison import (ModeCountCriterion, force_metric_label,
                                     mode_count_criteria, space_label)
from viv_rom.gpod.config import parameter_label
from viv_rom.gpod.diagnostics import coefficient_spectrum
from viv_rom.gpod.results import (GlobalPODResult, LeaveOneOutResult,
                                  SubspaceAngles)


def _value_colors(values: np.ndarray):
    """Sequential colours for the sweep values, and a matching mappable."""
    norm = colors.Normalize(vmin=float(np.min(values)),
                            vmax=float(np.max(values)))
    cmap = plt.get_cmap("inferno")
    return [cmap(norm(v)) for v in values], cm.ScalarMappable(norm=norm,
                                                              cmap=cmap)


def plot_error_curves(result: GlobalPODResult,
                      loo: LeaveOneOutResult | None = None,
                      n_show: int = 20) -> Figure:
    """Relative error of the force fluctuation of every simulation versus
    the modes kept.

    One row per error space: the normalised space the POD is computed in and,
    if a normalisation is applied, physical units (N/m). Left: simulations
    projected onto the basis they helped build. Right (if ``loo`` is given):
    each simulation projected onto the basis fitted *without* it -- the
    honest measure for an unseen simulation.
    """
    panels = [("In-sample (basis fitted to all simulations)", result)]
    if loo is not None:
        panels.append(("Leave-one-out (basis without the simulation)", loo))
    spaces = result.error_spaces
    fig, axes = plt.subplots(len(spaces), len(panels),
                             figsize=(5.8 * len(panels), 4.0 * len(spaces)),
                             sharex=True, sharey="row", squeeze=False)
    cols, mappable = _value_colors(result.values)
    for row, space in zip(axes, spaces):
        for ax, (title, projections) in zip(row, panels):
            err = projections.force_error(space)[:, 1:]    # r = 1, 2, ...
            n = min(n_show, err.shape[1])
            r = np.arange(1, n + 1)
            for c, e in zip(cols, err):
                ax.semilogy(r, np.maximum(e[:n], 1e-16), color=c, lw=1.2)
            ax.set_title(f"{title}\n{space_label(space)}", fontsize=10)
            ax.grid(alpha=.8, zorder=0)
            ax.set_xticks(r[::max(1, n // 10)])
        row[0].set_ylabel(
            f"{force_metric_label(result.error_metric).capitalize()}"
            f"\n({space_label(space)})")
    for ax in axes[-1]:
        ax.set_xlabel("Number of global modes r")
    fig.colorbar(mappable, ax=axes.ravel().tolist(),
                 label=parameter_label(result.parameter))
    return fig


def _criterion_rows(criteria: Sequence[ModeCountCriterion]
                    ) -> list[list[ModeCountCriterion]]:
    """Criteria grouped into the rows of the figure: one row per quantity
    and error space (the part of the key before the metric)."""
    rows: dict[str, list[ModeCountCriterion]] = {}
    for c in criteria:
        rows.setdefault(c.key.rsplit("/", 1)[0], []).append(c)
    return list(rows.values())


def plot_modes_required(result: GlobalPODResult,
                        loo: LeaveOneOutResult | None = None,
                        criteria: Sequence[ModeCountCriterion] | None = None
                        ) -> Figure:
    """Modes needed per simulation: global basis versus its own local POD.

    One panel per criterion (see
    :func:`~viv_rom.gpod.comparison.mode_count_criteria`): the reconstruction
    of the force field, per error space (rows) and error metric (columns),
    and of the energy injection, per error metric. A simulation that does
    not reach the tolerance has no marker.

    ``criteria`` default to all that were analysed.
    """
    if criteria is None:
        criteria = mode_count_criteria(result, loo)
    rows = _criterion_rows(criteria)
    n_cols = max(len(row) for row in rows)
    fig, axes = plt.subplots(len(rows), n_cols, squeeze=False, sharex=True,
                             figsize=(5.5 * n_cols, 3.6 * len(rows)))
    v = result.values
    for ax_row, row in zip(axes, rows):
        for ax, c in zip(ax_row, row):
            for counts, style, label in (
                    (c.global_basis, "o-", "global basis"),
                    (c.local, "s--", "local POD"),
                    (c.leave_one_out, "^:", "global, leave-one-out")):
                if counts is not None:
                    ax.plot(v, np.where(counts < 0, np.nan, counts), style,
                            label=label)
            ax.set_title(c.title, fontsize=10)
            ax.set_ylabel("Number of modes")
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.grid(alpha=.8, zorder=0)
            ax.legend(fontsize=8)
            ax.set_ylim(bottom=0)
        for ax in ax_row[len(row):]:
            ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(parameter_label(result.parameter))
    fig.tight_layout()
    return fig


def plot_mode_share(result: GlobalPODResult, n_show: int = 10) -> Figure:
    """Share of each simulation's fluctuation energy in the global modes."""
    share = result.mode_share[:, :n_show]
    n = share.shape[1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(result.values) + 2.2))
    im = ax.imshow(100 * share, aspect="auto", origin="lower",
                   cmap="inferno", vmin=0, vmax=100)
    ax.set_xticks(range(n), [str(k + 1) for k in range(n)])
    ax.set_yticks(range(len(result.values)),
                  [f"{v:g}" for v in result.values])
    ax.set_xlabel("Global mode")
    ax.set_ylabel(parameter_label(result.parameter))
    ax.set_title("Share of each simulation's fluctuation energy [%]",
                 fontsize=10)
    fig.colorbar(im, ax=ax, label="[%]")
    fig.tight_layout()
    return fig


def plot_mode_ownership(result: GlobalPODResult, n_show: int = 4) -> Figure:
    """Share of each simulation in the energy of the leading global modes.

    One marker per simulation and mode (see
    :attr:`~viv_rom.gpod.results.GlobalPODResult.mode_ownership`); within a
    mode the simulations are spread out slightly in the order of the sweep.
    A mode shared by all simulations has its markers near the dashed line
    (equal shares); a mode with one marker far above it belongs to that
    simulation alone, i.e. it is a case-specific structure that only adds to
    the size of the global basis.
    """
    share = result.mode_ownership[:, :n_show]
    n_cases, n = share.shape
    cols, mappable = _value_colors(result.values)
    offsets = np.linspace(-0.3, 0.3, n_cases) if n_cases > 1 else [0.0]

    fig, ax = plt.subplots(figsize=(max(6.0, 1.1 * n + 3.0), 4.4))
    for share_i, color, dx in zip(share, cols, offsets):
        ax.scatter(np.arange(1, n + 1) + dx, 100 * share_i, color=color,
                   s=32, edgecolors="k", linewidths=.5, zorder=3)
    ax.axhline(100 / n_cases, color="gray", ls="--", lw=1, zorder=2,
               label=f"equal shares ({100 / n_cases:.1f} %)")
    ax.set_xticks(range(1, n + 1))
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(0, max(100 * share.max() * 1.1, 2 * 100 / n_cases))
    ax.set_xlabel("Global mode")
    ax.set_ylabel("Share of the mode's energy [%]")
    ax.set_title("Mode ownership: share of each simulation in the energy "
                 "of a global mode", fontsize=10)
    ax.grid(alpha=.8, zorder=0)
    ax.legend(fontsize=8)
    fig.colorbar(mappable, ax=ax, label=parameter_label(result.parameter))
    return fig


def plot_subspace_angles(angles: SubspaceAngles, parameter: str) -> Figure:
    """Principal angles between local POD subspaces and to the global basis.

    Left: between neighbouring simulations (small angles: one basis can
    serve both). Right: between each local subspace and the global one.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    mid = 0.5 * (angles.values[:-1] + angles.values[1:])
    for i in range(angles.k):
        ax1.plot(mid, angles.neighbour[:, i], "o-", ms=4,
                 label=f"angle {i + 1}")
        ax2.plot(angles.values, angles.to_global[:, i], "o-", ms=4,
                 label=f"angle {i + 1}")
    ax1.set_xlabel(f"{parameter_label(parameter)} (midpoint of the pair)")
    ax1.set_title(f"Local {angles.k}-D subspaces of neighbouring "
                  "simulations", fontsize=10)
    ax2.set_xlabel(parameter_label(parameter))
    ax2.set_title(f"Local {angles.k}-D subspace vs leading {angles.k} "
                  "global modes", fontsize=10)
    for ax in (ax1, ax2):
        ax.set_ylabel("Principal angle [deg]")
        ax.set_ylim(0, 90)
        ax.grid(alpha=.8, zorder=0)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_mode_injection(result: GlobalPODResult, n_show: int = 4) -> Figure:
    """Energy injected by each leading global mode versus the parameter.

    Shows the total energy injection of the raw field (black) and the
    contribution of the leading global modes (and of the mean field); these
    are the quantities a parametric model would have to interpolate.
    """
    cases = [c for c in result.cases if c.energy is not None]
    if not cases:
        raise ValueError("No energy-injection analysis in the result.")
    v = np.array([c.value for c in cases])
    n = min(n_show, min(c.energy.n_modes for c in cases))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(v, [c.energy.total_original for c in cases], "k-o", lw=2,
            label="total (raw field)")
    for k in range(n):
        ax.plot(v, [c.energy.mode_totals[k] for c in cases], "o-", ms=4,
                label=f"global mode {k + 1}")
    ax.plot(v, [c.energy.mean_total for c in cases], "x--", color="gray",
            label="mean field")
    ax.axhline(0, color="gray", lw=.8)
    ax.set_xlabel(parameter_label(result.parameter))
    ax.set_ylabel("Injected energy over the window [J]")
    ax.set_title("Energy injection by global mode (positive = excites)",
                 fontsize=10)
    ax.grid(alpha=.8, zorder=0)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_harmonic_response(result: GlobalPODResult) -> Figure:
    """Amplitude and phase of the leading coefficients at the forcing
    frequency versus the parameter (phase 0: displacement, +90: velocity).

    Smooth curves here mean the locked response of the global modes can be
    interpolated; jumps mark changes of regime (e.g. lock-in boundaries).
    """
    cases = [c for c in result.cases if c.phases is not None]
    if not cases:
        raise ValueError("No harmonic-phase analysis in the result.")
    v = np.array([c.value for c in cases])
    n = min(c.phases.n_modes for c in cases)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    for k in range(n):
        amp = np.array([c.phases.amplitude[k, 0] for c in cases])
        phase = np.array([c.phases.phase_deg[k, 0] for c in cases])
        ax1.semilogy(v, amp, "o-", ms=4, label=f"mode {k + 1}")
        ax2.plot(v, phase, "o-", ms=4, label=f"mode {k + 1}")
    ax1.set_ylabel("Amplitude at the forcing frequency")
    ax2.set_ylabel("Phase lead [deg]")
    ax2.set_ylim(-180, 180)
    ax2.set_yticks(range(-180, 181, 90))
    ax2.axhline(0, color="gray", lw=.8)
    ax2.set_xlabel(parameter_label(result.parameter))
    ax1.set_title("Fundamental of the leading global coefficients",
                  fontsize=10)
    for ax in (ax1, ax2):
        ax.grid(alpha=.8, zorder=0)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_temporal_spectra(result: GlobalPODResult, n_show: int = 4,
                          n_harmonics: int = 6,
                          f_forcing: float | None = None,
                          log_amplitude: bool = True) -> Figure:
    """Amplitude spectra of the leading global temporal coefficients.

    One subplot per global mode, one line per simulation (coloured by the
    sweep parameter). The coefficients are the projections ``a_k(t)`` of each
    simulation onto the global mode. The forcing frequency and its harmonics
    are marked by red dashed lines, the dominant (non-zero) peak of every
    simulation by a dot.

    Parameters
    ----------
    result : GlobalPODResult
    n_show : int
        Number of leading global modes (subplots).
    n_harmonics : int
        Harmonics of the forcing frequency that are marked; the frequency
        axis extends at least to the last one.
    f_forcing : float, optional
        Forcing frequency [Hz] (default: that of the simulations).
    log_amplitude : bool
        Logarithmic amplitude axis (default), so that the weak lines next to
        the locked fundamental stay visible.

    Notes
    -----
    The amplitude is ``2 |rfft(a_k - mean)| / n``, the peak amplitude of a
    sinusoid in the units of the (normalised) coefficients. This differs from
    the single-case plot, which shows the unscaled ``|rfft|`` and therefore
    depends on the record length; the simulations of a sweep may differ in
    length.
    """
    cases = result.cases
    n_show = min(n_show, *(c.pod.time_coeff.shape[0] for c in cases))
    if f_forcing is None:
        f_forcing = cases[0].config.f_forcing
    cols, mappable = _value_colors(result.values)

    # spectra[k][i] = (freqs, amplitude, dominant frequency) of case i, mode k
    spectra = [[] for _ in range(n_show)]
    for c in cases:
        for k in range(n_show):
            a_k = c.pod.time_coeff[k]
            freqs, amp, f_dom = coefficient_spectrum(a_k, c.dt)
            spectra[k].append((freqs, amp, f_dom))

    f_dom_max = max(f for k in range(n_show) for _, _, f in spectra[k])
    x_max = max(n_harmonics * f_forcing, 1.2 * f_dom_max, 1e-6)

    fig, axes = plt.subplots(n_show, 1, figsize=(9, 2.4 * n_show),
                             sharex=True, squeeze=False,
                             layout="constrained")
    for k in range(n_show):
        ax = axes[k, 0]
        for i in range(1, n_harmonics + 1):
            ax.axvline(i * f_forcing, color="r", ls="--", lw=1, zorder=1)
        for col, (freqs, amp, f_dom) in zip(cols, spectra[k]):
            ax.plot(freqs[1:], amp[1:], color=col, lw=1.1, zorder=2)
            j = int(np.argmin(np.abs(freqs - f_dom)))
            ax.plot(f_dom, amp[j], "o", ms=4, color=col, mec="k", mew=.6,
                    zorder=3)

        ax.set_xlim(0, x_max)
        in_window = np.concatenate([amp[(f > 0) & (f <= x_max)]
                                    for f, amp, _ in spectra[k]])
        top = in_window.max()
        if log_amplitude:
            ax.set_yscale("log")
            floor = in_window[in_window > 0].min() if np.any(
                in_window > 0) else top
            # keep numerically empty bins from stretching the axis
            ax.set_ylim(max(floor, 1e-6 * top) / 1.5, 1.5 * top)
        else:
            ax.set_ylim(0, 1.05 * top)
        ax.set_ylabel(f"Amplitude of $a_{{{k + 1}}}$")
        ax.set_title(f"Global mode {k + 1} "
                     f"({100 * result.basis.energy_frac[k]:.1f}% of the "
                     "pooled energy)", fontsize=10)
        ax.grid(alpha=.8, zorder=0)

    axes[0, 0].legend(handles=[
        Line2D([], [], color="r", ls="--", lw=1,
               label=f"Forcing frequency and harmonics "
                     f"({f_forcing:.3f} Hz)"),
        Line2D([], [], marker="o", ls="", ms=4, color="gray", mec="k",
               mew=.6, label="Dominant peak of each simulation")],
        fontsize=7, loc="upper right")
    axes[-1, 0].set_xlabel("Frequency [Hz]")
    fig.colorbar(mappable, ax=axes.ravel().tolist(),
                 label=parameter_label(result.parameter))
    return fig
