"""The figures of a global POD run: a catalogue and the code that saves it.

Every figure is a function ``FigureContext -> Figure`` registered under its
file name (the number gives the order). The machinery is that of
:mod:`viv_rom.figures`. :func:`save_figures` writes every registered figure
whose ``when`` condition holds, so adding a figure means adding one decorated
function. Neither the pipeline nor this module's writer changes::

    @register_figure("10_my_figure",
                     when=lambda ctx: ctx.result.angles is not None)
    def _my_figure(ctx):
        return my_plot(ctx.result)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from matplotlib.figure import Figure

from viv_rom.domain.frames import frame_modeshapes
from viv_rom.domain.motion import ForcedMotion
from viv_rom.figures import FigureCatalogue, FigureSpec
from viv_rom.gpod import plotting
from viv_rom.gpod.comparison import mode_count_criteria
from viv_rom.gpod.config import GlobalPODConfig
from viv_rom.gpod.results import GlobalPODResult, LeaveOneOutResult
from viv_rom.pod import plotting as pod_plotting

__all__ = ["FigureContext", "FigureSpec", "available_figures",
           "make_figures", "register_figure", "save_figures"]


@dataclass(frozen=True, eq=False)
class FigureContext:
    """What the figures may draw on: the results and the few settings of the
    run that affect the drawing.

    ``mode_shapes`` are the forced-motion shapes in the components of the
    analysis frame, for the case of ``config.base`` (``None``: those of the
    blade frame). ``energy_metrics`` are the energy-injection metrics of the
    "modes required" comparison (``None``: all that were analysed).
    """
    result: GlobalPODResult
    loo: LeaveOneOutResult | None
    motion: ForcedMotion
    n_modes_show: int
    f_forcing: float
    mode_shapes: tuple[np.ndarray, np.ndarray] | None = None
    energy_metrics: tuple[str, ...] | None = None

    @classmethod
    def from_config(cls, result: GlobalPODResult, config: GlobalPODConfig,
                    loo: LeaveOneOutResult | None = None) -> "FigureContext":
        base = config.base
        return cls(result=result, loo=loo, motion=base.motion,
                   n_modes_show=base.n_modes_show, f_forcing=base.f_forcing,
                   mode_shapes=frame_modeshapes(
                       base.frame_instance(), base.motion, result.y,
                       base.f_forcing),
                   energy_metrics=config.energy_comparison_metrics)


_CATALOGUE: FigureCatalogue[FigureContext] = FigureCatalogue()
register_figure = _CATALOGUE.register


def available_figures() -> tuple[str, ...]:
    """Names of all registered figures, in file order."""
    return _CATALOGUE.names()


def make_figures(ctx: FigureContext) -> Iterator[tuple[str, Figure]]:
    """Draw the applicable figures one at a time (the caller closes each)."""
    return _CATALOGUE.make(ctx)


def save_figures(ctx: FigureContext, output_dir: Path, dpi: int = 150
                 ) -> list[Path]:
    """Save every applicable figure as PNG and SVG in ``output_dir``.

    Returns the PNG paths.
    """
    return _CATALOGUE.save(ctx, output_dir, dpi)


# =============================================================================
# The built-in figures
# =============================================================================
@register_figure("01_energy_spectrum")
def _energy_spectrum(ctx: FigureContext) -> Figure:
    return pod_plotting.plot_energy_spectrum(ctx.result.basis)


@register_figure("02_spatial_modes")
def _spatial_modes(ctx: FigureContext) -> Figure:
    r = ctx.result
    return pod_plotting.plot_spatial_modes(
        y=r.y, pod=r.basis, field_info=r.field_info, motion=ctx.motion,
        n_show=ctx.n_modes_show, normalization=r.normalization_names,
        shapes=ctx.mode_shapes)


@register_figure("03_reconstruction_error")
def _reconstruction_error(ctx: FigureContext) -> Figure:
    return plotting.plot_error_curves(ctx.result, ctx.loo)


@register_figure("04_modes_required")
def _modes_required(ctx: FigureContext) -> Figure:
    return plotting.plot_modes_required(
        ctx.result, ctx.loo,
        mode_count_criteria(ctx.result, ctx.loo, ctx.energy_metrics))


@register_figure("05_mode_share")
def _mode_share(ctx: FigureContext) -> Figure:
    return plotting.plot_mode_share(ctx.result)


@register_figure("06_subspace_angles",
                 when=lambda ctx: ctx.result.angles is not None)
def _subspace_angles(ctx: FigureContext) -> Figure:
    return plotting.plot_subspace_angles(ctx.result.angles,
                                         ctx.result.parameter)


@register_figure("07_mode_energy_injection",
                 when=lambda ctx: any(c.energy is not None
                                      for c in ctx.result.cases))
def _mode_injection(ctx: FigureContext) -> Figure:
    return plotting.plot_mode_injection(ctx.result, ctx.n_modes_show)


@register_figure("08_harmonic_response",
                 when=lambda ctx: any(c.phases is not None
                                      for c in ctx.result.cases))
def _harmonic_response(ctx: FigureContext) -> Figure:
    return plotting.plot_harmonic_response(ctx.result)


@register_figure("09_temporal_spectra")
def _temporal_spectra(ctx: FigureContext) -> Figure:
    return plotting.plot_temporal_spectra(ctx.result,
                                          n_show=ctx.n_modes_show,
                                          f_forcing=ctx.f_forcing)


@register_figure("10_mode_ownership")
def _mode_ownership(ctx: FigureContext) -> Figure:
    return plotting.plot_mode_ownership(ctx.result, ctx.n_modes_show)
