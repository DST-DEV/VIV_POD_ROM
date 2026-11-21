"""The figures of a POD run: a catalogue and the code that saves it.

Every figure is a function ``FigureContext -> Figure`` registered under its
file name (the number gives the order); the machinery is that of
:mod:`viv_rom.figures`. Adding a figure means adding one decorated function;
neither the pipeline nor the writer changes::

    @register_figure("12_my_figure", when=lambda ctx: ctx.result.power)
    def _my_figure(ctx):
        return my_plot(ctx.result)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from viv_rom.domain.frames import frame_modeshapes
from viv_rom.domain.motion import ForcedMotion
from viv_rom.figures import FigureCatalogue
from viv_rom.pod import plotting
from viv_rom.pod.config import PODConfig
from viv_rom.pod.results import PODAnalysisResult


@dataclass(frozen=True, eq=False)
class FigureContext:
    """What the figures may draw on: the result and the few settings of the
    run that affect the drawing.

    ``mode_shapes`` are the forced-motion shapes in the components of the
    frame of the analysis (``None``: those of the blade frame).
    """
    result: PODAnalysisResult
    motion: ForcedMotion
    n_modes_show: int
    f_forcing: float
    mode_shapes: tuple[np.ndarray, np.ndarray] | None = None

    @classmethod
    def from_config(cls, result: PODAnalysisResult, config: PODConfig
                    ) -> "FigureContext":
        return cls(result=result, motion=config.motion,
                   n_modes_show=config.n_modes_show,
                   f_forcing=config.f_forcing,
                   mode_shapes=frame_modeshapes(
                       config.frame_instance(), config.motion, result.y,
                       config.f_forcing))


_CATALOGUE: FigureCatalogue[FigureContext] = FigureCatalogue()
register_figure = _CATALOGUE.register


def available_figures() -> tuple[str, ...]:
    """Names of all registered figures, in file order."""
    return _CATALOGUE.names()


def make_figures(ctx: FigureContext):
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
    return plotting.plot_energy_spectrum(ctx.result.pod)


@register_figure("02_spatial_modes")
def _spatial_modes(ctx: FigureContext) -> Figure:
    r = ctx.result
    return plotting.plot_spatial_modes(
        y=r.y, pod=r.pod, field_info=r.field_info, motion=ctx.motion,
        n_show=ctx.n_modes_show,
        normalization=r.preprocessing.normalization_names,
        shapes=ctx.mode_shapes)


@register_figure("03_temporal_coefficients")
def _temporal_coefficients(ctx: FigureContext) -> Figure:
    r = ctx.result
    return plotting.plot_temporal_coefficients(
        t=r.t, pod=r.pod, dt=r.dt, f_forcing=ctx.f_forcing,
        n_show=ctx.n_modes_show)


@register_figure("04_reconstruction_check")
def _reconstruction_check(ctx: FigureContext) -> Figure:
    r = ctx.result
    return plotting.plot_reconstruction(
        y=r.y, t=r.t, D_full=r.field, reconstruct=r.reconstruct,
        field_info=r.field_info, station=r.station_index)


@register_figure("05_force_orbit",
                 when=lambda ctx: ctx.result.field_info.kind == "combined")
def _force_orbit(ctx: FigureContext) -> Figure:
    r = ctx.result
    first, second = r.field_info.split(r.field)   # in the analysis frame
    return plotting.plot_force_orbit(
        t=r.t, Fx=first, Fz=second, reconstruct=r.reconstruct,
        field_info=r.field_info, station=r.station_index,
        r_values=(2, 4, r.n_required))


@register_figure("06_power_vs_mode1",
                 when=lambda ctx: ctx.result.power is not None)
def _power_vs_mode1(ctx: FigureContext) -> Figure:
    r = ctx.result
    return plotting.plot_power_vs_mode1(t=r.t, pod=r.pod, power=r.power)


@register_figure("07_power_sectional",
                 when=lambda ctx: ctx.result.power is not None)
def _power_sectional(ctx: FigureContext) -> Figure:
    return plotting.plot_sectional_energy(y=ctx.result.y,
                                          power=ctx.result.power)


@register_figure("08_mode_energy_injection",
                 when=lambda ctx: ctx.result.energy is not None)
def _mode_energy_injection(ctx: FigureContext) -> Figure:
    return plotting.plot_mode_energy_injection(ctx.result.energy,
                                               n_show=ctx.n_modes_show)


@register_figure("09_energy_reconstruction_error",
                 when=lambda ctx: ctx.result.energy is not None)
def _energy_reconstruction_error(ctx: FigureContext) -> Figure:
    return plotting.plot_energy_reconstruction_error(ctx.result.energy)


@register_figure("10_harmonic_phase",
                 when=lambda ctx: ctx.result.phases is not None)
def _harmonic_phase(ctx: FigureContext) -> Figure:
    return plotting.plot_harmonic_phases(ctx.result.phases)


@register_figure("11_force_reconstruction_error",
                 when=lambda ctx: ctx.result.force is not None)
def _force_reconstruction_error(ctx: FigureContext) -> Figure:
    return plotting.plot_force_reconstruction_error(
        ctx.result.force, n_show=max(20, ctx.result.n_required + 5))
