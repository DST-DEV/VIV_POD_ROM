"""The figures of a global POD run: a catalogue and the code that saves it.

Every figure is a function ``FigureContext -> Figure`` registered under its
file name (the number gives the order). :func:`save_figures` writes every
registered figure whose ``when`` condition holds, so adding a figure means
adding one decorated function. Neither the pipeline nor this module's writer
changes::

    @register_figure("10_my_figure",
                     when=lambda ctx: ctx.result.angles is not None)
    def _my_figure(ctx):
        return my_plot(ctx.result)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from viv_rom.domain.motion import ForcedMotion
from viv_rom.gpod import plotting
from viv_rom.gpod.config import GlobalPODConfig
from viv_rom.gpod.registry import Registry
from viv_rom.gpod.results import GlobalPODResult, LeaveOneOutResult
from viv_rom.pod import plotting as pod_plotting


@dataclass(frozen=True, eq=False)
class FigureContext:
    """What the figures may draw on: the results and the few settings of the
    run that affect the drawing."""
    result: GlobalPODResult
    loo: LeaveOneOutResult | None
    motion: ForcedMotion
    n_modes_show: int
    f_forcing: float

    @classmethod
    def from_config(cls, result: GlobalPODResult, config: GlobalPODConfig,
                    loo: LeaveOneOutResult | None = None) -> "FigureContext":
        base = config.base
        return cls(result=result, loo=loo, motion=base.motion,
                   n_modes_show=base.n_modes_show, f_forcing=base.f_forcing)


@dataclass(frozen=True)
class FigureSpec:
    """A registered figure: how to draw it and when it applies."""
    name: str
    build: Callable[[FigureContext], Figure]
    when: Callable[[FigureContext], bool]


_FIGURES: Registry[FigureSpec] = Registry("figure")


def _always(ctx: FigureContext) -> bool:
    return True


def register_figure(name: str, *,
                    when: Callable[[FigureContext], bool] | None = None):
    """Decorator registering ``build(ctx) -> Figure`` as figure ``name``.

    ``when(ctx)`` decides whether the figure is made for this run (default:
    always).
    """
    def decorator(build):
        _FIGURES.add(name, FigureSpec(name, build, when or _always))
        return build
    return decorator


def available_figures() -> tuple[str, ...]:
    """Names of all registered figures, in file order."""
    return tuple(sorted(_FIGURES.names()))


def make_figures(ctx: FigureContext) -> Iterator[tuple[str, Figure]]:
    """Draw the applicable figures one at a time (the caller closes each)."""
    for name in available_figures():
        spec = _FIGURES.get(name)
        if spec.when(ctx):
            yield name, spec.build(ctx)


def save_figures(ctx: FigureContext, output_dir: Path, dpi: int = 150
                 ) -> list[Path]:
    """Save every applicable figure as PNG and SVG in ``output_dir``.

    Returns the PNG paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fig in make_figures(ctx):
        path = output_dir / (name + ".png")
        fig.savefig(path, dpi=dpi)
        fig.savefig(output_dir / (name + ".svg"))
        plt.close(fig)
        paths.append(path)
    return paths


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
        n_show=ctx.n_modes_show, normalization=r.normalization_names)


@register_figure("03_reconstruction_error")
def _reconstruction_error(ctx: FigureContext) -> Figure:
    return plotting.plot_error_curves(ctx.result, ctx.loo)


@register_figure("04_modes_required")
def _modes_required(ctx: FigureContext) -> Figure:
    return plotting.plot_modes_required(ctx.result, ctx.loo)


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
