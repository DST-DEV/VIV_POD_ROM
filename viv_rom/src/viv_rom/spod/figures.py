"""The figures of an SPOD run: a catalogue and the code that saves it.

Every figure is a function ``FigureContext -> Figure`` registered under its
file name (the number gives the order). The machinery is that of
:mod:`viv_rom.figures`. Adding a figure means adding one decorated function;
neither the pipeline nor the writer changes::

    @register_figure("06_my_figure",
                     when=lambda ctx: ctx.result.injection is not None)
    def _my_figure(ctx):
        return my_plot(ctx.result.injection)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from matplotlib.figure import Figure

from viv_rom.domain.motion import ForcedMotion
from viv_rom.figures import FigureCatalogue
from viv_rom.spod import plotting
from viv_rom.spod.config import SPODConfig
from viv_rom.spod.results import SPODAnalysisResult

__all__ = ["FigureContext", "available_figures", "make_figures",
           "register_figure", "save_figures"]


@dataclass(frozen=True, eq=False)
class FigureContext:
    """What the figures may draw on: the result and the few settings of the
    run that affect the drawing."""
    result: SPODAnalysisResult
    motion: ForcedMotion
    n_modes_show: int
    n_harmonics: int
    f_forcing: float

    @classmethod
    def from_config(cls, result: SPODAnalysisResult, config: SPODConfig
                    ) -> "FigureContext":
        return cls(result=result, motion=config.motion,
                   n_modes_show=config.n_modes_show,
                   n_harmonics=config.n_harmonics,
                   f_forcing=config.f_forcing)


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
@register_figure("01_eigenvalue_spectrum")
def _eigenvalue_spectrum(ctx: FigureContext) -> Figure:
    return plotting.plot_eigenvalue_spectrum(
        ctx.result.spod, ctx.f_forcing, ctx.n_harmonics, ctx.n_modes_show)


@register_figure("02_harmonic_modal_content")
def _harmonic_modal_content(ctx: FigureContext) -> Figure:
    return plotting.plot_harmonic_modal_content(ctx.result.content,
                                                ctx.result.locked)


@register_figure("03_leading_mode_map")
def _leading_mode_map(ctx: FigureContext) -> Figure:
    r = ctx.result
    return plotting.plot_leading_mode_map(
        r.spod, r.y, r.field_info, ctx.f_forcing, ctx.n_harmonics,
        r.preprocessing.scaling.factors)


@register_figure("04_locked_modes")
def _locked_modes(ctx: FigureContext) -> Figure:
    r = ctx.result
    return plotting.plot_locked_modes(
        r.y, r.locked_physical, r.field_info, ctx.motion,
        r.locked.fundamental_mode_share, ctx.n_modes_show)


@register_figure("05_injection",
                 when=lambda ctx: ctx.result.injection is not None)
def _injection(ctx: FigureContext) -> Figure:
    return plotting.plot_injection(ctx.result.injection)
