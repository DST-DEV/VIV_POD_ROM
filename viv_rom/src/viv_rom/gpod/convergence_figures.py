"""The figures of a convergence run: a catalogue and the code that saves it.

Same mechanism as :mod:`viv_rom.gpod.figures`: every figure is a function
``ConvergenceFigureContext -> Figure`` registered under its file name::

    @register_figure("05_my_figure")
    def _my_figure(ctx):
        return my_plot(ctx.result)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from matplotlib.figure import Figure

from viv_rom.figures import FigureCatalogue
from viv_rom.gpod import convergence_plotting as plotting
from viv_rom.gpod.convergence import ConvergenceResult

__all__ = ["ConvergenceFigureContext", "available_figures", "make_figures",
           "register_figure", "save_figures"]


@dataclass(frozen=True, eq=False)
class ConvergenceFigureContext:
    """What the figures may draw on."""
    result: ConvergenceResult


_CATALOGUE: FigureCatalogue[ConvergenceFigureContext] = FigureCatalogue()
register_figure = _CATALOGUE.register


def available_figures() -> tuple[str, ...]:
    """Names of all registered figures, in file order."""
    return _CATALOGUE.names()


def make_figures(ctx: ConvergenceFigureContext
                 ) -> Iterator[tuple[str, Figure]]:
    """Draw the applicable figures one at a time (the caller closes each)."""
    return _CATALOGUE.make(ctx)


def save_figures(ctx: ConvergenceFigureContext, output_dir: Path,
                 dpi: int = 150) -> list[Path]:
    """Save every applicable figure as PNG and SVG in ``output_dir``.

    Returns the PNG paths.
    """
    return _CATALOGUE.save(ctx, output_dir, dpi)


@register_figure("01_modes_vs_cases")
def _modes_vs_cases(ctx: ConvergenceFigureContext) -> Figure:
    return plotting.plot_modes_vs_cases(ctx.result)


@register_figure("02_unseen_error")
def _unseen_error(ctx: ConvergenceFigureContext) -> Figure:
    return plotting.plot_unseen_error(ctx.result)


@register_figure("03_error_map")
def _error_map(ctx: ConvergenceFigureContext) -> Figure:
    return plotting.plot_error_map(ctx.result)


@register_figure("04_greedy_path",
                 when=lambda ctx: len(ctx.result.steps) > 1)
def _greedy_path(ctx: ConvergenceFigureContext) -> Figure:
    return plotting.plot_greedy_path(ctx.result)
