"""A catalogue of figures and the code that saves it (shared by all methods).

A method owns one :class:`FigureCatalogue` for its own *context* type (the
results and the few settings that affect the drawing). Every figure is a
function ``context -> Figure`` registered under its file name (the number
gives the order); :meth:`FigureCatalogue.save` writes every registered figure
whose ``when`` condition holds. Adding a figure therefore means adding one
decorated function: neither the pipeline nor the writer changes::

    @register_figure("10_my_figure", when=lambda ctx: ctx.result.x is not None)
    def _my_figure(ctx):
        return my_plot(ctx.result)

Some methods have one figure per component of the run, and the components are
only known when the run is made. They register a *series*, a function that
yields ``(file name, figure)`` pairs::

    @register_series("03_spectrogram")
    def _spectrograms(ctx):
        for key, data in ctx.components.items():
            yield f"03_spectrogram_{key}", my_plot(data)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Generic, Iterable, Iterator, TypeVar

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from viv_rom.registry import Registry

C = TypeVar("C")


@dataclass(frozen=True)
class FigureSpec(Generic[C]):
    """A registered figure: how to draw it and when it applies."""
    name: str
    build: Callable[[C], Figure]
    when: Callable[[C], bool]

    def draw(self, ctx: C) -> Iterator[tuple[str, Figure]]:
        yield self.name, self.build(ctx)


@dataclass(frozen=True)
class FigureSeriesSpec(Generic[C]):
    """A registered series: how to draw its figures and when it applies.

    ``build(ctx)`` yields ``(file name, figure)`` pairs. ``name`` only
    orders the series among the other figures.
    """
    name: str
    build: Callable[[C], Iterable[tuple[str, Figure]]]
    when: Callable[[C], bool]

    def draw(self, ctx: C) -> Iterator[tuple[str, Figure]]:
        yield from self.build(ctx)


def save_figure(fig: Figure, output_dir: Path, name: str, dpi: int = 150
                ) -> Path:
    """Save ``fig`` as ``name.png`` and ``name.svg`` and close it.

    Returns the PNG path.
    """
    output_dir = Path(output_dir)
    path = output_dir / (name + ".png")
    fig.savefig(path, dpi=dpi)
    fig.savefig(output_dir / (name + ".svg"))
    plt.close(fig)
    return path


class FigureCatalogue(Generic[C]):
    """The figures of one method, drawn from a context of type ``C``."""

    def __init__(self):
        self._figures: Registry[FigureSpec[C] | FigureSeriesSpec[C]] = \
            Registry("figure")

    def register(self, name: str, *,
                 when: Callable[[C], bool] | None = None):
        """Decorator registering ``build(ctx) -> Figure`` as figure ``name``.

        ``when(ctx)`` decides whether the figure is made for this run
        (default: always).
        """
        def decorator(build):
            self._figures.add(name, FigureSpec(name, build,
                                               when or _always))
            return build
        return decorator

    def register_series(self, name: str, *,
                        when: Callable[[C], bool] | None = None):
        """Decorator registering ``build(ctx) -> (file name, Figure) pairs``
        as the series ``name`` (one figure per component of the run, say).

        The pairs are drawn lazily, one at a time. ``when(ctx)`` decides
        whether the series is made for this run (default: always).
        """
        def decorator(build):
            self._figures.add(name, FigureSeriesSpec(name, build,
                                                     when or _always))
            return build
        return decorator

    def names(self) -> tuple[str, ...]:
        """Names of all registered figures (a series under its own name), in
        file order."""
        return tuple(sorted(self._figures.names()))

    def make(self, ctx: C) -> Iterator[tuple[str, Figure]]:
        """Draw the applicable figures one at a time (the caller closes
        each)."""
        for name in self.names():
            spec = self._figures.get(name)
            if spec.when(ctx):
                yield from spec.draw(ctx)

    def save(self, ctx: C, output_dir: Path, dpi: int = 150) -> list[Path]:
        """Save every applicable figure as PNG and SVG in ``output_dir``.

        Returns the PNG paths.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        return [save_figure(fig, output_dir, name, dpi)
                for name, fig in self.make(ctx)]


def _always(ctx) -> bool:
    return True
