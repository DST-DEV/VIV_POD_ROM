"""The figures of a spectral run: a catalogue and the code that saves it.

Every figure is a function ``FigureContext -> Figure`` registered under its
file name (the number gives the order); the machinery is that of
:mod:`viv_rom.figures`. A figure function makes the spectral estimates it
shows (with :mod:`viv_rom.spectral.core`) and hands them to a drawing
function of :mod:`viv_rom.spectral.plotting`. Adding a figure means adding one
decorated function; neither the pipeline nor the writer changes::

    @register_figure("08_my_figure",
                     when=lambda ctx: ctx.result.cycle_energy is not None)
    def _my_figure(ctx):
        return my_plot(ctx.result.cycle_energy)

The spectrograms are a *series* (:func:`register_series`): there is one for
every component of the force frame, and the frame is only known for a run.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

import numpy as np
from matplotlib.figure import Figure

from viv_rom.figures import FigureCatalogue
from viv_rom.spectral import plotting
from viv_rom.spectral.config import SpectralConfig
from viv_rom.spectral.core import (compute_psd, compute_spanwise_amplitude,
                                   compute_spanwise_phase,
                                   compute_spanwise_psd, compute_spectrogram,
                                   integrate_over_span, select_components)
from viv_rom.spectral.results import SpectralAnalysisResult

__all__ = ["FigureContext", "FigureOptions", "available_figures",
           "make_figures", "register_figure", "register_series",
           "save_figures"]


@dataclass(frozen=True)
class FigureOptions:
    """The settings of a run that only affect the drawing.

    Attributes
    ----------
    n_harmonics : int
        Harmonics of the forcing frequency that are marked (and, +1, the
        highest frequency shown).
    nperseg, noverlap : int, optional
        Welch settings of the PSD figures and the amplitude map.
    spectrogram_nperseg : int, optional
        Segment length of the spectrogram.
    phase_mask_threshold_db : float, optional
        Phase is masked this many dB below the panel peak (``None``: not).
    spanwise_map, amplitude_map, phase_map, spectrogram : bool
        Whether those figures are made.
    """
    n_harmonics: int = 6
    nperseg: int | None = None
    noverlap: int | None = None
    spectrogram_nperseg: int | None = None
    phase_mask_threshold_db: float | None = -30.0
    spanwise_map: bool = True
    amplitude_map: bool = True
    phase_map: bool = True
    spectrogram: bool = True

    @classmethod
    def from_config(cls, config: SpectralConfig) -> "FigureOptions":
        return cls(
            n_harmonics=config.n_harmonics, nperseg=config.nperseg,
            noverlap=config.noverlap,
            spectrogram_nperseg=config.spectrogram_nperseg,
            phase_mask_threshold_db=config.phase_mask_threshold_db,
            spanwise_map=config.do_spanwise_map,
            amplitude_map=config.do_spanwise_amplitude_map,
            phase_map=config.do_spanwise_phase_map,
            spectrogram=config.do_spectrogram)


@dataclass(frozen=True, eq=False)
class FigureContext:
    """What the figures may draw on: the result, the forces in the analysis
    frame and the few settings of the run that affect the drawing.

    Attributes
    ----------
    result : SpectralAnalysisResult
    components : dict of {str: ndarray}
        The analysed components (``config.field``), ``(n_stations, n_steps)``.
    all_components : dict of {str: ndarray}
        All components of the frame.
    field : str
        ``config.field``.
    f_forcing : float
    options : FigureOptions
    """
    result: SpectralAnalysisResult
    components: Mapping[str, np.ndarray]
    all_components: Mapping[str, np.ndarray]
    field: str
    f_forcing: float
    options: FigureOptions

    @classmethod
    def from_config(cls, result: SpectralAnalysisResult,
                    config: SpectralConfig) -> "FigureContext":
        """Needs the raw force field of ``result``."""
        all_components = result.components("both")
        return cls(result=result,
                   components=select_components(config.field,
                                                all_components),
                   all_components=all_components, field=config.field,
                   f_forcing=config.f_forcing,
                   options=FigureOptions.from_config(config))

    @property
    def dt(self) -> float:
        return self.result.t[1] - self.result.t[0]

    @property
    def labels(self) -> Mapping[str, str]:
        return self.result.frame.labels


_CATALOGUE: FigureCatalogue[FigureContext] = FigureCatalogue()
register_figure = _CATALOGUE.register
register_series = _CATALOGUE.register_series


def available_figures() -> tuple[str, ...]:
    """Names of all registered figures, in file order (a series under its
    own name)."""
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
@register_figure("01_station_psd")
def _station_psd(ctx: FigureContext) -> Figure:
    r, o = ctx.result, ctx.options
    spectra = {key: [compute_psd(data[st, :], dt=ctx.dt, nperseg=o.nperseg,
                                 noverlap=o.noverlap)
                     for st in r.station_idxs]
               for key, data in ctx.components.items()}
    return plotting.plot_station_psd(r.y, r.station_idxs, spectra,
                                     ctx.f_forcing, o.n_harmonics,
                                     ctx.labels)


@register_figure("02_spanwise_psd_map",
                 when=lambda ctx: ctx.options.spanwise_map)
def _spanwise_psd_map(ctx: FigureContext) -> Figure:
    o = ctx.options
    maps = {key: compute_spanwise_psd(data, dt=ctx.dt, nperseg=o.nperseg,
                                      noverlap=o.noverlap)
            for key, data in ctx.components.items()}
    return plotting.plot_spanwise_map(ctx.result.y, maps, ctx.f_forcing,
                                      o.n_harmonics, ctx.labels)


@register_figure("03_spanwise_amplitude_map",
                 when=lambda ctx: ctx.options.amplitude_map)
def _spanwise_amplitude_map(ctx: FigureContext) -> Figure:
    o = ctx.options
    maps = {key: compute_spanwise_amplitude(data, dt=ctx.dt,
                                            nperseg=o.nperseg,
                                            noverlap=o.noverlap)
            for key, data in ctx.components.items()}
    return plotting.plot_spanwise_amplitude_map(
        ctx.result.y, maps, ctx.f_forcing, o.n_harmonics, ctx.labels)


@register_figure("03_spanwise_phase_map",
                 when=lambda ctx: ctx.options.phase_map)
def _spanwise_phase_map(ctx: FigureContext) -> Figure:
    o = ctx.options
    maps = {key: compute_spanwise_phase(data, ctx.dt)
            for key, data in ctx.components.items()}
    return plotting.plot_spanwise_phase_map(
        ctx.result.y, maps, ctx.f_forcing, o.n_harmonics,
        o.phase_mask_threshold_db, ctx.labels)


@register_series("03_spectrogram", when=lambda ctx: ctx.options.spectrogram)
def _spectrograms(ctx: FigureContext) -> Iterator[tuple[str, Figure]]:
    # The frame's first component is always shown, the second additionally
    # when both are analysed.
    r, o = ctx.result, ctx.options
    keys = list(ctx.all_components)
    for key in keys if ctx.field == "both" else keys[:1]:
        times, freqs, Sxx = compute_spectrogram(
            r.t, integrate_over_span(r.y, ctx.all_components[key]),
            o.spectrogram_nperseg)
        yield f"03_spectrogram_{key}", plotting.plot_spectrogram(
            times, freqs, Sxx, ctx.f_forcing, o.n_harmonics,
            title="Spectrogram of span-integrated "
                  f"{ctx.labels.get(key, key)}")


@register_figure("04_frequency_sweep",
                 when=lambda ctx: ctx.result.sweep is not None
                 and len(ctx.result.sweep.wind_speeds) > 0)
def _frequency_sweep(ctx: FigureContext) -> Figure:
    sweep = ctx.result.sweep
    return plotting.plot_frequency_sweep(sweep.wind_speeds, sweep.f_dom,
                                         ctx.f_forcing)


@register_figure("05_forcing_response",
                 when=lambda ctx: ctx.result.forcing_response is not None)
def _forcing_response(ctx: FigureContext) -> Figure:
    return plotting.plot_forcing_response(ctx.result.forcing_response,
                                          harmonic=1, labels=ctx.labels)


@register_figure("06_cycle_energy",
                 when=lambda ctx: ctx.result.cycle_energy is not None)
def _cycle_energy(ctx: FigureContext) -> Figure:
    return plotting.plot_cycle_energy(ctx.result.cycle_energy,
                                      ctx.result.station_idxs)


@register_figure("07_shedding_frequency",
                 when=lambda ctx: ctx.result.shedding is not None)
def _shedding_frequency(ctx: FigureContext) -> Figure:
    return plotting.plot_shedding_frequency(ctx.result.shedding)
