"""Spectral analysis (PSD, phase, spectrogram, lock-in sweep).

Layers, from the inside out (each depends only on the ones before it)::

    core, forcing_response, cycle_energy, shedding, sweep   the numerics
    config                                what to analyse
    snapshots                             preparing a simulation
    results                               result container
    analysis                              the analyses of one simulation
    report, plotting                      text and figures drawn from results
    figures, pipeline                     figure catalogue; end-to-end run

Only light, numpy/scipy names are imported eagerly; the pipeline and the
figure catalogue (and with them matplotlib) are loaded on first access of
``analyse``, ``run``, ``write_figures``, ``register_figure``,
``register_series``, ``available_figures`` or ``FigureContext``.
"""
from viv_rom.spectral.analysis import (AnalysisOptions, CycleEnergyOptions,
                                       ResponseOptions, SheddingOptions,
                                       SweepOptions, analyse_snapshots)
from viv_rom.spectral.config import SpectralConfig
from viv_rom.spectral.core import (compute_psd, compute_spanwise_amplitude,
                                   compute_spanwise_phase,
                                   compute_spanwise_psd, compute_spectrogram,
                                   dominant_peaks,
                                   integrate_over_span, peak_frequency)
from viv_rom.spectral.cycle_energy import (CycleEnergy, CycleStatistics,
                                           cycle_energy_analysis,
                                           cycle_statistics,
                                           per_cycle_integral)
from viv_rom.spectral.forcing_response import (ForcingResponse,
                                               forcing_frequency_response)
from viv_rom.spectral.results import SpectralAnalysisResult
from viv_rom.spectral.shedding import (SheddingFrequencies,
                                       shedding_frequencies)
from viv_rom.spectral.snapshots import (CaseLoader, Snapshots,
                                        build_snapshots, station_indices)
from viv_rom.spectral.sweep import SweepResult, frequency_sweep

__all__ = ["SpectralConfig", "compute_psd", "compute_spanwise_psd",
           "compute_spanwise_phase", "compute_spanwise_amplitude",
           "compute_spectrogram",
           "dominant_peaks", "peak_frequency",
           "integrate_over_span",
           "SweepResult", "frequency_sweep",
           "SheddingFrequencies", "shedding_frequencies",
           "ForcingResponse", "forcing_frequency_response",
           "CycleEnergy", "CycleStatistics", "cycle_energy_analysis",
           "cycle_statistics", "per_cycle_integral",
           "CaseLoader", "Snapshots", "build_snapshots", "station_indices",
           "SpectralAnalysisResult", "AnalysisOptions", "SweepOptions",
           "ResponseOptions", "CycleEnergyOptions", "SheddingOptions",
           "analyse_snapshots",
           "analyse", "run", "write_figures", "FigureContext",
           "register_figure", "register_series", "available_figures"]

_LAZY = {"analyse": "pipeline", "run": "pipeline",
         "write_figures": "pipeline", "FigureContext": "figures",
         "register_figure": "figures", "register_series": "figures",
         "available_figures": "figures"}


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module
        return getattr(import_module(f"viv_rom.spectral.{_LAZY[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
