"""Spectral proper orthogonal decomposition (SPOD) of the sectional forces.

Layers, from the inside out (each depends only on the ones before it)::

    weights, blocks, core, content,       the numerics
    locking, injection
    config                                what to analyse
    snapshots                             preparing a simulation (the POD's)
    results                               result container
    analysis                              the SPOD of one simulation
    report, plotting                      text and figures drawn from results
    figures, pipeline                     figure catalogue; end-to-end run

Only light, numpy/scipy names are imported eagerly; the pipeline and the
figure catalogue (and with them matplotlib) are loaded on first access of
``analyse``, ``run``, ``write_figures``, ``register_figure``,
``available_figures`` or ``FigureContext``.
"""
from viv_rom.spod.analysis import (AnalysisOptions, ContentOptions,
                                   InjectionOptions, analyse_snapshots)
from viv_rom.spod.blocks import (FourierBlocks, SegmentOptions, SegmentSpec,
                                 fourier_blocks)
from viv_rom.spod.config import SPODConfig
from viv_rom.spod.content import (HarmonicContent, SpectralPeaks,
                                  harmonic_content, spectral_peaks)
from viv_rom.spod.core import SPODResult, compute_spod
from viv_rom.spod.injection import SPODInjection, spod_injection
from viv_rom.spod.locking import PhaseLockedResponse, phase_locked_response
from viv_rom.spod.report import fundamental_mode_lines
from viv_rom.spod.results import SPODAnalysisResult
from viv_rom.spod.snapshots import CaseLoader, Snapshots, build_snapshots
from viv_rom.spod.weights import (InnerProduct, available_inner_products,
                                  make_inner_product, register_inner_product)

__all__ = ["SPODConfig", "SegmentSpec", "SegmentOptions", "FourierBlocks",
           "fourier_blocks", "SPODResult", "compute_spod", "InnerProduct",
           "available_inner_products", "make_inner_product",
           "register_inner_product", "HarmonicContent", "SpectralPeaks",
           "harmonic_content", "spectral_peaks", "fundamental_mode_lines",
           "PhaseLockedResponse", "phase_locked_response", "SPODInjection",
           "spod_injection", "CaseLoader", "Snapshots", "build_snapshots",
           "SPODAnalysisResult", "AnalysisOptions", "ContentOptions",
           "InjectionOptions", "analyse_snapshots",
           "analyse", "run", "write_figures", "FigureContext",
           "register_figure", "available_figures"]

_LAZY = {"analyse": "pipeline", "run": "pipeline",
         "write_figures": "pipeline", "FigureContext": "figures",
         "register_figure": "figures", "available_figures": "figures"}


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module
        return getattr(import_module(f"viv_rom.spod.{_LAZY[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
