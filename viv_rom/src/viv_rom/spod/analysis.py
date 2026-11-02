"""SPOD of one simulation: the estimates and what they need.

Typical use (see :mod:`viv_rom.spod.pipeline` for the file-loading wrapper)::

    snapshots = build_snapshots(force_file, config)
    result = analyse_snapshots(snapshots)
    result.spod.mode_fractions()[result.content.bins]

Each step is a function of the snapshots (or of earlier results) and exactly
the options it needs (:class:`~viv_rom.spod.blocks.SegmentOptions`,
:class:`ContentOptions`, :class:`InjectionOptions`), never of the whole run
configuration. :class:`AnalysisOptions` bundles them; ``None`` switches the
optional energy injection off. The container returned lives in
:mod:`viv_rom.spod.results`. The numerics are those of
:mod:`~viv_rom.spod.blocks`, :mod:`~viv_rom.spod.core`,
:mod:`~viv_rom.spod.content`, :mod:`~viv_rom.spod.locking` and
:mod:`~viv_rom.spod.injection`; this module wires them to the snapshots. It
does no I/O.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from viv_rom.pod.preprocessing import Preprocessing, preprocess
from viv_rom.reporting import log_record
from viv_rom.spod.blocks import FourierBlocks, SegmentOptions, fourier_blocks
from viv_rom.spod.config import SPODConfig
from viv_rom.spod.content import (HarmonicContent, SpectralPeaks,
                                  harmonic_content, spectral_peaks)
from viv_rom.spod.core import (SPODResult, compute_spod,
                               weighted_mean_square)
from viv_rom.spod.injection import SPODInjection, spod_injection
from viv_rom.spod.locking import PhaseLockedResponse, phase_locked_response
from viv_rom.spod.results import SPODAnalysisResult
from viv_rom.spod.snapshots import Snapshots
from viv_rom.spod.weights import InnerProduct, make_inner_product

__all__ = ["AnalysisOptions", "ContentOptions", "HarmonicContent",
           "InjectionOptions", "SPODAnalysisResult", "SegmentOptions",
           "SpectralPeaks", "analyse_snapshots", "harmonic_content",
           "harmonic_content_of", "injection_of", "locked_response_of",
           "spectral_peaks", "spectral_peaks_of", "weights_of"]

logger = logging.getLogger(__name__)


# =============================================================================
# Options
# =============================================================================
@dataclass(frozen=True)
class ContentOptions:
    """What is reported of the spectrum (see
    :func:`~viv_rom.spod.content.harmonic_content` and
    :func:`~viv_rom.spod.content.spectral_peaks`).

    Attributes
    ----------
    n_harmonics : int
        Harmonics of the forcing frequency analysed: tabulated in the
        harmonic content and used for the phase locking.
    n_modes_show : int
        Leading modes tabulated per harmonic.
    band_bins : int
        Half-width (in bins) of the band summed around a line when its share
        of the variance is reported.
    energy_threshold : float
        Power fraction used for "modes needed at a harmonic".
    n_peaks : int
        Spectral peaks listed.
    """
    n_harmonics: int = 3
    n_modes_show: int = 3
    band_bins: int = 1
    energy_threshold: float = 0.99
    n_peaks: int = 5


@dataclass(frozen=True)
class InjectionOptions:
    """Settings of the energy injection of the locked fundamental (see
    :func:`~viv_rom.spod.injection.spod_injection`)."""
    tolerance: float = 0.01
    aggregators: tuple = ("mean", "rms", "max")
    reference: str | Callable = "peak"


@dataclass(frozen=True)
class AnalysisOptions:
    """What :func:`analyse_snapshots` computes and with which settings.

    Attributes
    ----------
    weighting : str or InnerProduct
        Energy norm: a name registered in :mod:`viv_rom.spod.weights` or an
        instance.
    segments : SegmentOptions
        The Welch blocks.
    content : ContentOptions
        Harmonic content, spectral peaks and phase locking.
    injection : InjectionOptions or None
        Energy injection of the locked fundamental (``None``: skipped).
    """
    weighting: str | InnerProduct = "span"
    segments: SegmentOptions = field(default_factory=SegmentOptions)
    content: ContentOptions = field(default_factory=ContentOptions)
    injection: InjectionOptions | None = field(
        default_factory=InjectionOptions)

    @classmethod
    def from_config(cls, config: SPODConfig) -> "AnalysisOptions":
        """The analysis a run configuration asks for."""
        return cls(
            weighting=config.weighting,
            segments=config.segment_options(),
            content=ContentOptions(
                n_harmonics=config.n_harmonics,
                n_modes_show=config.n_modes_show,
                band_bins=config.band_bins,
                energy_threshold=config.energy_threshold,
                n_peaks=config.n_peaks),
            injection=InjectionOptions(
                tolerance=config.energy_tolerance,
                aggregators=config.energy_error_metrics,
                reference=config.energy_error_reference)
            if config.do_injection else None)


# =============================================================================
# The steps
# =============================================================================
def weights_of(snapshots: Snapshots, weighting: str | InnerProduct
               ) -> np.ndarray:
    """Diagonal of the energy norm for the field of ``snapshots``."""
    inner = (make_inner_product(weighting) if isinstance(weighting, str)
             else weighting)
    return inner.weights(snapshots.y, snapshots.field_info)


def harmonic_content_of(spod: SPODResult, f_forcing: float,
                        options: ContentOptions) -> HarmonicContent:
    """Power and modal structure at the forcing harmonics."""
    return harmonic_content(spod, f_forcing, options.n_harmonics,
                            options.n_modes_show, options.band_bins,
                            options.energy_threshold)


def spectral_peaks_of(spod: SPODResult, f_forcing: float,
                      options: ContentOptions) -> SpectralPeaks:
    """The strongest lines of the total power spectrum."""
    return spectral_peaks(spod, f_forcing, options.n_peaks, options.band_bins)


def locked_response_of(spod: SPODResult, blocks: FourierBlocks,
                       t: np.ndarray, f_forcing: float, n_harmonics: int
                       ) -> PhaseLockedResponse:
    """Regress the modes on the forced displacement ``sin(n omega t)``.

    The reference is transformed exactly like the data (``blocks.spec``,
    ``blocks.dt``) and uses the absolute time ``t`` of the record.
    """
    omega = 2 * np.pi * f_forcing
    harmonics = np.arange(1, n_harmonics + 1)
    reference = fourier_blocks(np.sin(np.outer(harmonics * omega, t)),
                               blocks.dt, blocks.spec)
    return phase_locked_response(spod, blocks, reference, f_forcing,
                                 harmonics)


def injection_of(snapshots: Snapshots, locked: PhaseLockedResponse,
                 preprocessing: Preprocessing, options: InjectionOptions
                 ) -> SPODInjection:
    """Mean power injected by each locked mode of the fundamental."""
    config, y = snapshots.config, snapshots.y
    amp = config.effective_motion_amplitude
    omega = 2 * np.pi * config.f_forcing
    field_info = snapshots.field_info
    v_amp = field_info.layout(
        config.motion.velocity_amplitude("Fx", y, amp, omega),
        config.motion.velocity_amplitude("Fz", y, amp, omega))
    physical = preprocessing.scaling.invert(locked.response[0])
    return spod_injection(
        physical, v_amp, field_info, y, config.f_forcing,
        tolerance=options.tolerance, aggregators=options.aggregators,
        reference=options.reference)


def analyse_snapshots(snapshots: Snapshots,
                      options: AnalysisOptions | None = None
                      ) -> SPODAnalysisResult:
    """SPOD of one simulation with its lock-in diagnostics.

    ``options`` default to those the config of ``snapshots`` asks for.
    """
    options = options or AnalysisOptions.from_config(snapshots.config)
    f_forcing = snapshots.config.f_forcing
    dt, n_periods = log_record(snapshots.y, snapshots.t, f_forcing)
    dt = float(dt)
    logger.info("  normalization: %s",
                ", ".join(snapshots.scaling.names) or "none")

    fluctuation, preprocessing = preprocess(snapshots.field,
                                            snapshots.scaling)
    weights = weights_of(snapshots, options.weighting)
    spec = options.segments.spec(dt, f_forcing)
    blocks = fourier_blocks(fluctuation, dt, spec)
    spod = compute_spod(blocks, weights)
    logger.info("  %d blocks of %d samples (%.2f periods), df = %.4g Hz",
                blocks.n_blocks, spec.n_fft, spec.n_fft * dt * f_forcing,
                spod.df)

    content = harmonic_content_of(spod, f_forcing, options.content)
    peaks = spectral_peaks_of(spod, f_forcing, options.content)
    locked = locked_response_of(spod, blocks, snapshots.t, f_forcing,
                                options.content.n_harmonics)
    injection = None
    if options.injection is not None:
        injection = injection_of(snapshots, locked, preprocessing,
                                 options.injection)

    return SPODAnalysisResult(
        force_file=snapshots.force_file, field_info=snapshots.field_info,
        preprocessing=preprocessing, blocks=blocks, spod=spod,
        content=content, peaks=peaks, locked=locked, injection=injection,
        dt=dt, n_periods=n_periods,
        time_mean_square=weighted_mean_square(weights, fluctuation))
