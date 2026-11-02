"""Spectral analysis of one simulation: the estimates and what they need.

Typical use (see :mod:`viv_rom.spectral.pipeline` for the file-loading
wrapper)::

    snapshots = build_snapshots(force_file, config)
    result = analyse_snapshots(snapshots)
    result.station_peaks["fpar"]       # dominant frequency per station [Hz]

Each analysis is a function of the snapshots and exactly the options it
needs (:class:`SweepOptions`, :class:`ResponseOptions`,
:class:`CycleEnergyOptions`, :class:`SheddingOptions`), never of the whole run
configuration. :class:`AnalysisOptions` bundles them; ``None`` switches an
analysis off. The container returned lives in
:mod:`viv_rom.spectral.results`. The numerics are those of
:mod:`~viv_rom.spectral.core`, :mod:`~viv_rom.spectral.sweep`,
:mod:`~viv_rom.spectral.forcing_response`,
:mod:`~viv_rom.spectral.cycle_energy` and :mod:`~viv_rom.spectral.shedding`;
this module wires them to the snapshots. The only I/O is the sweep, which
loads the other wind speeds through the ``loader``.
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass

import numpy as np

from viv_rom.domain.frames import InflowAlignedFrame, make_frame
from viv_rom.loading import CaseLoader, load_case
from viv_rom.reporting import log_record
from viv_rom.spectral.config import SpectralConfig
from viv_rom.spectral.core import peak_frequency
from viv_rom.spectral.cycle_energy import (CycleEnergy,
                                           cycle_energy_analysis)
from viv_rom.spectral.forcing_response import (ForcingResponse,
                                               forcing_frequency_response)
from viv_rom.spectral.results import SpectralAnalysisResult
from viv_rom.spectral.shedding import (LOCK_IN_BAND, STROUHAL_RANGE,
                                       SheddingFrequencies,
                                       shedding_frequencies)
from viv_rom.spectral.snapshots import Snapshots
from viv_rom.spectral.sweep import SweepResult, frequency_sweep

__all__ = ["AnalysisOptions", "CycleEnergyOptions", "ResponseOptions",
           "SheddingOptions", "SpectralAnalysisResult", "SweepOptions",
           "analyse_snapshots", "cycle_energy_of", "forcing_response_of",
           "shedding_of", "station_peaks_of", "sweep_of"]

logger = logging.getLogger(__name__)


# =============================================================================
# Options
# =============================================================================
@dataclass(frozen=True)
class SweepOptions:
    """Settings of the wind-speed sweep (see
    :func:`~viv_rom.spectral.sweep.frequency_sweep`)."""
    wind_speeds: tuple[int, ...]
    field: str
    nperseg: int | None = None
    noverlap: int | None = None


@dataclass(frozen=True)
class ResponseOptions:
    """Settings of the force at the forcing frequency (see
    :func:`~viv_rom.spectral.forcing_response.forcing_frequency_response`)."""
    n_harmonics: int = 3
    unwrap_phase: bool = False
    amplitude_floor: float = 1e-3


@dataclass(frozen=True)
class CycleEnergyOptions:
    """Settings of the cycle-by-cycle energy injection (see
    :func:`~viv_rom.spectral.cycle_energy.cycle_energy_analysis`)."""
    t_start: float | None = None


@dataclass(frozen=True)
class SheddingOptions:
    """Settings of the shedding-frequency estimate (see
    :func:`~viv_rom.spectral.shedding.shedding_frequencies`)."""
    strouhal: tuple[float, float] = STROUHAL_RANGE
    lock_in_band: tuple[float, float] = LOCK_IN_BAND


@dataclass(frozen=True)
class AnalysisOptions:
    """What :func:`analyse_snapshots` computes besides the station peaks.

    Attributes
    ----------
    nperseg, noverlap : int, optional
        Welch settings of the station peaks.
    sweep, response, cycle_energy, shedding
        The optional analyses (``None``: skipped).
    """
    nperseg: int | None = None
    noverlap: int | None = None
    sweep: SweepOptions | None = None
    response: ResponseOptions | None = None
    cycle_energy: CycleEnergyOptions | None = None
    shedding: SheddingOptions | None = None

    @classmethod
    def from_config(cls, config: SpectralConfig) -> "AnalysisOptions":
        """The analysis a run configuration asks for."""
        return cls(
            nperseg=config.nperseg, noverlap=config.noverlap,
            sweep=SweepOptions(
                wind_speeds=config.u_sweep_list,
                field=config.effective_sweep_field, nperseg=config.nperseg,
                noverlap=config.noverlap)
            if config.do_frequency_sweep else None,
            response=ResponseOptions(
                n_harmonics=config.response_harmonics,
                unwrap_phase=config.unwrap_phase)
            if config.do_forcing_response else None,
            cycle_energy=CycleEnergyOptions()
            if config.do_cycle_energy else None,
            shedding=SheddingOptions(strouhal=config.strouhal_range,
                                     lock_in_band=config.lock_in_band)
            if config.do_shedding else None)


# =============================================================================
# The analyses
# =============================================================================
def station_peaks_of(snapshots: Snapshots, nperseg: int | None = None,
                     noverlap: int | None = None) -> dict[str, np.ndarray]:
    """Dominant PSD frequency [Hz] of every component at the stations."""
    dt = snapshots.t[1] - snapshots.t[0]
    return {key: np.array([peak_frequency(data[st, :], dt, nperseg, noverlap)
                           for st in snapshots.station_idxs])
            for key, data in snapshots.components.items()}


def sweep_of(snapshots: Snapshots, options: SweepOptions,
             loader: CaseLoader = load_case) -> SweepResult:
    """Wind-speed sweep of the case of ``snapshots`` (same case, trimming and
    frame, other wind speeds). ``loader`` supplies the other force fields."""
    config = snapshots.config

    def at(wind_speed: int) -> SpectralConfig:
        return dataclasses.replace(config, wind_speed=wind_speed)

    return frequency_sweep(
        options.wind_speeds, load=lambda u: loader(at(u)),
        frame_at=lambda u: at(u).frame_instance(),
        component=options.field, nperseg=options.nperseg,
        noverlap=options.noverlap)


def forcing_response_of(snapshots: Snapshots, options: ResponseOptions
                        ) -> ForcingResponse:
    """Amplitude and phase of the force at the forcing frequency."""
    return forcing_frequency_response(
        components=snapshots.components, y=snapshots.y, t=snapshots.t,
        f_forcing=snapshots.config.f_forcing,
        n_harmonics=options.n_harmonics, unwrap_phase=options.unwrap_phase,
        amplitude_floor=options.amplitude_floor)


def cycle_energy_of(snapshots: Snapshots, options: CycleEnergyOptions
                    ) -> CycleEnergy:
    """Energy injected per forcing cycle (frame independent)."""
    config, y, t = snapshots.config, snapshots.y, snapshots.t
    amplitude = config.effective_motion_amplitude
    omega = 2 * np.pi * config.f_forcing
    return cycle_energy_analysis(
        snapshots.Fx, snapshots.Fz,
        vx=config.motion.velocity("x", y, t, amplitude, omega),
        vz=config.motion.velocity("z", y, t, amplitude, omega),
        y=y, t=t, f_forcing=config.f_forcing, t_start=options.t_start)


def shedding_of(snapshots: Snapshots, options: SheddingOptions
                ) -> SheddingFrequencies | None:
    """Shedding band per station for the case's inflow (nominal wind speed).

    Uses the analysis frame if it is an inflow frame, otherwise an inflow
    frame of the case (pitch, inclination, ``blade_file``). Returns ``None``
    with a warning if the blade file does not exist.
    """
    config = snapshots.config
    frame = snapshots.frame
    if not isinstance(frame, InflowAlignedFrame):
        frame = make_frame("inflow", config.motion, pitch=config.pitch,
                           inclination=config.inclination,
                           blade_file=config.blade_file)
    try:
        return shedding_frequencies(
            frame=frame, y=snapshots.y, t=snapshots.t,
            wind_speed=config.wind_speed, f_forcing=config.f_forcing,
            strouhal=options.strouhal, lock_in_band=options.lock_in_band)
    except FileNotFoundError as err:
        logger.warning("Skipping the shedding-frequency estimate: %s", err)
        return None


def analyse_snapshots(snapshots: Snapshots,
                      options: AnalysisOptions | None = None,
                      loader: CaseLoader = load_case
                      ) -> SpectralAnalysisResult:
    """Analyse one simulation: the station peaks and the requested analyses.

    ``options`` default to those the config of ``snapshots`` asks for.
    ``loader`` is only used by the sweep, to read the other wind speeds.
    """
    options = options or AnalysisOptions.from_config(snapshots.config)
    dt, n_periods = log_record(snapshots.y, snapshots.t,
                               snapshots.config.f_forcing)

    station_peaks = station_peaks_of(snapshots, options.nperseg,
                                     options.noverlap)
    sweep = None
    if options.sweep is not None:
        sweep = sweep_of(snapshots, options.sweep, loader)
    response = None
    if options.response is not None:
        response = forcing_response_of(snapshots, options.response)
    cycle_energy = None
    if options.cycle_energy is not None:
        cycle_energy = cycle_energy_of(snapshots, options.cycle_energy)
    shedding = None
    if options.shedding is not None:
        shedding = shedding_of(snapshots, options.shedding)

    return SpectralAnalysisResult(
        force_file=snapshots.force_file, dt=dt, n_periods=n_periods,
        station_idxs=list(snapshots.station_idxs),
        station_peaks=station_peaks, frame=snapshots.frame, sweep=sweep,
        forcing_response=response, cycle_energy=cycle_energy,
        shedding=shedding)
