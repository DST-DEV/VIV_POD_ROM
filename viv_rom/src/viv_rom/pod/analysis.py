"""POD of one simulation: decompose and attach the diagnostics.

Typical use (see :mod:`viv_rom.pod.pipeline` for the file-loading wrapper)::

    snapshots = build_snapshots(force_file, config)
    result = analyse_snapshots(snapshots)
    result.reconstruct(4)                      # rank-4 field in N/m

The container returned lives in :mod:`viv_rom.pod.results` (re-exported here),
the per-simulation analyses in :mod:`viv_rom.pod.diagnostics`. This module
wires them together: remove the mean, decompose, run the requested
diagnostics. It does no I/O of its own.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from viv_rom.pod import diagnostics
from viv_rom.pod.config import PODConfig
from viv_rom.pod.core import PODResult, compute_pod
from viv_rom.pod.diagnostics import DiagnosticsOptions, PowerOptions
from viv_rom.pod.phase import canonical_signs
from viv_rom.pod.preprocessing import (PhysicalReconstructor, Preprocessing,
                                       preprocess)
from viv_rom.pod.results import PODAnalysisResult
from viv_rom.pod.snapshots import Snapshots

__all__ = ["AnalysisOptions", "PODAnalysisResult", "analyse_snapshots",
           "decompose", "station_index_of"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnalysisOptions(DiagnosticsOptions):
    """What :func:`analyse_snapshots` computes besides the decomposition.

    Attributes
    ----------
    power : PowerOptions or None
        Physical power cross-check (``None``: skipped).
    station_y : float
        Spanwise position [m]; the first section at or beyond it is the one
        the time-series and orbit figures show.
    """
    power: PowerOptions | None = None
    station_y: float = 81.0

    @classmethod
    def from_config(cls, config: PODConfig) -> "AnalysisOptions":
        """The analysis a run configuration asks for."""
        base = DiagnosticsOptions.from_config(config)
        return cls(
            n_modes_show=base.n_modes_show, energy=base.energy,
            phases=base.phases,
            power=PowerOptions(n_skip=config.n_skip, n_last=config.n_last)
            if config.do_power_check else None,
            station_y=config.station_y)


def decompose(snapshots: Snapshots) -> tuple[PODResult, Preprocessing]:
    """POD of one simulation: its own mean removed, its own SVD.

    Returns the decomposition (in the normalised space) and the
    :class:`~viv_rom.pod.preprocessing.Preprocessing` that undoes it.
    """
    fluctuation, preprocessing = preprocess(snapshots.field,
                                            snapshots.scaling)
    return compute_pod(fluctuation), preprocessing


def station_index_of(y: np.ndarray, station_y: float) -> int:
    """Index of the first section at or beyond ``station_y``."""
    candidates = np.where(y >= station_y)[0]
    if len(candidates) == 0:
        raise ValueError(f"station_y = {station_y} m is beyond the "
                         f"last section (y = {y[-1]:.1f} m).")
    return int(candidates[0])


def analyse_snapshots(snapshots: Snapshots,
                      options: AnalysisOptions | None = None
                      ) -> PODAnalysisResult:
    """Decompose one simulation and run the requested diagnostics.

    ``options`` default to those the config of ``snapshots`` asks for.
    """
    options = options or AnalysisOptions.from_config(snapshots.config)
    y, t = snapshots.y, snapshots.t
    dt = t[1] - t[0]
    n_periods = (t[-1] - t[0]) / (1.0 / snapshots.config.f_forcing)
    logger.info("  %d snapshots, dt = %.6g s, spanning ~%.1f forcing periods",
                len(t), dt, n_periods)
    logger.info("  %d spanwise stations, y = %.1f to %.1f m",
                len(y), y[0], y[-1])
    logger.info("  normalization: %s",
                ", ".join(snapshots.scaling.names) or "none")

    pod, preprocessing = decompose(snapshots)
    reconstruct = PhysicalReconstructor(pod, preprocessing)
    dominant_freqs = diagnostics.dominant_frequencies(
        pod.time_coeff, dt, options.n_modes_show)
    n99 = pod.modes_for_energy(0.99)
    station_index = station_index_of(y, options.station_y)

    power = None
    if options.power is not None:
        power = diagnostics.power_check_of(snapshots, pod, reconstruct, n99,
                                           options.power)
    energy = None
    if options.energy is not None:
        energy = diagnostics.energy_injection_of(snapshots, reconstruct,
                                                 options.energy)
    phases = None
    if options.phases is not None:
        # orient the modes by their work alignment with the motion, so that
        # a fundamental phase of +90 deg means energy injection
        phases = diagnostics.harmonic_phases_of(
            pod.time_coeff, t, options.phases,
            signs=canonical_signs(pod.modes, snapshots.work_weights()))

    return PODAnalysisResult(
        force_file=snapshots.force_file, field=snapshots.field,
        field_info=snapshots.field_info, preprocessing=preprocessing,
        pod=pod, dominant_freqs=dominant_freqs, n99=n99, dt=dt,
        n_periods=n_periods, station_index=station_index, power=power,
        energy=energy, phases=phases)
