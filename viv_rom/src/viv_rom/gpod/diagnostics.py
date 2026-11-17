"""Per-simulation diagnostics of a global basis.

The single-simulation diagnostics are those of :mod:`viv_rom.pod.diagnostics`
(re-exported here: they work on any :class:`~viv_rom.pod.snapshots.Snapshots`
and on the :class:`~viv_rom.pod.preprocessing.PhysicalReconstructor` of a
projection alike). This module adds what is specific to a sweep: the options
bundle with the local reference, and the lenient phase analysis that skips a
simulation instead of failing the run.
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

from viv_rom.gpod.results import LocalReference
from viv_rom.gpod.snapshots import CaseSnapshots
from viv_rom.pod import diagnostics as pod_diagnostics
from viv_rom.pod.analysis import decompose
from viv_rom.pod.diagnostics import (EnergyOptions, PhaseOptions,
                                     coefficient_spectrum,
                                     dominant_frequencies, energy_injection_of)
from viv_rom.pod.core import PODResult
from viv_rom.pod.force_error import ForceError, force_error_analysis
from viv_rom.pod.phase import HarmonicPhases
from viv_rom.pod.preprocessing import PhysicalReconstructor, Preprocessing

if TYPE_CHECKING:
    from viv_rom.gpod.config import GlobalPODConfig

__all__ = ["DiagnosticsOptions", "EnergyOptions", "ForceErrorOptions",
           "PhaseOptions", "coefficient_spectrum", "dominant_frequencies",
           "energy_injection_of", "force_error_of", "harmonic_phases_of",
           "local_reference"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ForceErrorOptions:
    """Settings of the force-error analysis (see
    :func:`~viv_rom.pod.force_error.force_error_analysis`).

    ``spaces=None`` reports the normalised space and, if a normalisation is
    applied, physical units.
    """
    tolerance: float = 0.01
    metrics: tuple[str, ...] = ("rms", "energy")
    spaces: tuple[str, ...] | None = None


def _with_metrics(options: EnergyOptions, metrics: Sequence) -> EnergyOptions:
    """``options`` with ``metrics`` analysed too (after its own ones)."""
    extra = tuple(m for m in metrics if m not in options.aggregators)
    return dataclasses.replace(
        options, aggregators=(*options.aggregators, *extra))


@dataclass(frozen=True)
class DiagnosticsOptions(pod_diagnostics.DiagnosticsOptions):
    """Which diagnostics to attach to a projected simulation.

    Besides those of :class:`viv_rom.pod.diagnostics.DiagnosticsOptions`
    (``n_modes_show``, ``energy``, ``phases``; ``None`` switches one off):

    Attributes
    ----------
    local_reference : bool
        Also decompose the simulation on its own (the reference for the
        global basis. Its energy-injection and force-error analyses use
        ``energy`` and ``force``).
    force : ForceErrorOptions or None
        Reconstruction error of the force field (``None``: skipped).
    """
    local_reference: bool = False
    force: ForceErrorOptions | None = None

    @classmethod
    def from_config(cls, config: "GlobalPODConfig", *, energy: bool = True,
                    local: bool | None = None) -> "DiagnosticsOptions":
        """The diagnostics a run configuration asks for.

        Parameters
        ----------
        energy : bool
            Allow the energy-injection analysis (it still needs
            ``config.base.do_energy_analysis``).
        local : bool, optional
            Local reference POD. Defaults to ``config.compute_local``.
        """
        base = pod_diagnostics.DiagnosticsOptions.from_config(
            config.base, energy=energy,
            energy_max_modes=config.energy_max_modes)
        energy_options = base.energy
        if energy_options is not None:
            energy_options = _with_metrics(energy_options,
                                           config.energy_comparison_metrics)
        return cls(
            n_modes_show=base.n_modes_show, energy=energy_options,
            phases=base.phases,
            local_reference=config.compute_local if local is None else local,
            force=ForceErrorOptions(tolerance=config.force_tolerance,
                                    metrics=config.force_error_metrics)
            if config.force_error_metrics else None)


def harmonic_phases_of(case: CaseSnapshots, time_coeff: np.ndarray,
                       options: PhaseOptions) -> HarmonicPhases | None:
    """Amplitude and phase of the leading coefficients at the forcing
    harmonics; ``None`` (with a warning) if the record does not allow it."""
    try:
        return pod_diagnostics.harmonic_phases_of(time_coeff, case.t,
                                                  options)
    except ValueError as err:
        logger.warning("  case %s: phase analysis skipped (%s)", case.value,
                       err)
        return None


def force_error_of(case: CaseSnapshots, pod: PODResult,
                   preprocessing: Preprocessing, options: ForceErrorOptions
                   ) -> ForceError:
    """Reconstruction error of the force field of ``case`` with the leading
    modes of ``pod`` (its own POD or its projection onto a global basis;
    ``preprocessing`` is the scaling and mean that go with it)."""
    return force_error_analysis(
        fluctuation=preprocessing.forward(case.field), modes=pod.modes,
        scaling=preprocessing.scaling, tolerance=options.tolerance,
        metrics=options.metrics, spaces=options.spaces)


def local_reference(case: CaseSnapshots,
                    energy: EnergyOptions | None = None,
                    force: ForceErrorOptions | None = None) -> LocalReference:
    """Single-case POD of ``case`` (own mean removed), as ``viv pod`` does,
    with the same optional analyses as the projection onto the global basis.
    """
    pod, preprocessing = decompose(case)
    energy_result = None
    if energy is not None:
        energy_result = energy_injection_of(
            case, PhysicalReconstructor(pod, preprocessing), energy)
    force_result = None
    if force is not None:
        force_result = force_error_of(case, pod, preprocessing, force)
    return LocalReference(pod=pod, n99=pod.modes_for_energy(0.99),
                          energy=energy_result, force=force_result)
