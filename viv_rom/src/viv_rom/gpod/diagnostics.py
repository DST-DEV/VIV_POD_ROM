"""Per-simulation diagnostics of a global basis.

The single-simulation diagnostics are those of :mod:`viv_rom.pod.diagnostics`
(re-exported here: they work on any :class:`~viv_rom.pod.snapshots.Snapshots`
and on the :class:`~viv_rom.pod.preprocessing.PhysicalReconstructor` of a
projection alike). This module adds what is specific to a sweep: the options
bundle with the local reference, and the lenient phase analysis that skips a
simulation instead of failing the run.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from viv_rom.gpod.results import LocalReference
from viv_rom.gpod.snapshots import CaseSnapshots
from viv_rom.pod import diagnostics as pod_diagnostics
from viv_rom.pod.analysis import decompose
from viv_rom.pod.diagnostics import (EnergyOptions, PhaseOptions,
                                     coefficient_spectrum,
                                     dominant_frequencies, energy_injection_of)
from viv_rom.pod.phase import HarmonicPhases
from viv_rom.pod.preprocessing import PhysicalReconstructor

if TYPE_CHECKING:
    from viv_rom.gpod.config import GlobalPODConfig

__all__ = ["DiagnosticsOptions", "EnergyOptions", "PhaseOptions",
           "coefficient_spectrum", "dominant_frequencies",
           "energy_injection_of", "harmonic_phases_of", "local_reference"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiagnosticsOptions(pod_diagnostics.DiagnosticsOptions):
    """Which diagnostics to attach to a projected simulation.

    Besides those of :class:`viv_rom.pod.diagnostics.DiagnosticsOptions`
    (``n_modes_show``, ``energy``, ``phases``; ``None`` switches one off):

    Attributes
    ----------
    local_reference : bool
        Also decompose the simulation on its own (the reference for the
        global basis. Its energy-injection analysis uses ``energy``).
    """
    local_reference: bool = False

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
        return cls(
            n_modes_show=base.n_modes_show, energy=base.energy,
            phases=base.phases,
            local_reference=config.compute_local if local is None else local)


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


def local_reference(case: CaseSnapshots,
                    energy: EnergyOptions | None = None) -> LocalReference:
    """Single-case POD of ``case`` (own mean removed), as ``viv pod`` does."""
    pod, preprocessing = decompose(case)
    result = None
    if energy is not None:
        result = energy_injection_of(
            case, PhysicalReconstructor(pod, preprocessing), energy)
    return LocalReference(pod=pod, n99=pod.modes_for_energy(0.99),
                          energy=result)
