"""Per-simulation diagnostics of a (global) basis.

Each function answers one question about one simulation and takes exactly the
options it needs (:class:`EnergyOptions`, :class:`PhaseOptions`), never the
whole run configuration. :class:`DiagnosticsOptions` bundles them for
:func:`viv_rom.gpod.analysis.project`; ``None`` switches a diagnostic off.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from viv_rom.gpod.results import LocalReference
from viv_rom.gpod.snapshots import CaseSnapshots
from viv_rom.pod.core import compute_pod
from viv_rom.pod.energy_injection import (EnergyInjection,
                                          energy_injection_analysis)
from viv_rom.pod.phase import HarmonicPhases, harmonic_phase_analysis
from viv_rom.pod.preprocessing import PhysicalReconstructor, Preprocessing
from viv_rom.signal_utils import dominant_frequency

if TYPE_CHECKING:
    from viv_rom.gpod.config import GlobalPODConfig

logger = logging.getLogger(__name__)


# =============================================================================
# Options
# =============================================================================
@dataclass(frozen=True)
class EnergyOptions:
    """Settings of the energy-injection analysis (see
    :func:`~viv_rom.pod.energy_injection.energy_injection_analysis`)."""
    tolerance: float = 0.01
    aggregators: tuple = ("mean", "rms", "max")
    reference: str | Callable = "peak"
    max_modes: int | None = None


@dataclass(frozen=True)
class PhaseOptions:
    """Settings of the harmonic-phase analysis (see
    :func:`~viv_rom.pod.phase.harmonic_phase_analysis`)."""
    f_forcing: float
    n_modes: int = 4
    n_harmonics: int = 3
    unwrap: bool = False


@dataclass(frozen=True)
class DiagnosticsOptions:
    """Which diagnostics to attach to a projected simulation.

    Attributes
    ----------
    n_modes_show : int
        Leading modes whose dominant frequency is reported.
    energy : EnergyOptions or None
        Energy-injection analysis (``None``: skipped).
    phases : PhaseOptions or None
        Harmonic-phase analysis (``None``: skipped).
    local_reference : bool
        Also decompose the simulation on its own (the reference for the
        global basis. Its energy-injection analysis uses ``energy``).
    """
    n_modes_show: int = 4
    energy: EnergyOptions | None = None
    phases: PhaseOptions | None = None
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
        base = config.base
        return cls(
            n_modes_show=base.n_modes_show,
            energy=EnergyOptions(
                tolerance=base.energy_tolerance,
                aggregators=base.energy_error_metrics,
                reference=base.energy_error_reference,
                max_modes=config.energy_max_modes)
            if energy and base.do_energy_analysis else None,
            phases=PhaseOptions(
                f_forcing=base.f_forcing, n_modes=base.phase_modes,
                n_harmonics=base.phase_harmonics, unwrap=base.unwrap_phase)
            if base.phase_modes > 0 else None,
            local_reference=config.compute_local if local is None else local)


# =============================================================================
# Diagnostics
# =============================================================================
def dominant_frequencies(time_coeff: np.ndarray, dt: float, n_modes: int
                         ) -> np.ndarray:
    """Dominant frequency [Hz] of each of the leading ``n_modes`` rows."""
    n = min(n_modes, time_coeff.shape[0])
    return np.array([dominant_frequency(time_coeff[k], dt)[0]
                     for k in range(n)])


def coefficient_spectrum(signal: np.ndarray, dt: float
                         ) -> tuple[np.ndarray, np.ndarray, float]:
    """Amplitude spectrum of a temporal coefficient.

    Returns ``(freqs, amplitude, f_dominant)`` with
    ``amplitude = 2 |rfft(a - mean)| / n``, the peak amplitude of a sinusoid
    in the units of ``a`` (independent of the record length).
    """
    f_dom, freqs, amp = dominant_frequency(signal, dt)
    return freqs, 2.0 * amp / len(signal), f_dom


def energy_injection_of(case: CaseSnapshots, model: PhysicalReconstructor,
                        options: EnergyOptions) -> EnergyInjection:
    """Energy injection of ``case`` split over the modes of ``model``."""
    cfg = case.config
    omega = 2 * np.pi * cfg.f_forcing
    amp = cfg.effective_motion_amplitude
    return energy_injection_analysis(
        model=model, field=case.field, field_info=case.field_info,
        y=case.y, t=case.t,
        vx=cfg.motion.velocity("x", case.y, case.t, amp, omega),
        vz=cfg.motion.velocity("z", case.y, case.t, amp, omega),
        tolerance=options.tolerance, aggregators=options.aggregators,
        reference=options.reference, max_modes=options.max_modes)


def harmonic_phases_of(case: CaseSnapshots, time_coeff: np.ndarray,
                       options: PhaseOptions) -> HarmonicPhases | None:
    """Amplitude and phase of the leading coefficients at the forcing
    harmonics; ``None`` (with a warning) if the record does not allow it."""
    try:
        return harmonic_phase_analysis(
            time_coeff=time_coeff, t=case.t, f_forcing=options.f_forcing,
            n_modes=options.n_modes, n_harmonics=options.n_harmonics,
            unwrap_phase=options.unwrap)
    except ValueError as err:
        logger.warning("  case %s: phase analysis skipped (%s)", case.value,
                       err)
        return None


def local_reference(case: CaseSnapshots,
                    energy: EnergyOptions | None = None) -> LocalReference:
    """Single-case POD of ``case`` (own mean removed), as ``viv pod`` does."""
    preprocessing = Preprocessing(scaling=case.scaling,
                                  mean=case.scaled.mean(axis=1))
    pod = compute_pod(preprocessing.forward(case.field))
    result = None
    if energy is not None:
        result = energy_injection_of(
            case, PhysicalReconstructor(pod, preprocessing), energy)
    return LocalReference(pod=pod, n99=pod.modes_for_energy(0.99),
                          energy=result)
