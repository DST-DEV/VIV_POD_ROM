"""Per-simulation diagnostics of a decomposition.

Each function answers one question about one simulation and takes exactly the
options it needs (:class:`EnergyOptions`, :class:`PhaseOptions`,
:class:`PowerOptions`, :class:`ForceErrorOptions`), never the whole run
configuration.
:class:`DiagnosticsOptions` bundles the ones every method shares. ``None``
switches a diagnostic off. The same functions serve the POD of a single
simulation (:mod:`viv_rom.pod.analysis`) and the projection onto a global
basis (:mod:`viv_rom.gpod.diagnostics`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from viv_rom.pod.core import PODResult
from viv_rom.pod.energy_injection import (EnergyInjection,
                                          energy_injection_analysis)
from viv_rom.pod.force_error import ForceError, force_error_analysis
from viv_rom.pod.phase import HarmonicPhases, harmonic_phase_analysis
from viv_rom.pod.power import PowerCheck, power_correlation_check
from viv_rom.pod.preprocessing import PhysicalReconstructor, Preprocessing
from viv_rom.pod.snapshots import Snapshots
from viv_rom.signal_utils import dominant_frequency

if TYPE_CHECKING:
    from viv_rom.pod.config import PODConfig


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
class ForceErrorOptions:
    """Settings of the force-error analysis (see
    :func:`~viv_rom.pod.force_error.force_error_analysis`).

    ``spaces=None`` reports the normalised space and, if a normalisation is
    applied, physical units.
    """
    tolerance: float = 0.01
    metrics: tuple[str, ...] = ("rms", "energy")
    spaces: tuple[str, ...] | None = None


@dataclass(frozen=True)
class PhaseOptions:
    """Settings of the harmonic-phase analysis (see
    :func:`~viv_rom.pod.phase.harmonic_phase_analysis`)."""
    f_forcing: float
    n_modes: int = 4
    n_harmonics: int = 3
    unwrap: bool = False


@dataclass(frozen=True)
class PowerOptions:
    """Settings of the power cross-check (see
    :func:`~viv_rom.pod.power.power_correlation_check`).

    The solver ``*.1work`` file is trimmed to the rows of the force file
    (``ForceFieldFile.n_skipped``, which also accounts for ``n_skip_cycles``
    and the crop to whole cycles). ``n_skip`` and ``n_last`` are only used
    for a force file that does not know its rows (``n_skipped`` is ``None``).
    """
    n_skip: int = 0
    n_last: int | None = None


@dataclass(frozen=True)
class DiagnosticsOptions:
    """Which diagnostics to attach to a decomposed simulation.

    Attributes
    ----------
    n_modes_show : int
        Leading modes whose dominant frequency is reported.
    energy : EnergyOptions or None
        Energy-injection analysis (``None``: skipped).
    phases : PhaseOptions or None
        Harmonic-phase analysis (``None``: skipped).
    force : ForceErrorOptions or None
        Reconstruction error of the force field (``None``: skipped).
    """
    n_modes_show: int = 4
    energy: EnergyOptions | None = None
    phases: PhaseOptions | None = None
    force: ForceErrorOptions | None = None

    @classmethod
    def from_config(cls, config: "PODConfig", *, energy: bool = True,
                    energy_max_modes: int | None = None
                    ) -> "DiagnosticsOptions":
        """The diagnostics a run configuration asks for.

        Parameters
        ----------
        energy : bool
            Allow the energy-injection analysis (it still needs
            ``config.do_energy_analysis``).
        energy_max_modes : int, optional
            Analyse only the leading modes in the energy-injection analysis.
        """
        return cls(
            n_modes_show=config.n_modes_show,
            energy=EnergyOptions(
                tolerance=config.energy_tolerance,
                aggregators=config.energy_error_metrics,
                reference=config.energy_error_reference,
                max_modes=energy_max_modes)
            if energy and config.do_energy_analysis else None,
            phases=PhaseOptions(
                f_forcing=config.f_forcing, n_modes=config.phase_modes,
                n_harmonics=config.phase_harmonics,
                unwrap=config.unwrap_phase)
            if config.phase_modes > 0 else None,
            force=ForceErrorOptions(tolerance=config.force_tolerance,
                                    metrics=config.force_error_metrics)
            if config.force_error_metrics else None)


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


def energy_injection_of(case: Snapshots, model: PhysicalReconstructor,
                        options: EnergyOptions) -> EnergyInjection:
    """Energy injection of ``case`` split over the modes of ``model``.

    The velocity of the motion is taken in the frame of the field of
    ``case`` (the power is the same in every frame).
    """
    v1, v2 = case.section_velocity()
    return energy_injection_analysis(
        model=model, field=case.field, field_info=case.field_info,
        y=case.y, t=case.t, vx=v1, vz=v2,
        tolerance=options.tolerance, aggregators=options.aggregators,
        reference=options.reference, max_modes=options.max_modes)


def force_error_of(case: Snapshots, pod: PODResult,
                   preprocessing: Preprocessing, options: ForceErrorOptions
                   ) -> ForceError:
    """Reconstruction error of the force field of ``case`` with the leading
    modes of ``pod`` (its own POD or its projection onto a global basis;
    ``preprocessing`` is the scaling and mean that go with it)."""
    return force_error_analysis(
        fluctuation=preprocessing.forward(case.field), modes=pod.modes,
        scaling=preprocessing.scaling, tolerance=options.tolerance,
        metrics=options.metrics, spaces=options.spaces)


def harmonic_phases_of(time_coeff: np.ndarray, t: np.ndarray,
                       options: PhaseOptions, signs: np.ndarray | None = None
                       ) -> HarmonicPhases:
    """Amplitude and phase of the leading coefficients at the forcing
    harmonics (``ValueError`` if the record does not allow it).

    ``signs`` orients the modes (see
    :func:`~viv_rom.pod.phase.canonical_signs`).
    """
    return harmonic_phase_analysis(
        time_coeff=time_coeff, t=t, f_forcing=options.f_forcing,
        n_modes=options.n_modes, n_harmonics=options.n_harmonics,
        signs=signs, unwrap_phase=options.unwrap)


def power_check_of(case: Snapshots, pod: PODResult,
                   reconstruct: Callable[[int], np.ndarray], n_modes: int,
                   options: PowerOptions) -> PowerCheck:
    """Aerodynamic power of ``case`` against the leading ``n_modes``
    coefficients of ``pod``; also checked against the solver ``*.1work`` file
    next to the force file, if there is one."""
    cfg = case.config
    data = case.force_file.data
    rows_known = case.force_file.n_skipped      # None: use the options
    return power_correlation_check(
        y=case.y, t=case.t, Fx=data.Fx, Fz=data.Fz, pod=pod,
        reconstruct=reconstruct, field_info=case.field_info,
        motion=cfg.motion, amplitude=cfg.effective_motion_amplitude,
        omega=2 * np.pi * cfg.f_forcing, n_modes=n_modes,
        work_file=case.force_file.source_file.with_suffix(".1work"),
        n_skip=(options.n_skip if rows_known is None else rows_known),
        n_last=options.n_last,
        n_rows=None if rows_known is None else len(case.t),
        section_velocity=case.section_velocity())
