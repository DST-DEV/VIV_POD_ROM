"""Global POD of a set of simulations: fitting and projection.

Typical use (see :mod:`viv_rom.gpod.pipeline` for the file-loading wrapper)::

    cases, _ = load_snapshots(config)
    result = analyse_snapshots(cases, config)
    result.cases[0].reconstruct(4)            # rank-4 field in N/m
    result.relative_error                      # (n_cases, n_modes)
    loo = leave_one_out_snapshots(cases, config)   # unseen-case projection

The containers returned live in :mod:`viv_rom.gpod.results` (re-exported
here), the per-simulation analyses in :mod:`viv_rom.gpod.diagnostics`. This
module wires them together: fit a basis, project simulations onto it, attach
the requested diagnostics.
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Sequence

import numpy as np

from viv_rom.gpod import diagnostics
from viv_rom.gpod.config import GlobalPODConfig
from viv_rom.gpod.core import (GlobalBasis, PoolableCase, fit_global_basis,
                               modes_for_energy, principal_angles)
from viv_rom.gpod.diagnostics import DiagnosticsOptions
from viv_rom.gpod.results import (CaseProjection, GlobalPODResult,
                                  LeaveOneOutResult, LocalReference,
                                  SubspaceAngles)
from viv_rom.gpod.snapshots import CaseSnapshots
from viv_rom.parameters import values_array
from viv_rom.pod.core import PODResult
from viv_rom.pod.preprocessing import PhysicalReconstructor, Preprocessing

__all__ = ["CaseProjection", "GlobalPODResult", "LeaveOneOutResult",
           "LocalReference", "SubspaceAngles", "analyse_snapshots",
           "leave_one_out_snapshots", "project", "project_case",
           "project_onto_basis", "subspace_angles"]

logger = logging.getLogger(__name__)


# =============================================================================
# Projection of one simulation onto a basis
# =============================================================================
def project_onto_basis(case: CaseSnapshots, basis: GlobalBasis,
                       n_modes_show: int = 4) -> CaseProjection:
    """Project a simulation onto ``basis``.

    The simulation need not have been used to fit the basis. ``n_modes_show``
    leading coefficients get their dominant frequency reported.
    """
    fluctuation, mean = basis.fluctuation(case)
    coeff = basis.coefficients(fluctuation)
    total = float(np.sum(fluctuation * fluctuation))
    mode_energy = np.sum(coeff * coeff, axis=1)
    denom = total if total > 0 else 1.0
    pod = PODResult(modes=basis.modes, sigma=np.sqrt(mode_energy),
                    energy_frac=mode_energy / denom,
                    cum_energy=np.cumsum(mode_energy) / denom,
                    time_coeff=coeff)
    return CaseProjection(
        value=case.value, config=case.config, force_file=case.force_file,
        field=case.field, field_info=case.field_info,
        preprocessing=Preprocessing(scaling=case.scaling, mean=mean),
        pod=pod,
        dominant_freqs=diagnostics.dominant_frequencies(
            coeff, case.dt, min(n_modes_show, basis.n_modes)),
        dt=case.dt, n_periods=case.n_periods,
        n99=modes_for_energy(pod.cum_energy, 0.99))


def project(case: CaseSnapshots, basis: GlobalBasis,
            options: DiagnosticsOptions | None = None) -> CaseProjection:
    """Project a simulation onto ``basis`` and attach the requested
    diagnostics (energy injection, harmonic phases, force error, local
    reference).

    The simulation need not have been used to fit the basis.
    """
    options = options or DiagnosticsOptions()
    projection = project_onto_basis(case, basis, options.n_modes_show)
    model = PhysicalReconstructor(projection.pod, projection.preprocessing)

    energy = None
    if options.energy is not None:
        energy = diagnostics.energy_injection_of(case, model, options.energy)
    phases = None
    if options.phases is not None:
        phases = diagnostics.harmonic_phases_of(
            case, projection.pod.time_coeff, options.phases)
    force = None
    if options.force is not None:
        force = diagnostics.force_error_of(
            case, projection.pod, projection.preprocessing, options.force)
    local = None
    if options.local_reference:
        local = diagnostics.local_reference(case, options.energy,
                                            options.force)
    return dataclasses.replace(projection, energy=energy, phases=phases,
                               force=force, local=local)


def project_case(case: CaseSnapshots, basis: GlobalBasis,
                 config: GlobalPODConfig, *, with_local: bool = False,
                 with_energy: bool = True) -> CaseProjection:
    """:func:`project` with the diagnostics a run configuration asks for.

    Parameters
    ----------
    with_local : bool
        Also compute the single-case POD of the simulation as a reference.
    with_energy : bool
        Run the energy-injection analysis (if enabled in ``config.base``).
    """
    return project(case, basis, DiagnosticsOptions.from_config(
        config, energy=with_energy, local=with_local))


def subspace_angles(cases: Sequence[CaseProjection], basis: GlobalBasis,
                    k: int) -> SubspaceAngles:
    """Angles between the local subspaces of neighbouring simulations and to
    the global basis (needs ``case.local``)."""
    k = min(k, basis.n_modes, *(c.local.pod.n_modes for c in cases))
    local = [c.local.pod.modes[:, :k] for c in cases]
    neighbour = np.degrees([principal_angles(a, b)
                            for a, b in zip(local[:-1], local[1:])])
    to_global = np.degrees([principal_angles(a, basis.modes[:, :k])
                            for a in local])
    return SubspaceAngles(values=values_array([c.value for c in cases]),
                          k=k, neighbour=neighbour, to_global=to_global)


# =============================================================================
# Entry points on prepared snapshots
# =============================================================================
def _fit(cases: Sequence[PoolableCase], config: GlobalPODConfig
         ) -> GlobalBasis:
    return fit_global_basis(cases, centering=config.centering,
                            weighting=config.weighting,
                            n_modes_keep=config.n_modes_keep)


def analyse_snapshots(cases: Sequence[CaseSnapshots], config: GlobalPODConfig,
                      missing: Sequence[int | float] = ()) -> GlobalPODResult:
    """Fit the global basis to ``cases`` and analyse every simulation.

    Parameters
    ----------
    cases : sequence of CaseSnapshots
        See :func:`viv_rom.gpod.snapshots.load_snapshots`.
    config : GlobalPODConfig
    missing : sequence of int or float
        Requested values that had no file (only recorded in the result).
    """
    cases = list(cases)

    # Fit global basis
    basis = _fit(cases, config)
    logger.info("  global basis: %d modes from %d simulations (%d "
                "snapshots); 99%% of the pooled energy in %s modes",
                basis.n_modes, len(cases), basis.n_snapshots.sum(),
                basis.modes_for_energy(0.99))

    options = DiagnosticsOptions.from_config(config)

    # Project cases into global basis
    projections = []
    for case in cases:
        logger.info("  projecting %s = %s ...", config.parameter, case.value)
        projections.append(project(case, basis, options))

    angles = None
    if options.local_reference:
        angles = subspace_angles(projections, basis, config.angle_modes)

    return GlobalPODResult(
        parameter=config.parameter, values=basis.values, y=cases[0].y,
        field_info=cases[0].field_info, basis=basis,
        normalization_names=cases[0].scaling.names, cases=tuple(projections),
        n99=basis.modes_for_energy(0.99), angles=angles,
        missing=tuple(missing))


def leave_one_out_snapshots(cases: Sequence[CaseSnapshots],
                            config: GlobalPODConfig, *,
                            with_energy: bool = False) -> LeaveOneOutResult:
    """Project each simulation onto the basis fitted to all the others.

    Parameters
    ----------
    with_energy : bool
        Also run the energy-injection analysis of every held-out simulation
        (slower: one analysis per case).
    """
    cases = list(cases)
    if len(cases) < 3:
        raise ValueError("Leave-one-out needs at least three simulations.")
    options = DiagnosticsOptions.from_config(config, energy=with_energy,
                                             local=False)
    projections, bases = [], []
    for i, case in enumerate(cases):
        logger.info("  leave out %s = %s ...", config.parameter, case.value)
        basis = _fit(cases[:i] + cases[i + 1:], config)
        projections.append(project(case, basis, options))
        bases.append(basis)
    return LeaveOneOutResult(
        parameter=config.parameter,
        values=values_array([c.value for c in cases]),
        cases=tuple(projections), bases=tuple(bases))
