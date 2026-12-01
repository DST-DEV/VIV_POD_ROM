"""Result containers of the global POD.

Plain, immutable data plus the read-only views the reports and figures need.
Nothing here computes a decomposition (see :mod:`viv_rom.gpod.analysis`), so
figures, reports and the export depend on this module alone.

Every simulation is seen through the global basis as a
:class:`CaseProjection`, which carries a :class:`~viv_rom.pod.core.PODResult`
*view* (global modes, but that case's temporal coefficients and energies), so
all single-case tools (:class:`PhysicalReconstructor`, the energy-injection
and phase analyses) work on it unchanged.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from viv_rom.domain.data import ForceFieldFile
from viv_rom.gpod.core import GlobalBasis, mode_ownership
from viv_rom.pod.core import FieldInfo, PODResult
from viv_rom.pod.energy_injection import EnergyInjection
from viv_rom.pod.force_error import ForceError
from viv_rom.pod.phase import HarmonicPhases
from viv_rom.pod.preprocessing import Preprocessing
from viv_rom.pod.results import DecomposedCase
from viv_rom.pod.config import PODConfig


@dataclass(frozen=True, eq=False)
class LocalReference:
    """The single-case POD of a simulation (reference for the global basis).

    Computed exactly as ``viv pod`` does: the case's own mean removed, its own
    SVD.

    Attributes
    ----------
    pod : PODResult
    n99 : int
        Modes capturing 99 % of the fluctuation energy.
    energy : EnergyInjection or None
    force : ForceError or None
        Reconstruction error of the force field with the local modes.
    """
    pod: PODResult
    n99: int
    energy: EnergyInjection | None = None
    force: ForceError | None = None


@dataclass(frozen=True, eq=False)
class CaseProjection(DecomposedCase):
    """One simulation seen through a (global) basis.

    Attributes
    ----------
    value : int or float
        Sweep-parameter value.
    config : PODConfig
    force_file : ForceFieldFile
    field : ndarray or None
        Raw snapshot matrix (physical units), ``None`` if exported without
        raw data.
    field_info : FieldInfo
    preprocessing : Preprocessing
        This case's scaling and the mean that was subtracted.
    pod : PODResult
        View of the decomposition: ``modes`` are the global modes,
        ``time_coeff`` this case's coefficients, ``sigma[k]`` the norm of
        ``a_k`` and ``energy_frac[k]`` the share of *this case's* fluctuation
        energy in global mode ``k``. Unlike a PODResult from a single-case
        SVD, these are *not* sorted (modes are ordered by pooled energy) and
        need not sum to one (the basis may be truncated); ``cum_energy`` is
        the fraction captured by the leading ``r`` modes. What the
        reconstruction and the analyses use -- orthonormal ``modes`` and
        ``time_coeff = modes.T @ D'`` -- holds exactly.
    dominant_freqs : ndarray
        Dominant frequency [Hz] of the leading coefficients.
    dt, n_periods : float
    n99 : int or None
        Leading global modes needed for 99 % of this case's fluctuation
        energy (``None``: not reached with the kept modes).
    energy : EnergyInjection or None
        Energy-injection analysis with the global modes.
    phases : HarmonicPhases or None
    local : LocalReference or None
    force : ForceError or None
        Reconstruction error of the force field with the global modes, in
        the normalised space and (if normalised) in physical units.
    """
    value: int | float
    config: PODConfig
    force_file: ForceFieldFile
    field: np.ndarray | None
    field_info: FieldInfo
    preprocessing: Preprocessing
    pod: PODResult
    dominant_freqs: np.ndarray
    dt: float
    n_periods: float
    n99: int | None
    energy: EnergyInjection | None = None
    phases: HarmonicPhases | None = None
    local: LocalReference | None = None
    force: ForceError | None = None

    @property
    def relative_error(self) -> np.ndarray:
        """Relative fluctuation error after ``r = 1..n_modes`` modes.

        ``||D' - D'_r||_F / ||D'||_F`` in the normalised space (exact, from
        the orthonormality of the basis).
        """
        return np.sqrt(np.clip(1.0 - self.pod.cum_energy, 0.0, None))

    def energy_modes_required(self, metric: str | None = None
                              ) -> int | None:
        """Modes needed for the energy-injection tolerance (``None`` if
        never reached or not analysed). ``metric`` defaults to the first of
        the configured aggregators."""
        return _n_required(self.energy, metric)

    def without_raw(self) -> "CaseProjection":
        """Copy without the raw force field."""
        data = dataclasses.replace(self.force_file.data, Fx=None, Fz=None)
        return dataclasses.replace(
            self, field=None,
            force_file=dataclasses.replace(self.force_file, data=data))


@dataclass(frozen=True, eq=False)
class SubspaceAngles:
    """Principal angles [deg] between leading-``k`` POD subspaces.

    Attributes
    ----------
    values : ndarray, shape (n_cases,)
    k : int
        Subspace dimension.
    neighbour : ndarray, shape (n_cases - 1, k)
        Angles between the local subspaces of case ``i`` and ``i + 1``
        (ascending). Small angles: the dominant structures hardly change
        between neighbours, so one basis can represent both.
    to_global : ndarray, shape (n_cases, k)
        Angles between each local subspace and the leading-``k`` global
        subspace.
    """
    values: np.ndarray
    k: int
    neighbour: np.ndarray
    to_global: np.ndarray


class _ProjectionSet:
    """What a result holding one :class:`CaseProjection` per sweep value
    (``cases``) offers, in-sample or leave-one-out alike. Not a dataclass: it
    adds behaviour, not fields."""
    cases: tuple[CaseProjection, ...]

    @property
    def relative_error(self) -> np.ndarray:
        """``(n_cases, n_modes)`` relative fluctuation error versus ``r``."""
        n = min(len(c.relative_error) for c in self.cases)
        return np.array([c.relative_error[:n] for c in self.cases])

    def energy_modes_required(self, metric: str | None = None) -> np.ndarray:
        """Per case: modes for the energy-injection tolerance (-1: n/a)."""
        return _ints([c.energy_modes_required(metric) for c in self.cases])

    @property
    def has_force_error(self) -> bool:
        """Whether every case has a force-error analysis."""
        return all(c.force is not None for c in self.cases)

    @property
    def error_spaces(self) -> tuple[str, ...]:
        """Spaces the force error is known in (``"normalized"`` and/or
        ``"physical"``); without a force-error analysis only the normalised
        one, which follows from the mode energies."""
        return self.cases[0].force.spaces if self.has_force_error \
            else ("normalized",)

    @property
    def error_metric(self) -> str:
        """The force-error metric the error curves and tables show: the rms
        error if it was analysed, otherwise the first metric."""
        if not self.has_force_error:
            return "rms"
        metrics = self.cases[0].force.metrics
        return "rms" if "rms" in metrics else metrics[0]

    def force_error(self, space: str, metric: str | None = None
                    ) -> np.ndarray:
        """``(n_cases, n + 1)`` error of the force fluctuation after
        ``r = 0..n`` modes, in ``space`` (one of :attr:`error_spaces`).

        ``metric`` defaults to :attr:`error_metric`.
        """
        metric = metric or self.error_metric
        if self.has_force_error:
            curves = [c.force.curve(space, metric) for c in self.cases]
        elif (space, metric) == ("normalized", "rms"):
            curves = [np.concatenate([[1.0], c.relative_error])
                      for c in self.cases]
        else:
            raise KeyError(f"No force error in {space!r} / {metric!r}: the "
                           "result has no force-error analysis.")
        n = min(len(c) for c in curves)
        return np.array([c[:n] for c in curves])

    def without_raw(self):
        """Copy without the raw force fields (much smaller to save)."""
        return dataclasses.replace(
            self, cases=tuple(c.without_raw() for c in self.cases))


@dataclass(frozen=True, eq=False)
class GlobalPODResult(_ProjectionSet):
    """Everything computed by :func:`~viv_rom.gpod.analysis.analyse_snapshots`.

    Attributes
    ----------
    parameter : str
        Name of the varying parameter.
    values : ndarray
        Its values (ascending), one per simulation.
    y : ndarray
        Spanwise stations.
    field_info : FieldInfo
    basis : GlobalBasis
    normalization_names : tuple of str
    cases : tuple of CaseProjection
        One per value, in the order of ``values``.
    n99 : int or None
        Global modes for 99 % of the *pooled* energy.
    angles : SubspaceAngles or None
        Needs local references (``compute_local``).
    missing : tuple of int or float
        Requested values without a data file.
    """
    parameter: str
    values: np.ndarray
    y: np.ndarray
    field_info: FieldInfo
    basis: GlobalBasis
    normalization_names: tuple[str, ...]
    cases: tuple[CaseProjection, ...]
    n99: int | None
    angles: SubspaceAngles | None = None
    missing: tuple[int | float, ...] = ()

    # The basis
    @property
    def modes(self) -> np.ndarray:
        return self.basis.modes

    @property
    def n_modes(self) -> int:
        return self.basis.n_modes

    @property
    def pod(self) -> PODResult:
        """The global basis as a :class:`PODResult` with empty time
        coefficients. Kept for callers that need that type; the figures take
        ``basis`` directly (they only read modes and energies)."""
        b = self.basis
        return PODResult(modes=b.modes, sigma=b.sigma,
                         energy_frac=b.energy_frac, cum_energy=b.cum_energy,
                         time_coeff=np.empty((b.n_modes, 0)))

    # Per case
    def case(self, value: int | float) -> CaseProjection:
        for c in self.cases:
            if c.value == value:
                return c
        raise KeyError(f"No simulation with {self.parameter} = {value} "
                       f"(have {self.values.tolist()}).")

    def reconstruct(self, value: int | float, r: int) -> np.ndarray:
        """Rank-``r`` field of one simulation in physical units (N/m)."""
        return self.case(value).reconstruct(r)

    @property
    def mode_share(self) -> np.ndarray:
        """``(n_cases, n_modes)``: share of each case's fluctuation energy in
        each global mode."""
        return np.array([c.pod.energy_frac for c in self.cases])

    @property
    def mode_ownership(self) -> np.ndarray:
        """``(n_cases, n_modes)``: share of each simulation in the energy of
        each global mode (every column sums to one), with the case weights
        of the basis; see :func:`~viv_rom.gpod.core.mode_ownership`.

        The transpose view of :attr:`mode_share`: that one splits a *case*
        over the modes, this one a *mode* over the cases.
        """
        return mode_ownership(
            np.array([c.pod.sigma**2 for c in self.cases]),
            self.basis.weights)

    @property
    def n99_cases(self) -> np.ndarray:
        """Global modes needed for 99 % per case (``-1`` if not reached)."""
        return _ints([c.n99 for c in self.cases])

    # Local reference
    @property
    def has_local(self) -> bool:
        return all(c.local is not None for c in self.cases)

    @property
    def local_n99(self) -> np.ndarray:
        return _ints([None if c.local is None else c.local.n99
                      for c in self.cases])

    def local_energy_modes_required(self, metric: str | None = None
                                    ) -> np.ndarray:
        return _ints([None if c.local is None
                      else _n_required(c.local.energy, metric)
                      for c in self.cases])


@dataclass(frozen=True, eq=False)
class LeaveOneOutResult(_ProjectionSet):
    """Projection of every simulation onto a basis fitted *without* it.

    This measures how well the global basis represents an *unseen*
    simulation (no leakage, unlike projecting a case onto a basis it helped
    build). Each held-out case is centred like the training cases are
    (``"case"``: its own mean, i.e. the mean is assumed to be modelled
    separately; ``"global"``: the training mean).

    Attributes
    ----------
    parameter : str
    values : ndarray
    cases : tuple of CaseProjection
        ``cases[i]`` is simulation ``values[i]`` projected onto the basis of
        all the others.
    bases : tuple of GlobalBasis
        The basis used for each.
    """
    parameter: str
    values: np.ndarray
    cases: tuple[CaseProjection, ...]
    bases: tuple[GlobalBasis, ...]


# =============================================================================
# Helpers
# =============================================================================
def _ints(values: Sequence[int | None]) -> np.ndarray:
    return np.array([-1 if v is None else v for v in values], dtype=int)


def _n_required(energy: EnergyInjection | None, metric: str | None
                ) -> int | None:
    if energy is None:
        return None
    if metric is None:
        metric = next(iter(energy.n_required))
    return energy.n_required[metric]
