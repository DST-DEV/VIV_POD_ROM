"""Comparing a global basis with the local PODs of its simulations.

Two questions about a fitted global basis, answered from the result containers
alone (no decomposition is computed here), so that the report and the figures
show the same numbers:

*How many modes does a simulation need, globally and locally?*
    :func:`mode_count_criteria` lists, for every "modes required" criterion
    that was analysed, the number of modes of the global basis and of the
    simulation's own POD (and of the leave-one-out basis, if given). The
    criteria are the force errors of :mod:`viv_rom.pod.force_error` (per
    error space and metric) and the energy-injection errors of
    :mod:`viv_rom.pod.energy_injection`.

    If all simulations shared one subspace, the global basis would need no
    more modes than the most demanding local POD (``max_i r_i``). If their
    subspaces were mutually orthogonal it would need all of them
    (``sum_i r_i``, at most the size of the basis). Where the global count
    lies between these bounds says how well the sweep suits one basis.

*Which simulations does a global mode belong to?*
    :func:`ownership_summary` condenses
    :attr:`~viv_rom.gpod.results.GlobalPODResult.mode_ownership` per mode.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np

from viv_rom.gpod.results import GlobalPODResult, LeaveOneOutResult
from viv_rom.pod.energy_injection import EnergyInjection
from viv_rom.pod.force_error import ForceError

__all__ = ["CriterionSpec", "ModeCountCriterion", "OwnershipSummary",
           "criterion_specs", "mode_count_criteria", "ownership_summary"]

#: How the error spaces and metrics are called in tables and figures. A name
#: registered elsewhere (a new metric, say) is shown as it is.
SPACE_LABELS = {"normalized": "normalised space",
                "physical": "physical units"}
FORCE_METRIC_LABELS = {"rms": "relative rms error",
                       "energy": "fluctuation energy not captured"}
ENERGY_METRIC_LABELS = {"total": "error of the span-integrated injection"}


def force_metric_label(metric: str) -> str:
    return FORCE_METRIC_LABELS.get(metric, f"{metric} error")


def space_label(space: str) -> str:
    return SPACE_LABELS.get(space, space)


def energy_metric_label(metric: str) -> str:
    return ENERGY_METRIC_LABELS.get(metric,
                                    f"{metric} of the spanwise error")


class _Analysed(Protocol):
    """What a criterion reads: a simulation decomposed in some basis (a
    projection onto the global basis or the local reference)."""
    force: ForceError | None
    energy: EnergyInjection | None


#: Modes one decomposition needs for a criterion (``None``: not reached or
#: not analysed).
_Counter = Callable[[_Analysed], "int | None"]


@dataclass(frozen=True, eq=False)
class ModeCountCriterion:
    """Modes required per simulation for one criterion.

    Attributes
    ----------
    key : str
        ``"force/<space>/<metric>"`` or ``"energy/<metric>"``.
    quantity : {"force", "energy"}
        What is reconstructed: the force field or the energy injection.
    label : str
        The criterion in words.
    tolerance : float
        Accepted error (``0.01``: 99 %).
    global_basis : ndarray of int, shape (n_cases,)
        Leading global modes each simulation needs (``-1``: not reached with
        the modes analysed).
    local : ndarray of int, shape (n_cases,), or None
        Modes of each simulation's own POD (``None`` without local
        references).
    leave_one_out : ndarray of int, shape (n_cases,), or None
        Modes of the basis fitted without the simulation.
    """
    key: str
    quantity: str
    label: str
    tolerance: float
    global_basis: np.ndarray
    local: np.ndarray | None = None
    leave_one_out: np.ndarray | None = None

    @property
    def title(self) -> str:
        """``label`` with the tolerance."""
        return f"{self.label} <= {100 * self.tolerance:g} %"

    @property
    def global_max(self) -> int | None:
        """Global modes that satisfy *every* simulation (``None`` if one
        does not reach the tolerance)."""
        return _max(self.global_basis)

    @property
    def local_max(self) -> int | None:
        """``max_i r_i``: what the global basis would need if all
        simulations shared one subspace."""
        return None if self.local is None else _max(self.local)

    @property
    def local_sum(self) -> int | None:
        """``sum_i r_i``: what it would need if the local subspaces were
        mutually orthogonal (not capped by the size of the basis)."""
        if self.local is None or np.any(self.local < 0):
            return None
        return int(self.local.sum())


def _max(counts: np.ndarray) -> int | None:
    """Largest count in ``counts``, or ``None`` if any entry is ``-1``
    (meaning some simulation never reached the tolerance)."""
    return None if np.any(counts < 0) else int(counts.max())


def _counts(items: Sequence[_Analysed | None], counter: _Counter
            ) -> np.ndarray:
    """Apply ``counter`` to every item, turning a missing item or a missing
    ("not reached"/not analysed) result into ``-1``.

    Parameters
    ----------
    items : sequence of _Analysed or None
        One entry per simulation; ``None`` where no decomposition exists for
        that simulation (e.g. no leave-one-out basis was fitted for it).
    counter : _Counter
        Extracts the mode count for one analysed simulation.

    Returns
    -------
    ndarray of int, shape (len(items),)
        The mode counts, with ``-1`` standing in for ``None``.
    """
    # Evaluate the counter only for items that exist; missing items stay
    # None so they can be told apart from a count of zero below.
    values = [None if item is None else counter(item) for item in items]
    return np.array([-1 if v is None else v for v in values], dtype=int)


def _force_counter(space: str, metric: str) -> _Counter:
    """Build a :data:`_Counter` reading the modes required for one
    force-error ``(space, metric)`` combination.

    Returns ``None`` (via the counter) when the item has no force-error
    analysis at all.
    """
    return lambda a: (None if a.force is None
                      else a.force.modes_required(space, metric))


def _energy_counter(metric: str) -> _Counter:
    """Build a :data:`_Counter` reading the modes required for one
    energy-injection ``metric``.

    Returns ``None`` (via the counter) when the item has no energy-injection
    analysis, or when that metric was not analysed for it.
    """
    return lambda a: (None if a.energy is None
                      else a.energy.n_required.get(metric))


def _has_force(a: _Analysed) -> bool:
    """Whether ``a`` carries a force-error analysis."""
    return a.force is not None


def _has_energy(a: _Analysed) -> bool:
    """Whether ``a`` carries an energy-injection analysis."""
    return a.energy is not None


def _always(a) -> bool:
    return True


@dataclass(frozen=True)
class CriterionSpec:
    """How to read one "modes required" criterion from an analysed
    simulation (a projection onto a basis, or a local POD).

    Attributes
    ----------
    key, quantity, label, tolerance
        As in :class:`ModeCountCriterion`.
    count : callable
        ``analysed -> modes required`` (``None``: not reached or not
        analysed).
    curve : callable
        ``analysed -> error versus r = 0..n`` (``None``: the analysis is
        missing or does not know the curve).
    analysed : callable
        ``analysed -> bool``: whether it carries the analysis at all.
    """
    key: str
    quantity: str
    label: str
    tolerance: float
    count: _Counter
    curve: Callable[[_Analysed], "np.ndarray | None"]
    analysed: Callable[[_Analysed], bool]


def _force_curve(space: str, metric: str):
    return lambda a: None if a.force is None else a.force.curve(space,
                                                                metric)


def _energy_curve(metric: str):
    return lambda a: None if a.energy is None else a.energy.curves[metric]


def criterion_specs(force: ForceError | None, energy: EnergyInjection | None,
                    energy_metrics: Sequence[str] | None = None
                    ) -> tuple[CriterionSpec, ...]:
    """The criteria that the analyses ``force`` and ``energy`` (taken from
    any one simulation) offer, force criteria first.

    Parameters
    ----------
    force, energy
        An analysis of any one simulation: it tells which error spaces and
        metrics were analysed. ``None``: that quantity was not analysed.
    energy_metrics : sequence of str, optional
        The energy-injection metrics to keep (default: all analysed).
        Metrics that were not analysed are left out.

    Without a force-error analysis, the force criterion is the one every
    result knows: 99 % of the fluctuation energy in the normalised space
    (it has no ``curve``).
    """
    specs: list[CriterionSpec] = []
    if force is not None:
        # One criterion per (space, metric) combination that was analysed.
        for space in force.spaces:
            for metric in force.metrics:
                specs.append(CriterionSpec(
                    key=f"force/{space}/{metric}", quantity="force",
                    label=f"Force, {space_label(space)}: "
                          f"{force_metric_label(metric)}",
                    tolerance=force.tolerance,
                    count=_force_counter(space, metric),
                    curve=_force_curve(space, metric), analysed=_has_force))
    else:
        # a result without force-error analysis (e.g. an older export) still
        # knows the modes for 99 % of the fluctuation energy
        specs.append(CriterionSpec(
            key="force/normalized/energy", quantity="force",
            label=f"Force, {space_label('normalized')}: "
                  f"{force_metric_label('energy')}",
            tolerance=0.01, count=lambda a: a.n99, curve=lambda a: None,
            analysed=_always))
    if energy is not None:
        wanted = energy.n_required if energy_metrics is None \
            else [m for m in energy_metrics if m in energy.n_required]
        for metric in wanted:
            specs.append(CriterionSpec(
                key=f"energy/{metric}", quantity="energy",
                label=f"Energy injection: {energy_metric_label(metric)}",
                tolerance=energy.tolerance, count=_energy_counter(metric),
                curve=_energy_curve(metric), analysed=_has_energy))
    return tuple(specs)


def mode_count_criteria(result: GlobalPODResult,
                        loo: LeaveOneOutResult | None = None,
                        energy_metrics: Sequence[str] | None = None
                        ) -> tuple[ModeCountCriterion, ...]:
    """Every "modes required" criterion of ``result``, global versus local.

    Parameters
    ----------
    result : GlobalPODResult
    loo : LeaveOneOutResult, optional
        Adds the leave-one-out counts.
    energy_metrics : sequence of str, optional
        The energy-injection metrics to compare (default: all analysed).
        Metrics that were not analysed are left out.

    Returns
    -------
    tuple of ModeCountCriterion
        The force criteria (per space, per metric), then the energy ones
        (see :func:`criterion_specs`).
    """
    # Use the first case that has a force/energy analysis as a template for
    # which spaces and metrics were actually analysed across the sweep.
    force = next((c.force for c in result.cases if c.force is not None), None)
    energy = next((c.energy for c in result.cases if c.energy is not None),
                  None)
    specs = criterion_specs(force, energy, energy_metrics)

    # Local (per-simulation) POD results, if the global result carries them.
    local = [c.local for c in result.cases] if result.has_local else None

    def held_out(spec: CriterionSpec) -> np.ndarray | None:
        """Leave-one-out counts for one criterion, or None if unavailable.

        Skipped entirely when no leave-one-out result was given, or when
        none of its cases were analysed for this criterion.
        """
        if loo is None or not any(spec.analysed(c) for c in loo.cases):
            return None
        return _counts(loo.cases, spec.count)

    return tuple(
        ModeCountCriterion(
            key=spec.key, quantity=spec.quantity, label=spec.label,
            tolerance=spec.tolerance,
            global_basis=_counts(result.cases, spec.count),
            local=None if local is None else _counts(local, spec.count),
            leave_one_out=held_out(spec))
        for spec in specs)


@dataclass(frozen=True, eq=False)
class OwnershipSummary:
    """Who owns the leading global modes.

    Attributes
    ----------
    share : ndarray, shape (n_cases, n_modes)
        Ownership of the leading modes (columns sum to one).
    owner : ndarray of int, shape (n_modes,)
        Sweep value of the simulation with the largest share.
    owner_share : ndarray, shape (n_modes,)
        That share.
    effective_cases : ndarray, shape (n_modes,)
        ``1 / sum_i o_ik^2`` (o being the owner_share): the number of
        simulations the mode is effectively shared by (1: one case owns it,
        ``n_cases``: all cases own it equally).
    """
    share: np.ndarray
    owner: np.ndarray
    owner_share: np.ndarray
    effective_cases: np.ndarray


def ownership_summary(result: GlobalPODResult, n_modes: int | None = None
                      ) -> OwnershipSummary:
    """Ownership of the leading ``n_modes`` global modes (default: all)."""
    share = result.mode_ownership[:, :n_modes]
    top = np.argmax(share, axis=0)
    squares = np.sum(share**2, axis=0)
    return OwnershipSummary(
        share=share, owner=np.asarray(result.values)[top],
        owner_share=share[top, np.arange(share.shape[1])],
        effective_cases=np.divide(1.0, squares, out=np.zeros_like(squares),
                                  where=squares > 0))
