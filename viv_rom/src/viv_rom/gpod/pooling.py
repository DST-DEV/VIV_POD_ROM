"""How simulations are centred and weighted before they are pooled.

Two decisions shape a global basis (see
:class:`~viv_rom.gpod.config.GlobalPODConfig`), and both are strategies that
are looked up by name:

``Centering``
    Which mean is removed from a simulation. It is *fitted* on the training
    simulations (a common mean needs all of them) and then *applied* to any
    simulation, also a held-out one.
``Weighting``
    How much each simulation counts in the pooled covariance
    ``sum_c w_c D'_c D'_c^T``.

Adding a variant (Open/Closed)
------------------------------
Register a class with a no-argument constructor; nothing else changes::

    @register_weighting("peak")
    class PeakWeighting:
        name = "peak"
        def weights(self, fluctuations):
            return np.array([1.0 / np.abs(d).max() ** 2
                             for d in fluctuations])

It is then accepted by ``GlobalPODConfig(weighting="peak")`` and by
``--weighting peak`` on the command line.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from viv_rom.gpod.registry import Registry


# =============================================================================
# Centering
# =============================================================================
@runtime_checkable
class Centering(Protocol):
    """Strategy interface: which mean is removed from a simulation."""

    name: str

    def fit(self, scaled: Sequence[np.ndarray]) -> np.ndarray | None:
        """State shared by all simulations, from the training matrices.

        ``scaled`` are the normalised, not yet centred snapshot matrices
        ``(n_points, n_t)``. The result is stored in the basis (as
        ``GlobalBasis.global_mean``) and handed to :meth:`mean`; ``None`` if
        the strategy needs no shared state.
        """

    def mean(self, scaled: np.ndarray, shared: np.ndarray | None
             ) -> np.ndarray:
        """Mean field ``(n_points,)`` to subtract from one simulation."""


_CENTERINGS: Registry[type] = Registry("centering")


def register_centering(name: str):
    """Class decorator registering a no-argument :class:`Centering`."""
    return _CENTERINGS.register(name)


def available_centerings() -> tuple[str, ...]:
    return _CENTERINGS.names()


def make_centering(name: str) -> Centering:
    return _CENTERINGS.get(name)()


@register_centering("case")
@dataclass(frozen=True)
class CaseMeanCentering:
    """Every simulation's own temporal mean (the modes describe
    fluctuations only)."""
    name: str = "case"

    def fit(self, scaled):
        return None

    def mean(self, scaled, shared):
        return scaled.mean(axis=1)


@register_centering("global")
@dataclass(frozen=True)
class GlobalMeanCentering:
    """One common mean: the average of the case means (equal weight per
    case, whatever the record lengths). Case-to-case differences of the mean
    stay in the snapshots."""
    name: str = "global"

    def fit(self, scaled):
        return np.mean([s.mean(axis=1) for s in scaled], axis=0)

    def mean(self, scaled, shared):
        return shared


@register_centering("none")
@dataclass(frozen=True)
class NoCentering:
    """Nothing is removed."""
    name: str = "none"

    def fit(self, scaled):
        return None

    def mean(self, scaled, shared):
        return np.zeros(scaled.shape[0])


# =============================================================================
# Weighting
# =============================================================================
@runtime_checkable
class Weighting(Protocol):
    """Strategy interface: the weight ``w_c`` of each simulation."""

    name: str

    def weights(self, fluctuations: Sequence[np.ndarray]) -> np.ndarray:
        """``w_c`` for the centred matrices ``(n_points, n_t,c)``.

        Block ``c`` enters the pooled decomposition as
        ``sqrt(w_c) * D'_c``.
        """


_WEIGHTINGS: Registry[type] = Registry("weighting")


def register_weighting(name: str):
    """Class decorator registering a no-argument :class:`Weighting`."""
    return _WEIGHTINGS.register(name)


def available_weightings() -> tuple[str, ...]:
    return _WEIGHTINGS.names()


def make_weighting(name: str) -> Weighting:
    return _WEIGHTINGS.get(name)()


@register_weighting("time_average")
@dataclass(frozen=True)
class TimeAverageWeighting:
    """``w_c = 1/n_c``: every simulation contributes its time-averaged
    covariance, whatever its record length."""
    name: str = "time_average"

    def weights(self, fluctuations):
        return np.array([1.0 / d.shape[1] for d in fluctuations])


@register_weighting("snapshots")
@dataclass(frozen=True)
class SnapshotWeighting:
    """``w_c = 1``: plain concatenation. Longer records weigh more."""
    name: str = "snapshots"

    def weights(self, fluctuations):
        return np.ones(len(fluctuations))


@register_weighting("unit_energy")
@dataclass(frozen=True)
class UnitEnergyWeighting:
    """``w_c = 1/||D'_c||^2``: every simulation has the same total
    fluctuation energy."""
    name: str = "unit_energy"

    def weights(self, fluctuations):
        energy = np.array([np.sum(d * d) for d in fluctuations])
        if np.any(energy <= 0):
            raise ValueError("A simulation has zero fluctuation energy; "
                             "'unit_energy' weighting is undefined.")
        return 1.0 / energy
