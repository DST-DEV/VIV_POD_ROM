"""Numerics of the global POD: pooled SVD of time-concatenated snapshots.

Given simulations ``c = 1..N`` with fluctuation fields ``D'_c``
(``n_points x n_t,c``, normalised and centred, see
:mod:`viv_rom.pod.preprocessing`) and weights ``w_c``, the global basis is the
POD of the weighted concatenation

    D_glob = [ sqrt(w_1) D'_1 | sqrt(w_2) D'_2 | ... | sqrt(w_N) D'_N ]
           = Phi diag(sigma) Psi^T,

i.e. the eigenvectors of the pooled covariance ``sum_c w_c D'_c D'_c^T``. The
order of the columns does not matter.

Time coefficients of a simulation are obtained by projection,
``a_c(t) = Phi^T D'_c(t)`` (with its *unweighted* data. Weights only select
the basis).

This module knows nothing about files or configuration: simulations enter
through the small :class:`PoolableCase` interface, how they are centred and
weighted through the strategies of :mod:`viv_rom.gpod.pooling`, and the
decomposition itself through a ``solver`` callable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np
from scipy.linalg import subspace_angles

from viv_rom.gpod.pooling import make_centering, make_weighting
from viv_rom.parameters import values_array
from viv_rom.pod.phase import canonical_signs


# =============================================================================
# What the numerics need to know about a simulation
# =============================================================================
class PoolableCase(Protocol):
    """A simulation as seen by the basis fitting.

    Satisfied by :class:`~viv_rom.gpod.snapshots.CaseSnapshots`; anything
    else with these members (a test double, an in-memory data set) can be
    pooled too.
    """
    value: int | float

    @property
    def n_t(self) -> int:
        """Number of snapshots."""

    @property
    def scaled(self) -> np.ndarray:
        """Normalised, not yet centred snapshot matrix ``(n_points, n_t)``.
        """

    def work_weights(self) -> np.ndarray:
        """Weights ``w`` (``n_points``) such that ``w @ mode`` is the work
        factor of a mode. They orient the modes (see :func:`work_signs`)."""


#: ``(fluctuations, weights) -> (modes, sigma)``; see :func:`pooled_svd`.
PooledSolver = Callable[[Sequence[np.ndarray], Sequence[float]],
                        tuple[np.ndarray, np.ndarray]]


# =============================================================================
# Small numerical building blocks
# =============================================================================
def principal_angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Principal angles [rad] between the column spaces of ``a`` and ``b``.

    Returns ``min(a.shape[1], b.shape[1])`` angles in ascending order; 0
    means a shared direction, ``pi/2`` an orthogonal one. Uses SciPy's
    sine-based algorithm, which stays accurate for very small angles (where
    ``arccos`` of the singular values of ``a.T @ b`` loses half the digits).
    """
    return np.sort(subspace_angles(a, b))


def modes_for_energy(cum_energy: np.ndarray, threshold: float = 0.99
                     ) -> int | None:
    """Smallest number of modes with ``cum_energy >= threshold`` (``None``
    if the modes never reach it)."""
    idx = np.searchsorted(cum_energy, threshold - 1e-12)
    return int(idx + 1) if idx < len(cum_energy) else None


def mode_ownership(mode_energy: np.ndarray,
                   weights: Sequence[float] | None = None) -> np.ndarray:
    """Split the energy of every mode among the simulations.

    ``o[i, k] = w_i ||a_k^(i)||^2 / sum_j w_j ||a_k^(j)||^2``: the share of
    simulation ``i`` in the energy of mode ``k``. Every column sums to one. A
    mode owned by one simulation (a share close to one) is a structure of
    that case alone; a mode shared by all has shares near ``1 / n_cases``.

    Parameters
    ----------
    mode_energy : ndarray, shape (n_cases, n_modes)
        ``||a_k^(i)||^2``: energy of coefficient ``k`` of simulation ``i``
        (sum over its snapshots).
    weights : sequence of float, shape (n_cases,), optional
        Case weights ``w_i``. With the weights of the pooled covariance
        (``GlobalBasis.weights``) the denominator is the pooled eigenvalue
        ``sigma_k^2``, so the shares are exactly how the simulations make up
        the mode's pooled energy, and a longer record does not own more
        (``"time_average"`` weighting). Default: no weights, i.e. the plain
        ``||a_k^(i)||^2 / sum_j ||a_k^(j)||^2``; the same for records of
        equal length.

    Returns
    -------
    ndarray, shape (n_cases, n_modes)
        Zero for a mode without energy.
    """
    energy = np.asarray(mode_energy, dtype=float)
    if weights is not None:
        energy = np.asarray(weights, dtype=float)[:, None] * energy
    total = energy.sum(axis=0)
    return np.divide(energy, total, out=np.zeros_like(energy),
                     where=total > 0)


def case_weights(fluctuations: Sequence[np.ndarray], scheme: str
                 ) -> np.ndarray:
    """Weight ``w_c`` of each simulation in the pooled covariance.

    ``scheme`` is a name registered in :mod:`viv_rom.gpod.pooling`; see
    :class:`~viv_rom.gpod.config.GlobalPODConfig` (``weighting``).
    """
    return make_weighting(scheme).weights(fluctuations)


def pooled_svd(fluctuations: Sequence[np.ndarray], weights: Sequence[float]
               ) -> tuple[np.ndarray, np.ndarray]:
    """Left singular vectors and values of the weighted concatenation.

    Parameters
    ----------
    fluctuations : sequence of ndarray, each (n_points, n_t_c)
    weights : sequence of float
        ``w_c``; block ``c`` enters as ``sqrt(w_c) * D'_c``.

    Returns
    -------
    modes : ndarray, shape (n_points, n_modes)
        Orthonormal spatial modes, ``n_modes = min(n_points, sum_c n_t_c)``.
    sigma : ndarray, shape (n_modes,)
        Singular values of the weighted concatenation, descending.
    """
    m = fluctuations[0].shape[0]
    C = np.zeros((m, m))
    for d, w in zip(fluctuations, weights):
        d = np.asarray(d, dtype=float)
        C += w * (d @ d.T)                 # one block at a time
    U, S, _ = np.linalg.svd(C, full_matrices=False)
    return U, np.sqrt(np.clip(S, 0.0, None))


def work_signs(cases: Sequence[PoolableCase], modes: np.ndarray
               ) -> np.ndarray:
    """Sign of each global mode from its alignment with the forced motion.

    Same rule as for the single-case POD (``canonical_signs``): the sign is
    chosen such that the mode's work factor is positive, so a fundamental
    phase of +90 deg means energy injection. The work weights of the
    simulations (which differ by their normalisation) are each scaled to a
    peak of one and averaged.
    """
    w = np.zeros(modes.shape[0])
    for c in cases:
        wc = c.work_weights()
        w += wc / np.max(np.abs(wc))
    return canonical_signs(modes, w)


# =============================================================================
# The global basis
# =============================================================================
@dataclass(frozen=True, eq=False)
class GlobalBasis:
    """Spatial basis fitted to a set of simulations, plus how to use it.

    Modes live in the *normalised* space of the simulations (see
    :mod:`viv_rom.pod.normalization`), exactly like the modes of a
    single-case POD.

    Attributes
    ----------
    values : ndarray, shape (n_cases,)
        Sweep-parameter values of the simulations the basis was fitted to.
    modes : ndarray, shape (n_points, n_modes)
        Orthonormal spatial modes, ordered by pooled energy and oriented by
        :func:`work_signs`.
    sigma : ndarray, shape (n_modes,)
        Singular values of the (weighted) global snapshot matrix.
    energy_frac : ndarray, shape (n_modes,)
        ``sigma_k**2 / sum(sigma**2)`` (sum over *all* modes, also if the
        basis was truncated).
    cum_energy : ndarray, shape (n_modes,)
        Cumulative energy of the modes (also if the basis was truncated).
    centering : str
        Name of the centering strategy (see
        :mod:`viv_rom.gpod.pooling`).
    weighting : str
        Name of the case-weighting strategy.
    weights : ndarray, shape (n_cases,)
        Weights ``w_c`` of the fitted simulations.
    n_snapshots : ndarray of int, shape (n_cases,)
        Snapshots per simulation.
    global_mean : ndarray, shape (n_points,) or None
        State the centering strategy fitted on the training simulations
        (the common mean for ``centering == "global"``).
    """
    values: np.ndarray
    modes: np.ndarray
    sigma: np.ndarray
    energy_frac: np.ndarray
    cum_energy: np.ndarray
    centering: str
    weighting: str
    weights: np.ndarray
    n_snapshots: np.ndarray
    global_mean: np.ndarray | None = None

    @property
    def n_modes(self) -> int:
        return self.modes.shape[1]

    @property
    def n_points(self) -> int:
        return self.modes.shape[0]

    def modes_for_energy(self, threshold: float = 0.99) -> int | None:
        """Smallest number of modes with ``cum_energy >= threshold``
        (``None`` if the kept modes never reach it)."""
        return modes_for_energy(self.cum_energy, threshold)

    def mean_for(self, case: PoolableCase) -> np.ndarray:
        """Mean field subtracted from ``case`` (normalised space)."""
        return make_centering(self.centering).mean(case.scaled,
                                                   self.global_mean)

    def fluctuation(self, case: PoolableCase
                    ) -> tuple[np.ndarray, np.ndarray]:
        """``(D'_c, mean)`` of a simulation, whether or not it was fitted."""
        mean = self.mean_for(case)
        return case.scaled - mean[:, None], mean

    def coefficients(self, fluctuation: np.ndarray) -> np.ndarray:
        """Temporal coefficients ``Phi^T D'``, shape (n_modes, n_t)."""
        return self.modes.T @ fluctuation


def fit_global_basis(cases: Sequence[PoolableCase],
                     centering: str = "case",
                     weighting: str = "time_average",
                     n_modes_keep: int | None = None, *,
                     solver: PooledSolver = pooled_svd) -> GlobalBasis:
    """Fit the global basis to the time-concatenated simulations.

    Parameters
    ----------
    cases : sequence of PoolableCase
        The training simulations (at least one, compatible layouts).
    centering, weighting : str
        Names of the strategies in :mod:`viv_rom.gpod.pooling`; see
        :class:`~viv_rom.gpod.config.GlobalPODConfig`.
    n_modes_keep : int, optional
        Keep only the leading modes.
    solver : callable, optional
        ``(fluctuations, weights) -> (modes, sigma)``. Default:
        :func:`pooled_svd`.
    """
    centerer = make_centering(centering)
    weigher = make_weighting(weighting)
    cases = list(cases)
    if not cases:
        raise ValueError("A global basis needs at least one simulation.")

    scaled = [c.scaled for c in cases]
    shared = centerer.fit(scaled)
    fluctuations = [s - centerer.mean(s, shared)[:, None] for s in scaled]
    del scaled

    weights = weigher.weights(fluctuations)
    modes, sigma = solver(fluctuations, weights)
    del fluctuations  # Clear up memory

    energy_frac = sigma**2 / np.sum(sigma**2)
    cum_energy = np.cumsum(energy_frac)
    modes = modes * work_signs(cases, modes)

    if n_modes_keep is not None:
        k = min(n_modes_keep, modes.shape[1])
        modes, sigma = modes[:, :k], sigma[:k]
        energy_frac, cum_energy = energy_frac[:k], cum_energy[:k]

    return GlobalBasis(
        values=values_array([c.value for c in cases]), modes=modes,
        sigma=sigma, energy_frac=energy_frac, cum_energy=cum_energy,
        centering=centering, weighting=weighting, weights=weights,
        n_snapshots=np.array([c.n_t for c in cases], dtype=int),
        global_mean=shared)
