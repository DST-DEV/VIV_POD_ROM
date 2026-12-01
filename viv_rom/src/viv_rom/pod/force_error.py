"""Reconstruction error of the force field versus the number of modes kept.

A truncated reconstruction ``D'_r = Phi_r Phi_r^T D'`` of the fluctuation
field ``D'`` leaves the residual ``D' - D'_r``. Its energy is judged in an
*error space*, i.e. with a weight per point of the snapshot matrix::

    residual fraction   f(r) = sum_i w_i * sum_t (D' - D'_r)_it^2
                               -------------------------------------
                               sum_i w_i * sum_t D'_it^2

``"normalized"``
    ``w_i = 1``: the space the POD was computed in. With orthonormal modes
    ``f(r) = 1 - cum_energy[r - 1]``.
``"physical"``
    ``w_i = 1 / s_i^2`` with ``s_i`` the normalisation factor of point ``i``:
    the residual of the reconstruction in N/m, relative to the fluctuation in
    N/m (the mean field is reproduced exactly, so it cancels). The modes are
    not orthogonal in this space, which is why it has to be computed.

An *error metric* turns the residual fraction into the error that is compared
with the tolerance:

``"energy"``
    ``f(r)`` itself, the share of the fluctuation energy that is *not*
    captured (``tolerance = 0.01``: 99 % of the fluctuation energy).
``"rms"``
    ``sqrt(f(r))``, the rms error of the field relative to the rms of the
    fluctuation, ``||D' - D'_r||_F / ||D'||_F`` (``tolerance = 0.01``: 1 %
    rms error, i.e. 99.99 % of the energy).

The number of modes required is the smallest ``r`` after which ``error``
stays ``<= tolerance`` for every larger ``r`` (the curves are not
necessarily monotonic; see :func:`~viv_rom.pod.core.modes_within_tolerance`). Both the spaces and the metrics are plain strategies looked up
by name (:func:`register_error_space`, :func:`register_force_metric`), and
the analysis works for any orthonormal basis: the POD of a single simulation
and the projection of a simulation onto a global basis alike.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from viv_rom.pod.core import modes_within_tolerance
from viv_rom.pod.normalization import FieldScaling
from viv_rom.registry import Registry

#: ``scaling -> weights (n_points,)`` of the squared residual per point.
ErrorSpace = Callable[[FieldScaling], np.ndarray]
#: ``residual fraction -> error`` (elementwise).
ForceErrorMetric = Callable[[np.ndarray], np.ndarray]

#: The spaces the residual can be measured in.
ERROR_SPACES: Registry[ErrorSpace] = Registry("error space")
#: How the residual fraction becomes an error.
FORCE_METRICS: Registry[ForceErrorMetric] = Registry("force-error metric")

register_error_space = ERROR_SPACES.register
register_force_metric = FORCE_METRICS.register

ERROR_SPACES.add("normalized", lambda scaling: np.ones(len(scaling.factors)))
ERROR_SPACES.add("physical", lambda scaling: 1.0 / scaling.factors**2)

FORCE_METRICS.add("rms", np.sqrt)
FORCE_METRICS.add("energy", lambda fraction: np.asarray(fraction))


def available_error_spaces() -> tuple[str, ...]:
    return ERROR_SPACES.names()


def available_force_metrics() -> tuple[str, ...]:
    """Names accepted for ``force_error_metrics``."""
    return FORCE_METRICS.names()


def default_error_spaces(scaling: FieldScaling) -> tuple[str, ...]:
    """The spaces worth reporting for a field with this ``scaling``: both
    if it is normalised, only the physical one if it is not (they coincide).
    """
    return ("physical",) if scaling.is_identity else ("normalized",
                                                      "physical")


def residual_point_energy(fluctuation: np.ndarray, modes: np.ndarray
                          ) -> np.ndarray:
    """Residual energy of every point after ``r = 0..n_modes`` modes.

    Parameters
    ----------
    fluctuation : ndarray, shape (n_points, n_t)
        The decomposed field ``D'`` (need not lie in the span of ``modes``).
    modes : ndarray, shape (n_points, n_modes)
        Orthonormal POD modes.

    Returns
    -------
    ndarray, shape (n_modes + 1, n_points)
        Row ``r``: ``sum_t (D' - Phi_r Phi_r^T D')_it^2`` per point ``i``
        (row 0: the energy of the field itself).

    Notes
    -----
    Works on the covariance ``K = D' D'^T``, deflated mode by mode:
    ``K_r = (I - P_r) K (I - P_r)`` has the residual energies on its
    diagonal. Round-off limits the result to about ``1e-15`` of the field
    energy (``3e-8`` in rms).
    """
    d = np.asarray(fluctuation, dtype=float)
    cov = d @ d.T
    energy = np.empty((modes.shape[1] + 1, cov.shape[0]))
    energy[0] = np.diag(cov)
    for k, phi in enumerate(modes.T):
        u = cov @ phi
        cov -= np.outer(phi, u) + np.outer(u, phi) \
            - (phi @ u) * np.outer(phi, phi)
        energy[k + 1] = np.diag(cov)
    return np.clip(energy, 0.0, None)


@dataclass(frozen=True, eq=False)
class ForceError:
    """Result of :func:`force_error_analysis`.

    Attributes
    ----------
    curves : dict of {str: dict of {str: ndarray, shape (n_modes + 1,)}}
        ``curves[space][metric][r]``: error after ``r`` modes (``r = 0``: no
        mode, i.e. the mean field only).
    n_required : dict of {str: dict of {str: int or None}}
        ``n_required[space][metric]``: smallest ``r`` after which
        ``error <= tolerance`` for all larger ``r`` (``None`` if the last
        mode analysed is still above it).
    tolerance : float
    """
    curves: dict[str, dict[str, np.ndarray]]
    n_required: dict[str, dict[str, int | None]]
    tolerance: float

    @property
    def spaces(self) -> tuple[str, ...]:
        return tuple(self.curves)

    @property
    def metrics(self) -> tuple[str, ...]:
        return tuple(next(iter(self.curves.values()))) if self.curves else ()

    @property
    def n_modes(self) -> int:
        return len(self.curve(self.spaces[0], self.metrics[0])) - 1

    def curve(self, space: str, metric: str) -> np.ndarray:
        """Error versus ``r = 0..n_modes`` in ``space``."""
        return self.curves[space][metric]

    def modes_required(self, space: str, metric: str) -> int | None:
        """Modes for the tolerance (``None``: never reached, or ``space`` /
        ``metric`` not analysed)."""
        return self.n_required.get(space, {}).get(metric)

    def summary_lines(self) -> list[str]:
        lines = [f"Modes needed to reproduce the force fluctuation within "
                 f"{100 * self.tolerance:g} %:"]
        for space in self.spaces:
            for metric in self.metrics:
                n = self.modes_required(space, metric)
                got = ("not reached" if n is None else
                       f"{n}  (error "
                       f"{100 * self.curve(space, metric)[n]:.3g} %)")
                lines.append(f"  {space:>10}, {metric:>6}-error: {got}")
        return lines


def force_error_analysis(fluctuation: np.ndarray, modes: np.ndarray,
                         scaling: FieldScaling, tolerance: float = 0.01,
                         metrics: Sequence[str] = ("rms", "energy"),
                         spaces: Sequence[str] | None = None) -> ForceError:
    """Reconstruction error of a force field and the modes needed for it.

    Parameters
    ----------
    fluctuation : ndarray, shape (n_points, n_t)
        The (normalised, centred) field that was decomposed.
    modes : ndarray, shape (n_points, n_modes)
        Orthonormal basis in the normalised space, in the order the modes
        are kept.
    scaling : FieldScaling
        Normalisation of the field (physical -> normalised).
    tolerance : float
        Accepted error; ``0.01`` means 99 %.
    metrics : sequence of str
        Names in ``FORCE_METRICS`` (``"rms"``, ``"energy"``).
    spaces : sequence of str, optional
        Names in ``ERROR_SPACES``. Default: :func:`default_error_spaces`,
        i.e. normalised and physical if a normalisation is applied.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative.")
    if not metrics:
        raise ValueError("At least one force-error metric is required.")
    if spaces is None:
        spaces = default_error_spaces(scaling)
    metric_fns = {name: FORCE_METRICS.get(name) for name in metrics}
    residual = residual_point_energy(fluctuation, modes)

    curves, n_required = {}, {}
    for space in spaces:
        weighted = residual @ ERROR_SPACES.get(space)(scaling)
        total = weighted[0] if weighted[0] > 0 else 1.0
        fraction = weighted / total
        curves[space] = {name: fn(fraction)
                         for name, fn in metric_fns.items()}
        n_required[space] = {
            name: modes_within_tolerance(curve, tolerance)
            for name, curve in curves[space].items()}
    return ForceError(curves=curves, n_required=n_required,
                      tolerance=tolerance)
