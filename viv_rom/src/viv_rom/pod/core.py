"""Proper Orthogonal Decomposition (POD) via the direct SVD method.

The decomposition is applied to a *fluctuation* field ``D'`` that has already
been prepared (normalised and mean-removed, see
:mod:`viv_rom.pod.preprocessing`); this module only does the SVD.

    D' = Phi @ diag(sigma) @ Psi^T          (economy SVD)

    Phi[:, k]  -> k-th spatial POD mode  (unit norm)
    sigma[k]   -> k-th singular value
    a_k(t) = sigma[k] * Psi[:, k]  -> k-th temporal coefficient
    sigma[k]**2 / sum(sigma**2)    -> fraction of fluctuation energy in mode k

    Array convention: sectional fields have shape ``(n_stations, n_steps)`` and
    spanwise spectral maps are returned as ``(n_stations, n_freqs)``.

    Frames: the field is made of the two components of a force frame (see
    :mod:`viv_rom.domain.frames`): ``Fx``/``Fz`` in the blade frame,
    ``F_par``/``F_perp`` in the motion frame, and so on. Wherever this module
    (and :class:`FieldInfo`) speaks of the "first" and "second" component, or
    of ``Fx``/``Fz`` parts, these are the components of the analysis frame in
    the order of ``frame.labels``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Component keys and labels of the blade-root frame (``BladeFrame``).
BLADE_KEYS = ("fx", "fz")
BLADE_LABELS = ("Fx (edgewise)", "Fz (flapwise)")
#: The ``field`` options of a decomposition in the blade frame.
FIELD_OPTIONS = (*BLADE_KEYS, "combined")


def label_symbol(label: str) -> str:
    """Short symbol of a component label: the text before the explanation,
    e.g. ``"Fx (edgewise)"`` -> ``"Fx"``."""
    return label.split(" (", 1)[0]


@dataclass(frozen=True)
class FieldInfo:
    """Describes how to interpret / invert the snapshot-matrix construction.

    Attributes
    ----------
    kind : {"single", "combined"}
        Whether a single force component or both combined are considered.
    component : str or None
        Symbol of the force component, for ``kind == "single"`` (``"Fx"`` /
        ``"Fz"`` in the blade frame, ``"F∥"`` / ``"F⊥"`` in the motion frame,
        ...; one of :attr:`symbols`).
    n : int or None
        Number of spanwise sections, for ``kind == "combined"``.
    labels : tuple of str
        Labels of the two components of the frame the field is expressed in,
        in layout order (``ForceFrame.labels``). Default: the blade frame.
    """
    kind: str
    component: str | None = None
    n: int | None = None
    labels: tuple[str, str] = BLADE_LABELS

    @property
    def symbols(self) -> tuple[str, str]:
        """Short symbols of the two components (``("Fx", "Fz")`` in the blade
        frame)."""
        return tuple(label_symbol(label) for label in self.labels)

    @property
    def index(self) -> int:
        """Position (0 or 1) of the component of a single-component field.
        """
        if self.kind != "single":
            raise ValueError("index requires a single-component field "
                             "(kind == 'single').")
        try:
            return self.symbols.index(self.component)
        except ValueError:
            raise ValueError(f"Component {self.component!r} is not one of "
                             f"{self.symbols}.") from None

    def split(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Split a combined-field quantity into rescaled (first, second)
        component parts (Fx, Fz in the blade frame).

        ``arr`` has the stacked components along axis 0, e.g. a spatial
        mode of shape (2n,) or a reconstruction of shape (2n, n_snapshots).
        """
        if self.kind != "combined":
            raise ValueError("split() requires a combined field "
                             "(kind == 'combined').")
        return arr[:self.n], arr[self.n:]

    def layout(self, fx_part: np.ndarray, fz_part: np.ndarray) -> np.ndarray:
        """Arrange per-section (first, second) component quantities like the
        snapshot matrix.

        The inverse of :meth:`split` for 1-D per-point quantities such as
        scaling factors: returns shape ``(n_points,)`` -- the first part for
        a field of the first component, the second part for a field of the
        second, and both stacked for a combined field. (``fx_part`` and
        ``fz_part`` are those of the blade frame; in another frame they are
        its first and second component.)
        """
        if self.kind == "combined":
            return np.concatenate([fx_part, fz_part])
        return fx_part if self.index == 0 else fz_part


@dataclass(frozen=True, eq=False)
class PODResult:
    """Result of :func:`compute_pod`, expressed in the space it was given.

    If the input was normalised (e.g. work-weighted), modes and coefficients
    live in that normalised space; undo it with
    :class:`viv_rom.pod.preprocessing.PhysicalReconstructor`.

    Attributes
    ----------
    modes : ndarray, shape (n_points, n_modes)
        Spatial POD modes (orthonormal columns).
    sigma : ndarray, shape (n_modes,)
        Singular values, descending.
    energy_frac : ndarray, shape (n_modes,)
        ``sigma_k**2 / sum(sigma**2)``.
    cum_energy : ndarray, shape (n_modes,)
        Cumulative energy fraction.
    time_coeff : ndarray, shape (n_modes, n_snapshots)
        Temporal coefficients ``a_k(t) = sigma_k * Psi[:, k]``.
    """
    modes: np.ndarray
    sigma: np.ndarray
    energy_frac: np.ndarray
    cum_energy: np.ndarray
    time_coeff: np.ndarray

    @property
    def n_modes(self) -> int:
        return len(self.sigma)

    def reconstruct(self, r: int) -> np.ndarray:
        """Reconstruct the *fluctuation* field from the leading ``r`` modes.

        The mean is not included (it is not part of the decomposition).

        Returns
        -------
        ndarray, shape (n_points, n_snapshots)
        """
        return self.modes[:, :r] @ self.time_coeff[:r, :]

    def modes_for_energy(self, threshold: float = 0.99) -> int:
        """Smallest number of modes capturing ``threshold`` of the energy."""
        return int(np.searchsorted(self.cum_energy, threshold) + 1)

    def modes_for_tolerance(self, tolerance: float = 0.01) -> int:
        """Smallest number of modes that leave at most ``tolerance`` of the
        fluctuation energy uncaptured (``0.01``: 99 % of the energy).

        Capped at :attr:`n_modes` if the tolerance is below round-off.
        """
        return min(self.modes_for_energy(1.0 - tolerance), self.n_modes)


def modes_within_tolerance(curve: np.ndarray, tolerance: float
                           ) -> int | None:
    """Smallest ``r`` after which the error *stays* within ``tolerance``.

    That is the smallest ``r`` with ``curve[k] <= tolerance`` for **all**
    ``k >= r`` up to the last mode analysed, not the first ``r`` at which
    the curve dips below it: error curves of some metrics (e.g. the
    span-integrated energy injection, where errors of opposite sign cancel)
    are not monotonic and can touch the tolerance by chance with few modes
    and leave it again. ``None`` if the last point of the curve is still
    above the tolerance, i.e. the modes analysed never settle below it. A
    ``nan`` counts as above the tolerance.

    ``curve[r]`` is an error after ``r`` modes (``curve[0]``: no mode), so the
    result is a number of modes. Shared by every "modes required" criterion.
    """
    within = np.asarray(curve) <= tolerance        # nan <= x is False
    if within.size == 0:
        return None
    above = np.flatnonzero(~within)
    if above.size == 0:
        return 0
    n = int(above[-1]) + 1          # one past the last mode above tolerance
    return n if n < within.size else None


def build_field_matrix(Fx: np.ndarray, Fz: np.ndarray, mode: str, *,
                       keys: tuple[str, str] = BLADE_KEYS,
                       labels: tuple[str, str] = BLADE_LABELS
                       ) -> tuple[np.ndarray, FieldInfo]:
    """Build the (n_points, n_snapshots) matrix POD will be applied to.

    Parameters
    ----------
    Fx, Fz : ndarray, shape (n_sections, n_snapshots)
        The two force components, in the blade frame the edgewise and
        flapwise force time series. For another frame, its first and second
        component (``keys`` and ``labels`` name them).
    mode : str
        - ``keys[0]`` or ``keys[1]`` (``"fx"`` or ``"fz"``): that component
          alone, n_points = n_sections
        - ``"combined"``: both concatenated along the spatial axis,
          n_points = 2 * n_sections.
    keys, labels : tuple of str
        Keys and labels of the two components (``ForceFrame.labels`` gives
        both); default: the blade frame.

    Returns
    -------
    field : ndarray
        The snapshot matrix for the selected mode.
    field_info : FieldInfo
        Needed to split a "combined" spatial mode back into its two
        components.
    """
    labels = tuple(labels)
    if mode == keys[0]:
        return Fx, FieldInfo(kind="single", component=label_symbol(labels[0]),
                             labels=labels)
    if mode == keys[1]:
        return Fz, FieldInfo(kind="single", component=label_symbol(labels[1]),
                             labels=labels)
    if mode == "combined":
        field = np.vstack([Fx, Fz])
        return field, FieldInfo(kind="combined", n=Fx.shape[0],
                                labels=labels)
    raise ValueError(f"Unknown field option: {mode!r} "
                     f"(use one of {(*keys, 'combined')}).")


def compute_pod(fluctuation: np.ndarray) -> PODResult:
    """POD of a fluctuation field via the direct (economy SVD) method.

    No mean removal or scaling is done here. Prepare the input with
    :class:`viv_rom.pod.preprocessing.Preprocessor`.

    Parameters
    ----------
    fluctuation : ndarray, shape (n_points, n_snapshots)
        Rows are spatial points, columns are time snapshots.
    """
    D = np.asarray(fluctuation, dtype=float)

    # Economy SVD:  D = Phi @ diag(sigma) @ PsiT
    Phi, sigma, PsiT = np.linalg.svd(D, full_matrices=False)

    energy_frac = sigma**2 / np.sum(sigma**2)
    return PODResult(
        modes=Phi,
        sigma=sigma,
        energy_frac=energy_frac,
        cum_energy=np.cumsum(energy_frac),
        time_coeff=sigma[:, None] * PsiT,
    )
