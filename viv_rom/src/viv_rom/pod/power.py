"""Physical cross-check: aerodynamic power vs. POD temporal coefficients."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from viv_rom.domain.motion import ForcedMotion
from viv_rom.pod.core import PODResult, FieldInfo

logger = logging.getLogger(__name__)


def sectional_power(field: np.ndarray, field_info: FieldInfo,
                    vx: np.ndarray, vz: np.ndarray) -> np.ndarray:
    """Sectional power ``p(y, t)`` [W/m] of a snapshot-matrix-shaped field.

    ``field`` has the layout described by ``field_info`` (shape
    ``(n_points, n_t)``, or ``(n_points, 1)`` for a time-independent field
    such as a mean). For a single-component field only that component's
    work is counted; for a combined field ``p = Fx*vx + Fz*vz``.

    ``vx`` and ``vz`` are the velocity components in the *frame of the
    field* (the first and second component of ``field_info``; see
    :func:`viv_rom.domain.frames.frame_velocity`). In the blade frame they
    are the edgewise and flapwise velocity. The power is the same in every
    frame.
    """
    if field_info.kind == "single":
        v = (vx, vz)[field_info.index]
        return field * v
    fx, fz = field_info.split(field)
    return fx * vx + fz * vz


@dataclass(frozen=True, eq=False)
class PowerCheck:
    """Result of :func:`power_correlation_check`.

    Attributes
    ----------
    power : ndarray, shape (n_snapshots,)
        Instantaneous total power ``P(t)`` [W].
    mean_power : float
        Time-averaged ``P(t)`` [W]. Positive means exciting the motion.
    mean_power_work : float or None
        Mean power from the solver ``*.1work`` file, if available.
    correlations : ndarray, shape (n_modes,)
        Pearson correlation of ``P(t)`` with each leading ``a_k(t)``.
    sectional_energy : ndarray, shape (n_sections,)
        Energy injected per unit span, ``integral p(y, t) dt`` [J/m].
    reconstructed_sectional_energy : dict of {int: ndarray}
        Same quantity, using Fx reconstructed with ``r`` Fx-POD modes.
    """
    power: np.ndarray
    mean_power: float
    mean_power_work: float | None
    correlations: np.ndarray
    sectional_energy: np.ndarray
    reconstructed_sectional_energy: dict[int, np.ndarray] = field(
        default_factory=dict)


def read_work_power(work_file: Path | None, dt: float, n_skip: int = 0,
                    n_last: int | None = None, n_expected: int | None = None,
                    n_rows: int | None = None) -> float | None:
    """Mean power [W] from a solver ``*.1work`` file (the only file I/O of
    the power check).

    Parameters
    ----------
    work_file : Path or None
        The file; ``None`` or non-existent gives ``None``.
    dt : float
        Sampling interval of the force time series [s].
    n_skip, n_last : int
        Rows dropped at the start / kept after that, as for the force file.
    n_rows : int, optional
        Keep exactly the ``n_rows`` rows from ``n_skip`` on (the window of
        the force file, e.g. cropped to whole cycles); ``n_last`` is ignored.
    n_expected : int, optional
        Rows the trimmed file should have (the length of the force time
        series); a mismatch is only reported.
    """
    if work_file is None or not Path(work_file).exists():
        logger.info("(*.1work file not found/skipped. No cross-check "
                    "against solver output)")
        return None
    wk = np.loadtxt(work_file, comments="#")
    if n_rows is not None:
        wk = wk[n_skip:n_skip + n_rows]
    else:
        if n_skip:
            wk = wk[n_skip:]
        if n_last:
            wk = wk[-n_last:]
    if n_expected is not None and len(wk) != n_expected:
        logger.info("Warning: Selected settings for *.1work file result "
                    "in dimension mismatch compared to force time series")
    return float(((wk[:, 2] + wk[:, 4]) / dt).mean())


def power_correlation_check(y: np.ndarray, t: np.ndarray,
                            Fx: np.ndarray, Fz: np.ndarray,
                            pod: PODResult,
                            reconstruct: Callable[[int], np.ndarray],
                            field_info: FieldInfo,
                            motion: ForcedMotion, amplitude: float,
                            omega: float, n_modes: int = 4,
                            r_values: Iterable[int] = (1, 2, 4),
                            work_file: Path | None = None,
                            n_skip: int = 0, n_last: None | int = None,
                            n_rows: None | int = None,
                            section_velocity: tuple[np.ndarray, np.ndarray]
                            | None = None,
                            ) -> PowerCheck:
    """Correlate aerodynamic power with the leading POD temporal coefficients.

    The instantaneous power transferred from the fluid to the prescribed
    blade motion is computed from the edgewise sectional force and the
    prescribed edgewise velocity,

        ``P(t) = integral( Fx * vx +  Fz * vz) dy``.

    Parameters
    ----------
    y, t : ndarray
        Spanwise coordinates and time vector.
    Fx : ndarray, shape (n_snapshots, n_sections)
        Edgewise sectional force.
    Fz : ndarray, shape (n_snapshots, n_sections)
        Flapwise sectional force.
    pod : PODResult
        POD results (its temporal coefficients are correlated with ``P(t)``).
    reconstruct : callable
        ``reconstruct(r)`` returns the rank-``r`` field in *physical* units
        (N/m), shape ``(n_points, n_snapshots)`. E.g. a
        :class:`~viv_rom.pod.preprocessing.PhysicalReconstructor`, which also
        undoes any normalisation.
    field_info : FieldInfo
        Needed to split a "combined" spatial mode back into its Fx and Fz
        parts.
    motion : ForcedMotion
        Prescribed motion shapes.
    amplitude : float
        Motion amplitude factor ``A``.
    omega : float
        Angular excitation frequency [rad/s].
    n_modes : int, optional
        Number of leading modes to correlate. Default is 4.
    r_values : iterable of int, optional
        Truncation levels for the sectional-energy reconstructions.
    work_file : Path or None, optional
        Solver ``*.1work`` file for validating the mean power. Skipped if
        ``None`` or non-existent.
    n_skip : int, optional
        Number of rows to skip at the beginning of the work file. Default is 0.
    n_last : None | int, optional
        Number or rows to keep after n_skip when reading the work file.
        If None, keep all rows. Default is None.
    n_rows : None | int, optional
        Keep exactly this many rows of the work file from ``n_skip`` on, the
        window of the force time series (``n_last`` is then ignored).
    section_velocity : (ndarray, ndarray), optional
        The prescribed velocity in the components of the frame ``reconstruct``
        and ``field_info`` are expressed in, each of shape ``(len(y),
        len(t))`` (see :func:`viv_rom.domain.frames.frame_velocity`). Default:
        the blade-frame velocity. ``Fx`` and ``Fz`` stay the blade-frame
        forces: the total power ``P(t)`` does not depend on the frame.
    """
    vx = motion.velocity(component="x", y=y, t=t, amplitude=amplitude,
                         omega=omega)
    vz = motion.velocity(component="z", y=y, t=t, amplitude=amplitude,
                         omega=omega)
    p_sectional = Fx * vx + Fz * vz  # [W/m]
    v_field = (vx, vz) if section_velocity is None else section_velocity
    P_total = np.trapezoid(p_sectional, y, axis=0)  # [W]
    mean_power = float(P_total.mean())

    mean_power_work = read_work_power(work_file, dt=t[1] - t[0],
                                      n_skip=n_skip, n_last=n_last,
                                      n_expected=len(P_total), n_rows=n_rows)

    n_corr = min(n_modes, pod.time_coeff.shape[0])
    correlations = np.array([np.corrcoef(P_total, pod.time_coeff[k, :])[0, 1]
                             for k in range(n_corr)])

    reconstructed = {}
    for r in r_values:
        p_rec = sectional_power(reconstruct(r), field_info,
                                *v_field)  # [W/m]

        reconstructed[r] = np.trapezoid(p_rec, t, axis=1)

    return PowerCheck(
        power=P_total,
        mean_power=mean_power,
        mean_power_work=mean_power_work,
        correlations=correlations,
        sectional_energy=np.trapezoid(p_sectional, t, axis=1),
        reconstructed_sectional_energy=reconstructed,
    )
