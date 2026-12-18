"""Reconstruction-error curves of the global POD basis.

Runs the global POD (``gpod``), the leave-one-out analysis (``loo``) and the
local PODs (``local``) of a parameter sweep and plots, for each error metric,
the reconstruction error versus the number of modes:

* normalized force field   (space the POD is computed in)
* physical force field     (N/m; only if a normalisation is applied)
* spanwise energy injection, aggregated by the rms over the span
* integrated (span-total) energy injection

and, with ``INJECTION_DIAGNOSTICS`` (they explain the energy-injection errors,
see the derivation of the injection error):

* unresolved motion shape ``|phi_perp(r)| / |phi|``: the part of the work
  weights (motion shape x quadrature / normalisation, ``case.work_weights()``)
  that the first r modes cannot represent, in the normalised space the POD
  modes are orthonormal in. The energy error is
  ``dE = int qdot(t) <f'(t), phi_perp> dt``, so a small ``|phi_perp|`` bounds
  it whatever the force-field error is. One curve per simulation (the
  normalisation differs per case); depends on the basis only, not on the
  dynamics of the simulation.
* off-phase part of the energy-injection error (one figure per entry of
  ``ENERGY_METRICS``): the part of ``dE`` that does *not* come from the
  fundamental (omega) of the residual in phase with the velocity
  ``cos(omega t)``, i.e. from its non-harmonic content, its quadrature
  component, the mean and the end effects of the finite window. Over whole
  periods this part vanishes in theory (it is only a leakage of the trapezoid
  rule), so it shows whether the error really is the in-phase content at
  omega. Same normalisation as the corresponding energy error.
* the three factors of the integrated (span-total) energy error: with
  ``Rbar_r = (I - P_r) int qdot(t) D'(t) dt`` (spatial pattern of the in-phase
  fundamental of the residual) the error is the dot product
  ``dE(r) = <w, R_r> = <w_perp(r), R_r>`` and hence
  ``|dE(r)| = |w_perp(r)| * |R_r| * |cos(theta_r)|``. Besides
  ``|phi_perp|/|phi|`` (above) the figures show
  ``|G_>r| / |G_>0| = |R_r| / |R_0|`` (how much in-phase content at
  omega the reconstruction still misses, relative to the whole fluctuation;
  ``G_k = int qdot a_k dt`` are the velocity-weighted coefficients of the
  modes) and ``|cos(theta_r)|`` (alignment of the unresolved motion shape
  and the missing in-phase pattern; no thresholds). The product of the three
  and ``|w| |R_0|`` is the span-total energy error in J. The factorisation
  needs a velocity of the form ``psi_i qdot(t)`` (blade-fixed frames); the
  run warns if the velocity is not of that form.

Every figure has one line per simulation, a shaded band between the smallest
and largest error over the simulations and horizontal dashed lines at the
error thresholds. The x-axis extends to the number of modes at which the
slowest simulation reaches the strictest threshold, either for every plot
separately or, with ``X_AXIS = "shared"``, as the largest of the gpod, loo
and local plots of a metric (same limits, directly comparable).

Output (folder ``.../gpod_error_curves`` of the sweep):

* ``error_curves_<gpod|loo|local>_<metric>.png``   one figure per analysis
  and metric
* ``error_curves_<gpod|loo|local>_summary.png``   (with
  ``INJECTION_DIAGNOSTICS``) the alignment, the unresolved work weight
  fraction, the relative in-phase residual and the relative error of the total
  energy injection in one axis: per metric the median over the simulations
  (line) and the min-max range (shaded), with the error thresholds
* ``error_curves_modes_required.txt``        tables: modes needed per
  threshold (one row per threshold, one column per simulation, plus the
  minimum and maximum), also printed to the console
* ``error_curves_config.json``               all settings of the run (user
  configuration, simulations found, package configs), written before the
  analysis starts

``gpod``: every simulation projected onto the global basis (fitted to all
simulations). ``loo``: projected onto the basis fitted without it. ``local``:
reconstructed with the modes of its own single-simulation POD (the best
possible rank-r basis of that simulation, a lower bound for the other two).

"Modes needed" follows the package convention (``modes_within_tolerance``):
the smallest ``r`` after which the error stays ``<= threshold`` for all
larger ``r`` (not the first time it crosses it: some curves are not monotonic).

Edit the user configuration below, then run ``python gpod_error_curves.py``.
To recreate an earlier run from its saved settings::

    python gpod_error_curves.py --config <output dir>/error_curves_config.json
    python gpod_error_curves.py --config ... -o other_dir   # other output dir
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import warnings
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np
import matplotlib.pyplot as plt

from viv_rom.loading import load_case
from viv_rom.gpod.discovery import discover_values
from viv_rom.gpod.snapshots import load_snapshots
from viv_rom.pod.config import PODConfig
from viv_rom.gpod import GlobalPODConfig
from viv_rom.parameters import sweep_parameter
from viv_rom.gpod.analysis import (analyse_snapshots,
                                   leave_one_out_snapshots)
from viv_rom.pod.core import modes_within_tolerance
from viv_rom.pod.energy_injection import resolve_metrics, trapezoid_weights


class Sweep(Enum):
    """Swept parameter: (config key, tag letter, axis label)."""
    WIND_SPEED = ("wind_speed", "u", "Wind speed [m/s]")
    PITCH = ("pitch", "p", "Pitch angle [deg]")
    INCLINATION = ("inclination", "i", "Inclination angle [deg]")

    def __init__(self, key: str, letter: str, label: str):
        self.key = key
        self.letter = letter
        self.label = label


class SweepMode(Enum):
    """Mode for which sweep values to use"""
    ALL = "Use all simulations which match the fixed parameters"
    VALUES = "Use specific values provided via SWEEP_VALUES"


class XAxisMode(Enum):
    """Limit of the x-axis (number of modes)
    individual: every plot extends to the number of modes its own slowest
                simulation needs for the strictest threshold
    shared:     the plots of one metric (gpod, loo and local) all use the
                largest of these limits, so they can be compared directly
    full:       Include all modes from the basis.
    """
    INDIVIDUAL = "Based on each plots own slowest simulation"
    SHARED = "Based on the slowest simulation across gpod, loo and local"
    FULL = "Entire basis size"


class YAxisMode(Enum):
    """Limits of the error axis
    thresholds: from just below the strictest error threshold up to above the
                loosest one (or the largest error). Errors below the strictest
                threshold are cut off; that is what happens to a curve that
                keeps falling on an x-axis shared with slower plots.
    data:       from the data: the lower limit is the decade of the smallest
                error shown (at most 7 decades below the top), so the whole
                curves are visible. Thresholds outside this range are not
                drawn."""
    THRESHOLDS = "Based on the error thresholds"
    DATA = "Based on the smallest and largest error shown"


# =============================================================================
# User configuration
# =============================================================================
SWEEP = Sweep.PITCH
SWEEP_MODE = SweepMode.VALUES

# Values of the swept parameter
SWEEP_VALUES: dict[Sweep, list[float]] = {
    Sweep.WIND_SPEED: list(range(8, 23)),
    # Sweep.PITCH: [70, 80, 90, 100, 110],
    Sweep.PITCH: [70.0, 75.0, 77.5, 80.0, 82.5, 85.0, 87.5,
                  90.0,
                  92.5, 95.0, 97.5, 100.0, 102.5, 105.0, 110.0],
    Sweep.INCLINATION: [10, 20, 30, 40, 50, 60, 80],
}

# Fixed parameters (the entry of the swept parameter is ignored)
BASE_PARAMS: dict[str, float] = dict(
    # amplitude=1.0 if SWEEP is Sweep.WIND_SPEED else 0.5,
    amplitude=1.0,
    pitch=85,
    inclination=60,
    wind_speed=18,
)

# Folder with the *.1HY files for each sweep
DATA_DIR = Path(__file__).parent.parent.parent / "data"
DATA_DIRS: dict[Sweep, Path] = {
    Sweep.WIND_SPEED: DATA_DIR / "p85i50_a1p00_usweep",
    # Sweep.PITCH: DATA_DIR / "a0p50_u18p00_extended",
    Sweep.PITCH: DATA_DIR / "a1p00_u18p00",
    Sweep.INCLINATION: DATA_DIR / "a0p50_u18p00_extended",
}

POD_FIELD = "combined"
# NORMALIZER = ()
NORMALIZER = ("work",)
# NORMALIZER = ("dynamic_pressure", "work")
FRAME = "blade"
# FRAME = "motion"

R_ROOT = 2.8       # [m] Blade root radius
F_FORCING = .67    # [Hz] Forcing frequency (= first edgewise natural freq.)
DT = 1/F_FORCING/200 if SWEEP is Sweep.WIND_SPEED else .006  # [s] Time step
N_SKIP_PERIODS = 2  # How many periods to skip at the beginning of each file
BLADE_FILE = Path(__file__).parent / "data" / "IEA_10MW" \
    / "IEA-10-198-RWT.yaml"

PER_PERIOD = 1/(DT*F_FORCING)
N_SKIP = int(np.floor(N_SKIP_PERIODS * PER_PERIOD))  # Time steps to skip
FILE_PATTERN = "piau"          # Naming of the .1HY files (see cfd_reader)

# -----------------------------------------------------------------------------
# Global POD
# -----------------------------------------------------------------------------
CENTERING = "case"           # "case", "global" or "none"
WEIGHTING = "time_average"   # "time_average", "snapshots" or "unit_energy"
# Modes of the basis that are analysed (None: all). Must be large enough for
# every simulation to reach the strictest threshold, otherwise the table
# shows ">N" and the x-axis ends at N.
N_MODES_MAX: int | None = None

RUN_LOO = True               # Also run the leave-one-out analysis
RUN_LOCAL = True             # Also the local (single-simulation) PODs

# -----------------------------------------------------------------------------
# Error metrics and thresholds
# -----------------------------------------------------------------------------
# Reconstruction error thresholds (0.01 = 1 % error)
ERROR_THRESHOLDS = (0.01, 0.03, 0.05, 0.07, 0.09)

# Error of the force field: "rms" (relative rms error) or "energy" (share of
# the fluctuation energy that is not captured)
FORCE_METRIC = "energy"
# Aggregation of the energy-injection error: "rms" (rms over the span of the
# station errors) and/or "total" (error of the span-integrated energy)
ENERGY_METRICS = ("rms", "total")
# Also plot |phi_perp(r)|/|phi| and the off-phase part of the energy-injection
# errors (see the module docstring). They are computed from the snapshots of
# every simulation, which costs one extra pass per analysis.
INJECTION_DIAGNOSTICS = True

# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------
LOG_Y = True            # logarithmic error axis
Y_TOP_MAX_PERCENT = 200.0   # upper limit of the error axis (errors above are
#                             cut off, e.g. the huge energy errors of r = 0)
FIG_SIZE = (7.5, 4.8)
DPI = 150

X_AXIS = XAxisMode.SHARED
# Limits of the error axis of all plots. THRESHOLDS crops the curves below the
# strictest threshold; DATA shows them down to their smallest error (metrics
# with ``auto_ylim`` always use the data). Y_MIN_DICT overrides the lower limit
Y_AXIS = YAxisMode.DATA
Y_MIN_DICT = {"force_normalized": {"local": None, "gpod": None, "loo": None},
              "force_physical": {"local": None, "gpod": None, "loo": None},
              "energy_rms": {"local": None, "gpod": None, "loo": None},
              "energy_total": {"local": None, "gpod": None, "loo": None},
              "energy_offphase_rms": {"local": None, "gpod": 1e-4,
                                      "loo": 1e-4},
              "energy_offphase_total": {"local": None, "gpod": None,
                                        "loo": None},
              "phi_perp": {"local": 1e0, "gpod": 1e0, "loo": 1e0},
              "inphase_residual": {"local": None, "gpod": None, "loo": None},
              "alignment": {"local": None, "gpod": None, "loo": None},
              "summary": {"local": None, "gpod": None, "loo": None}}
Y_MAX_DICT = {"force_normalized": {"local": None, "gpod": None, "loo": None},
              "force_physical": {"local": None, "gpod": None, "loo": None},
              "energy_rms": {"local": None, "gpod": None, "loo": None},
              "energy_total": {"local": None, "gpod": None, "loo": None},
              "energy_offphase_rms": {"local": None, "gpod": None,
                                      "loo": None},
              "energy_offphase_total": {"local": None, "gpod": None,
                                        "loo": None},
              "phi_perp": {"local": None, "gpod": None, "loo": None},
              "inphase_residual": {"local": None, "gpod": None, "loo": None},
              "alignment": {"local": 100, "gpod": 100, "loo": 100},
              "summary": {"local": None, "gpod": None, "loo": None}}

# Metrics of the summary figure (all in one axis): (metric key, legend label,
# colour). Metrics that were not computed are left out.
SUMMARY_METRICS = (
    ("alignment", r"Alignment $|\cos\,\theta_r|$", "#0072B2"),
    ("phi_perp", r"Unresolved work weight $\|\varphi_\perp\|/\|\varphi\|$",
     "#E69F00"),
    ("inphase_residual",
     r"Relative in-phase residual $\|G_{>r}\|/\|G_{>0}\|$", "#009E73"),
    ("energy_total", "Relative error of the total energy injection",
     "#CC79A7"),
)


# =============================================================================
# Case configs
# =============================================================================
def output_root(sweep: Sweep, config: PODConfig) -> Path:
    if sweep is Sweep.WIND_SPEED:
        ws = "_uXX"
    else:
        ws = f"_u{config.wind_speed:02g}"
    path = Path(__file__).parent.parent.parent / "results" \
        / DATA_DIRS[sweep].relative_to(DATA_DIR) \
        / f"{sweep.key}_sweep" \
        / (config.masked_case(sweep.key) + ws)
    return path


def base_config(sweep: Sweep) -> PODConfig:
    """Config of one simulation of the sweep (the fixed parameters; the entry
    of the swept parameter is only a placeholder)."""
    if NORMALIZER:
        normalizer = (NORMALIZER,) if isinstance(NORMALIZER, str) \
            else NORMALIZER
    else:
        normalizer = ()
    tolerance = min(ERROR_THRESHOLDS)   # only used for the package summaries
    return PODConfig(
        data_dir=DATA_DIRS[sweep], file_pattern=FILE_PATTERN,
        n_skip=N_SKIP, y_root=R_ROOT, f_forcing=F_FORCING,
        blade_file=BLADE_FILE, frame=FRAME, field=POD_FIELD,
        normalization=normalizer,
        energy_tolerance=tolerance, energy_error_metrics=ENERGY_METRICS,
        force_tolerance=tolerance, force_error_metrics=(FORCE_METRIC,),
        do_power_check=False, phase_modes=0,
        **BASE_PARAMS)


def sweep_values(sweep: Sweep, base: PODConfig) -> list[int]:
    """The simulations of the pool."""
    if SWEEP_MODE is SweepMode.VALUES:
        return [float(v) for v in SWEEP_VALUES[sweep]]
    values = discover_values(base, sweep.key)
    if not values:
        fixed = {k: v for k, v in BASE_PARAMS.items() if k != sweep.key}
        raise SystemExit(
            f"No simulation of the {sweep.key} sweep found in "
            f"{base.data_dir} for the fixed parameters {fixed}.")
    return list(values)


def build_config(sweep: Sweep | None = None) -> GlobalPODConfig:
    sweep = sweep or SWEEP
    base = base_config(sweep)
    return GlobalPODConfig(
        base=base, parameter=sweep.key, values=sweep_values(sweep, base),
        centering=CENTERING, weighting=WEIGHTING, compute_local=RUN_LOCAL,
        n_modes_keep=N_MODES_MAX, energy_comparison_metrics=ENERGY_METRICS)


# =============================================================================
# Error metrics
# =============================================================================
@dataclass(frozen=True)
class ErrorMetric:
    """One error metric: how to get its curves from a gpod / loo result.

    Attributes
    ----------
    key : str
        Used in file names.
    title : str
        Figure title (may contain mathtext).
    ylabel : str
        Label of the error axis.
    curves : callable
        ``curves(result)`` returns the error (fraction, not %) of every
        simulation after ``r = 0..n`` modes, shape ``(n_cases, n + 1)``.
    table_title : str
        Heading of the modes-needed table (default: ``title``; no mathtext).
    table : bool
        Whether the metric has a modes-needed table and an x-axis limit of
        its own (otherwise it follows the limit of the other metrics).
    auto_ylim : bool
        Take the limits of the error axis from the data instead of the
        thresholds, for errors far below them.
    thresholds : bool
        Whether the error thresholds are drawn (False for quantities that are
        no errors, e.g. a cosine).
    log_y : None | bool
        Whether the y-axis should be logarithmic. If None, use global
        setting ``LOG_Y``.
    """
    key: str                     # used in file names
    title: str                   # figure title (may contain mathtext)
    ylabel: str
    curves: Callable[[object], np.ndarray]
    table_title: str = ""        # table heading (default: title)
    table: bool = True           # modes-needed table, own x-axis limit
    auto_ylim: bool = False      # y-axis from the data, not the thresholds
    thresholds: bool = True      # draw the error thresholds
    log_y: bool | None = None    # Use global setting LOG_Y

    @property
    def heading(self) -> str:
        return self.table_title or self.title


class Curves:
    """An analysis result together with curves computed from the snapshots.

    Everything that is not defined here is read from the wrapped result, so
    the metrics can treat it like the result itself.

    Parameters
    ----------
    result : GlobalPODResult or LeaveOneOutResult or LocalErrors
        The analysis result.
    extra : dict of {str: ndarray, shape (n_cases, n_modes + 1)}, optional
        Curves that need the snapshots of the simulations (see
        :func:`injection_curves`); read by the metrics as ``res.extra``.
    """

    def __init__(self, result, extra: dict[str, np.ndarray] | None = None):
        self._result = result
        self.extra = extra or {}

    def __getattr__(self, name):
        # Only called for attributes not found on the wrapper itself; the
        # guard avoids endless recursion while the wrapper is being built
        if name == "_result":
            raise AttributeError(name)
        return getattr(self._result, name)


def _energy_curves(result, name: str) -> np.ndarray:
    """``(n_cases, n + 1)`` energy-injection error of metric ``name``."""
    curves = []
    for case in result.cases:
        if case.energy is None:
            raise ValueError("The result has no energy-injection analysis "
                             "(PODConfig.do_energy_analysis is off).")
        curves.append(case.energy.curves[name])
    n = min(len(c) for c in curves)
    return np.array([c[:n] for c in curves])


class LocalErrors:
    """The local PODs of a global result, seen like a gpod / loo result.

    Every simulation is reconstructed with the modes of its own
    single-simulation POD (``case.local``, needs ``compute_local``); what the
    metrics read (``values``, ``cases`` with ``.force`` / ``.energy``,
    ``error_spaces``, ``force_error``) is provided here.
    """

    def __init__(self, result):
        self.values = result.values
        self.cases = tuple(c.local for c in result.cases)

    @property
    def error_spaces(self) -> tuple[str, ...]:
        return self.cases[0].force.spaces

    def force_error(self, space: str, metric: str) -> np.ndarray:
        curves = [c.force.curve(space, metric) for c in self.cases]
        n = min(len(c) for c in curves)   # modes: min(n_points, n_snapshots)
        return np.array([c[:n] for c in curves])


_ENERGY_TITLES = {
    "rms": ("Spanwise energy injection", "rms over span"),
    "total": ("Integrated energy injection", "span total"),
}


def build_metrics(result) -> list[ErrorMetric]:
    """The four error metrics (those not available are skipped)."""
    metric_name = {"rms": "rms error", "energy": "energy error"}.get(
        FORCE_METRIC, f"{FORCE_METRIC} error")
    metrics = []
    for space, label in (("normalized", "Normalized force field"),
                         ("physical", "Physical force field")):
        if space not in result.error_spaces:
            logging.warning("No %s force error (no normalisation applied?): "
                            "skipped.", space)
            continue
        metrics.append(ErrorMetric(
            key=f"force_{space}", title=label,
            ylabel=f"{label.split()[0]} force {metric_name} [%]",
            curves=lambda res, s=space: res.force_error(s, FORCE_METRIC)))
    for name in ENERGY_METRICS:
        title, how = _ENERGY_TITLES.get(
            name, ("Energy injection", f"{name} error"))
        metrics.append(ErrorMetric(
            key=f"energy_{name}", title=f"{title} ({how})",
            ylabel=f"{title} error [%]",
            curves=lambda res, n=name: _energy_curves(res, n)))

    # Diagnostics that need the snapshots (only present if the run computed
    # them, see INJECTION_DIAGNOSTICS)
    extra = getattr(result, "extra", {})
    # How much of the motion shape the first r modes cannot represent
    if "phi_perp" in extra:
        metrics.append(ErrorMetric(
            key="phi_perp",
            title=r"Unresolved motion shape $\|\varphi_\perp(r)\|"
                  r"/\|\varphi\|$",
            ylabel=r"$\|\varphi_\perp\|/\|\varphi\|$ [%]",
            curves=lambda res: res.extra["phi_perp"],
            table_title="Unresolved motion shape |phi_perp(r)|/|phi|",
            thresholds=False))
    # The other two factors of the integrated energy error (|dE| = |phi_perp|
    # * |Rbar_r| * |cos theta_r|)
    if "inphase_residual" in extra:
        metrics.append(ErrorMetric(
            key="inphase_residual",
            title=r"In-phase content of the residual "
                  r"$\|G_{>r}\|/\|G_{>0}\|$",
            ylabel=r"$\|G_{>r}\|/\|G_{>0}\|$ [%]",
            curves=lambda res: res.extra["inphase_residual"],
            table_title="In-phase content of the residual |G_>r|/|G_>0|",
            thresholds=False))
    if "alignment" in extra:
        metrics.append(ErrorMetric(
            key="alignment",
            title=r"Alignment of the unresolved motion shape and the "
                  r"in-phase residual $|\cos\,\theta_r|$",
            ylabel=r"$|\cos\,\theta_r|$ [%]",
            curves=lambda res: res.extra["alignment"],
            table=False, auto_ylim=True, log_y=False, thresholds=False))
    # Error of every energy metric that stems from non-harmonic or
    # out-of-phase content (one per aggregation, like the energy metrics)
    for name in ENERGY_METRICS:
        if f"offphase_{name}" not in extra:
            continue
        title, how = _ENERGY_TITLES.get(
            name, ("Energy injection", f"{name} error"))
        metrics.append(ErrorMetric(
            key=f"energy_offphase_{name}",
            title=f"{title} ({how}):\nnon-harmonic / out-of-phase part",
            ylabel=f"{title} error, off-phase part [%]",
            curves=lambda res, n=name: res.extra[f"offphase_{n}"],
            table=False, auto_ylim=True))
    return metrics


# =============================================================================
# Why the energy injection is (not) reconstructed: motion shape and phase
# =============================================================================
# Notation (everything in the normalised space, in which the POD modes are
# orthonormal; ``s_i`` is the normalisation factor of point ``i``):
#
#   V_it = tau_t * v_it / s_i      velocity x time-quadrature weight / scaling
#   D'                             fluctuation that was decomposed
#   P_r                            projector onto the leading r modes
#
# The energy of a normalised field X at station j is sum_t V_it X_it (summed
# over the components of the station); integrating it over the span with the
# trapezoid weights gives exactly what ``energy_injection_analysis`` computes.
# The mean and the normalisation cancel in the error of a rank-r
# reconstruction, which is the energy of the residual (I - P_r) D':
#
#   dE_j(r) = sum_t V_it [(I - P_r) D']_it
#
# If the velocity is separable, v_i(t) = psi_i * qdot(t), the span total is
#
#   dE(r) = int qdot(t) <(I - P_r) D'(t), w> dt
#         = int qdot(t) <D'(t), w_perp(r)> dt,
#
# with the work weights w = quad * psi / s (``case.work_weights()``) and
# w_perp(r) = (I - P_r) w the part of w that the first r modes cannot
# represent.
def unresolved_fraction(modes: np.ndarray, work_weights: np.ndarray
                        ) -> np.ndarray:
    """Share of the work weights that the leading modes cannot represent.

    Computes ``||w_perp(r)|| / ||w||`` for ``r = 0, ..., n_modes``, where
    ``w_perp(r) = (I - P_r) w`` is the part of the work weights ``w`` (the
    motion shape in the normalised space) that is orthogonal to the leading
    ``r`` modes.

    Parameters
    ----------
    modes : ndarray, shape (n_points, n_modes)
        Orthonormal spatial modes in the normalised space, in the order they
        are kept.
    work_weights : ndarray, shape (n_points,)
        Work weights ``w`` of the simulation (``case.work_weights()``).

    Returns
    -------
    ndarray, shape (n_modes + 1,)
        ``||w_perp(r)|| / ||w||`` for ``r = 0..n_modes``: 1 without any mode
        (``r = 0``), 0 if the modes span ``w`` completely. NaN if ``w`` is
        zero.
    """
    work_weights = np.asarray(work_weights, dtype=float)
    norm = float(np.linalg.norm(work_weights))
    if norm <= 0:
        return np.full(modes.shape[1] + 1, np.nan)
    return unresolved_norms(modes, work_weights) / norm


def fold_stations(per_point_values: np.ndarray, field_info) -> np.ndarray:
    """Combine the components of every station of a per-point quantity.

    Parameters
    ----------
    per_point_values : ndarray, shape (..., n_points)
        A quantity per point of the snapshot matrix (last axis).
    field_info : FieldInfo
        Layout of the snapshot matrix.

    Returns
    -------
    ndarray, shape (..., n_sections)
        For a combined field the two components of each station are added
        (energies of the same station add up); a single-component field is
        returned unchanged.
    """
    if field_info.kind == "combined":
        n_sections = field_info.n
        return (per_point_values[..., :n_sections]
                + per_point_values[..., n_sections:])
    return per_point_values


@dataclass(frozen=True, eq=False)
class InjectionSetup:
    """Quantities of one simulation that its energy-injection errors need.

    All fields live in the normalised space of the POD.

    Attributes
    ----------
    weighted_velocity : ndarray, shape (n_points, n_t)
        ``V_it``: prescribed velocity of point ``i`` at time step ``t``,
        multiplied by the time-quadrature weight and divided by the scaling
        factor of the point. ``sum_t V_it X_it`` is the energy of a
        normalised field ``X`` at that point.
    velocity_time_function : ndarray, shape (n_t,)
        Time function of the velocity, ``cos(omega t)``, with the absolute
        time of the force file (the phase the CFD motion was prescribed
        with).
    station_energy : ndarray, shape (n_sections,)
        Energy injection ``E_j`` of the raw field at every station [J/m].
    work_weights : ndarray, shape (n_points,)
        Work weights ``w`` (``case.work_weights()``).
    field_info : FieldInfo
        Layout of the snapshot matrix.
    y : ndarray, shape (n_sections,)
        Spanwise station positions [m].
    """
    weighted_velocity: np.ndarray
    velocity_time_function: np.ndarray
    station_energy: np.ndarray
    work_weights: np.ndarray
    field_info: object
    y: np.ndarray


def injection_setup(case) -> InjectionSetup:
    """Collect what the energy errors of one simulation need.

    Parameters
    ----------
    case : CaseSnapshots
        The prepared simulation (raw field, scaling, frame, motion).

    Returns
    -------
    InjectionSetup
    """
    field_info = case.field_info

    # Velocity in the components of the field, laid out like the snapshot
    # matrix (both components stacked for a combined field)
    velocity_first, velocity_second = case.section_velocity()
    velocity = field_info.layout(velocity_first, velocity_second)

    # Fold the time quadrature (trapezoid) and the undoing of the
    # normalisation into the velocity: sum_t V * normalised_field is then the
    # energy of the physical field
    time_weights = trapezoid_weights(case.t)
    weighted_velocity = velocity * time_weights[None, :] \
        / case.scaling.factors[:, None]

    # Energy of the raw field per station (components of a station added)
    energy_per_point = np.einsum("it,it->i", weighted_velocity, case.scaled)
    station_energy = fold_stations(energy_per_point, field_info)

    # The velocity of the forced motion is proportional to cos(omega t) in
    # the absolute time of the force file
    angular_frequency = 2 * np.pi * case.config.f_forcing
    velocity_time_function = np.cos(angular_frequency * case.t)

    return InjectionSetup(
        weighted_velocity=weighted_velocity,
        velocity_time_function=velocity_time_function,
        station_energy=station_energy, work_weights=case.work_weights(),
        field_info=field_info, y=case.y)


def injection_station_errors(setup: InjectionSetup, modes: np.ndarray,
                             fluctuation: np.ndarray
                             ) -> tuple[np.ndarray, np.ndarray]:
    """Station energy error of a reconstruction and its in-phase part.

    The reconstruction with ``r`` modes leaves the residual
    ``(I - P_r) D'``; its energy is the error of the energy injection (the
    mean is reproduced exactly and cancels). The in-phase part is the error
    of the *fundamental in phase with the velocity* of the fluctuation,
    ``alpha_i cos(omega t)``, where ``alpha_i`` is the least-squares
    amplitude of ``D'_i`` at ``cos(omega t)`` (the discrete Fourier
    coefficient for whole periods). What is left, ``error - in-phase part``,
    is the error due to everything else: harmonics, broadband content, the
    quadrature component (``sin(omega t)``), the mean and the end effects of
    the trapezoid rule.

    Parameters
    ----------
    setup : InjectionSetup
        See :func:`injection_setup`.
    modes : ndarray, shape (n_points, n_modes)
        Orthonormal spatial modes in the normalised space, in the order they
        are kept.
    fluctuation : ndarray, shape (n_points, n_t)
        The (normalised, centred) field that is projected onto ``modes``.

    Returns
    -------
    energy_error : ndarray, shape (n_modes + 1, n_sections)
        ``E_j - E_rec_j(r)`` [J/m] after ``r = 0..n_modes`` modes (``r = 0``:
        only the mean, i.e. the energy of the whole fluctuation).
    energy_error_inphase : ndarray, shape (n_modes + 1, n_sections)
        The part of ``energy_error`` due to the in-phase fundamental.
    """
    weighted_velocity = setup.weighted_velocity
    velocity_time_function = setup.velocity_time_function
    n_points = weighted_velocity.shape[0]
    zero_modes_row = np.zeros((1, n_points))   # r = 0: nothing reconstructed

    # --- Error of the whole fluctuation ------------------------------------
    # Temporal coefficient of every mode
    temporal_coefficients = modes.T @ fluctuation          # (n_modes, n_t)
    # sum_t V_it a_kt: energy of the coefficient of mode k at point i
    coefficient_energy = weighted_velocity @ temporal_coefficients.T
    # Energy per point of the whole fluctuation
    fluctuation_energy = np.einsum("it,it->i", weighted_velocity, fluctuation)
    # Energy of mode k at point i is mode_ik * coefficient_energy_ik; summed
    # over the first r modes it is the energy of the reconstruction. The
    # error is what the reconstruction misses of the fluctuation's energy.
    captured_energy = np.cumsum(modes * coefficient_energy, axis=1).T
    energy_error = fluctuation_energy[None, :] \
        - np.vstack([zero_modes_row, captured_energy])

    # --- Error of the fundamental in phase with the velocity ---------------
    # Amplitude of every point at cos(omega t) (least squares over the record)
    inphase_amplitude = fluctuation @ velocity_time_function \
        / (velocity_time_function @ velocity_time_function)
    # sum_t V_it cos(omega t): energy per unit amplitude at cos(omega t)
    energy_per_unit_amplitude = weighted_velocity @ velocity_time_function
    # Part of the in-phase amplitude the first r modes reconstruct
    reconstructed_amplitude = np.cumsum(
        modes * (modes.T @ inphase_amplitude), axis=1).T
    # The unreconstructed amplitude times its energy per unit amplitude is
    # the error of the in-phase fundamental
    energy_error_inphase = energy_per_unit_amplitude[None, :] * (
        inphase_amplitude[None, :]
        - np.vstack([zero_modes_row, reconstructed_amplitude]))

    field_info = setup.field_info
    return (fold_stations(energy_error, field_info),
            fold_stations(energy_error_inphase, field_info))


def unresolved_norms(modes: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Norm of the part of ``vector`` the leading modes cannot represent.

    Same computation as :func:`unresolved_fraction`, but returns the absolute
    norm ``||(I - P_r) v||`` for ``r = 0, ..., n_modes``.

    Parameters
    ----------
    modes : ndarray, shape (n_points, n_modes)
        Orthonormal spatial modes in the normalised space.
    vector : ndarray, shape (n_points,)

    Returns
    -------
    ndarray, shape (n_modes + 1,)
    """
    vector = np.asarray(vector, dtype=float)
    squared_norm = float(vector @ vector)
    projections = modes.T @ vector
    squared_projections = projections * projections
    # Reversed cumulative sum: no round-off from "total - captured"
    energy_of_remaining_modes = np.cumsum(squared_projections[::-1])[::-1]
    energy_outside_basis = squared_norm - float(squared_projections.sum())
    if energy_outside_basis <= 1e-12 * squared_norm:
        energy_outside_basis = 0.0
    return np.sqrt(np.append(energy_of_remaining_modes, 0.0)
                   + energy_outside_basis)


def injection_error_factors(setup: InjectionSetup, modes: np.ndarray,
                            fluctuation: np.ndarray) -> dict:
    """The three factors of the span-total energy-injection error.

    With the work weights ``w`` and the time function ``g_t = tau_t qdot_t``
    of the velocity (``tau``: time-quadrature weights; the velocity is
    ``psi_i qdot(t)``, so the span-weighted velocity is ``w g^T``), the
    energy error after ``r`` modes is

        dE(r) = sum_t g_t <w, (I - P_r) D'_t> = <w, Rbar_r>
              = <w_perp(r), Rbar_r>,

    where ``Rbar_r = (I - P_r) Rbar_0`` with ``Rbar_0 = sum_t g_t D'_t`` is
    the spatial pattern of the in-phase fundamental of the residual (the
    time integral of the residual weighted with the velocity), and
    ``w_perp(r) = (I - P_r) w``; the second equality holds because ``Rbar_r``
    is orthogonal to the first ``r`` modes. The Cauchy-Schwarz form is

        |dE(r)| = ||w_perp(r)|| * ||Rbar_r|| * |cos(theta_r)|.

    In the basis of the modes ``Rbar_r`` has the components
    ``G_k = sum_t g_t a_k(t)`` (``k > r``; plus a part outside the basis for
    a simulation that is not in its span), so ``||Rbar_r|| = ||G_>r||``.

    Parameters
    ----------
    setup : InjectionSetup
        See :func:`injection_setup`.
    modes : ndarray, shape (n_points, n_modes)
        Orthonormal spatial modes in the normalised space, in the order they
        are kept.
    fluctuation : ndarray, shape (n_points, n_t)
        The (normalised, centred) field that is projected onto ``modes``.

    Returns
    -------
    dict
        ``"phi_perp"``: ``||w_perp(r)|| / ||w||``; ``"inphase_residual"``:
        ``||Rbar_r|| / ||Rbar_0||``; ``"alignment"``: ``|cos(theta_r)|``
        (NaN where one of the vectors vanishes); ``"energy_error"``: the
        signed ``dE(r)`` [J]; all shape ``(n_modes + 1,)``. ``"separability"``
        (float): relative distance of the span-weighted velocity from the
        product ``w g^T``; the factors are only exact if it is ~0.
    """
    work_weights = setup.work_weights

    # Span-weighted velocity, one entry per point and time step: the energy
    # of a normalised field X over the whole span is the sum of this times X
    span_quadrature = trapezoid_weights(setup.y)
    span_weighted_velocity = setup.field_info.layout(
        span_quadrature, span_quadrature)[:, None] * setup.weighted_velocity

    # Time function g of the best product work_weights * g^T; exact (and the
    # factorisation valid) if the velocity is psi_i * qdot(t)
    # E.g. if a frame is used in which the
    squared_weights = float(work_weights @ work_weights)
    time_function = span_weighted_velocity.T @ work_weights / squared_weights
    mismatch = span_weighted_velocity \
        - np.outer(work_weights, time_function)
    separability = float(np.linalg.norm(mismatch)
                         / np.linalg.norm(span_weighted_velocity))

    # In-phase pattern of the whole fluctuation, R_0 = ∫ q_dot f' dt
    inphase_pattern = fluctuation @ time_function

    # Components of w and R_0 along every mode; <w, P_r R_0> is the sum
    # of their products over the first r modes
    # ΔE = <w, R> = <w, (I − P_r) R_0>
    #    = <w, R_0> − sum_(k<=r) <ψ_k, w> * <ψ_k, R_0>
    weight_components = modes.T @ work_weights  # <ψ_k, w>
    pattern_components = modes.T @ inphase_pattern  # <ψ_k, R_0>
    energy_error = float(work_weights @ inphase_pattern) - np.append(
        0.0, np.cumsum(weight_components * pattern_components))

    unresolved_weights = unresolved_norms(modes, work_weights) # ||w_perp(r)||
    unresolved_pattern = unresolved_norms(modes, inphase_pattern)  # ||R(r)||
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = energy_error / (unresolved_weights * unresolved_pattern)
    # Round-off can push |cos| marginally above 1; NaN where undefined
    alignment = np.minimum(np.abs(cosine), 1.0)

    return {"phi_perp": unresolved_weights / np.sqrt(squared_weights),
            "inphase_residual": unresolved_pattern / unresolved_pattern[0],
            "alignment": alignment, "energy_error": energy_error,
            "separability": separability}


def injection_curves_of(case, modes: np.ndarray, fluctuation: np.ndarray,
                        error_metrics: dict, package_energy=None) -> dict:
    """Factors of the energy error and off-phase errors of one simulation.

    Parameters
    ----------
    case : CaseSnapshots
        The simulation.
    modes : ndarray, shape (n_points, n_modes)
        Orthonormal spatial modes in the normalised space (the basis the
        simulation is reconstructed with).
    fluctuation : ndarray, shape (n_points, n_t)
        The (normalised, centred) field that is projected onto ``modes``.
    error_metrics : dict of {str: callable}
        Energy-error metrics (see
        :func:`viv_rom.pod.energy_injection.resolve_metrics`): each maps
        ``(reconstructed, original, y)`` to one error per truncation.
    package_energy : EnergyInjection, optional
        The package's energy-injection analysis of the same reconstruction.
        If given, the total error computed here is compared with its curves
        and a warning is logged when they differ.

    Returns
    -------
    dict of {str: ndarray, shape (n_modes + 1,)}
        ``"phi_perp"``, ``"inphase_residual"`` and ``"alignment"``: the
        three factors of the span-total energy error, see
        :func:`injection_error_factors`. ``"offphase_<name>"`` for every
        metric ``name``: the error the metric gives when only the off-phase
        part of the energy error is counted.
    """
    setup = injection_setup(case)
    energy_error, energy_error_inphase = injection_station_errors(
        setup, modes, fluctuation)
    raw_station_energy = setup.station_energy
    # Error due to everything but the in-phase fundamental
    energy_error_offphase = energy_error - energy_error_inphase

    factors = injection_error_factors(setup, modes, fluctuation)
    curves = {name: factors[name]
              for name in ("phi_perp", "inphase_residual", "alignment")}

    # Self-check: the signed error of the factorisation must be the span
    # integral of the station errors above
    span_error = np.trapezoid(energy_error, setup.y, axis=1)
    scale = np.max(np.abs(span_error))
    if scale > 0 and not np.allclose(factors["energy_error"], span_error,
                                     rtol=0, atol=1e-6 * scale):
        logging.warning(
            "  case %s: the energy error is not the product of the "
            "factors (velocity not of the form psi_i qdot(t): distance "
            "%.3g); the three factors are only approximate for it.",
            case.value, factors["separability"])
    for name, metric in error_metrics.items():
        # The metrics compare a reconstructed with the original energy, so
        # hand them an energy that is off by exactly the error to be judged
        curves[f"offphase_{name}"] = metric(
            raw_station_energy - energy_error_offphase, raw_station_energy,
            setup.y)

        # Self-check: the total error from this module must reproduce the
        # one of the package, otherwise the off-phase curves are meaningless
        if package_energy is None or name not in package_energy.curves:
            continue
        own_total_error = metric(raw_station_energy - energy_error,
                                 raw_station_energy, setup.y)
        package_total_error = package_energy.curves[name]
        n_compared = min(len(own_total_error), len(package_total_error))
        own_total_error = own_total_error[:n_compared]
        package_total_error = package_total_error[:n_compared]
        comparable = np.isfinite(own_total_error) \
            & np.isfinite(package_total_error)
        if not np.allclose(own_total_error[comparable],
                           package_total_error[comparable],
                           rtol=1e-6, atol=1e-9):
            largest_difference = np.max(np.abs(
                own_total_error[comparable] - package_total_error[comparable]))
            logging.warning(
                "  case %s: %s energy error differs from the package "
                "analysis (max |diff| %.3g); check the off-phase curves.",
                case.value, name, largest_difference)
    return curves


def injection_curves(cases, analyses) -> dict[str, dict[str, np.ndarray]]:
    """Extra curves of every analysis (gpod, loo, local).

    Parameters
    ----------
    cases : sequence of CaseSnapshots
        The simulations, in the order of the results in ``analyses``.
    analyses : sequence of (str, str, object)
        ``(key, title, result)`` as built in :func:`run`: ``result`` is a
        ``GlobalPODResult``, a ``LeaveOneOutResult`` or a
        :class:`LocalErrors`.

    Returns
    -------
    dict of {str: dict of {str: ndarray, shape (n_cases, n_modes + 1)}}
        ``{analysis key: {curve name: curves of all simulations}}``; the
        names are those of :func:`injection_curves_of`.
    """
    from viv_rom.gpod.results import LeaveOneOutResult
    from viv_rom.pod.preprocessing import remove_mean

    # Energy-error metrics of the run, with the reference scale of the config
    reference = getattr(cases[0].config, "energy_error_reference", "peak")
    error_metrics = resolve_metrics(ENERGY_METRICS, reference)

    curves_by_analysis = {}
    for key, _, result in analyses:
        curves_per_case = []
        for case_index, case in enumerate(cases):
            # The basis the case is reconstructed with and the fluctuation
            # that is projected onto it
            if isinstance(result, LocalErrors):
                # Own single-simulation POD: its own mean removed
                modes = result.cases[case_index].pod.modes
                fluctuation = remove_mean(case.scaled)[0]
            else:
                # Global basis: all simulations (gpod) or all others (loo)
                basis = result.bases[case_index] \
                    if isinstance(result, LeaveOneOutResult) else result.basis
                modes = basis.modes
                fluctuation = basis.fluctuation(case)[0]
            curves_per_case.append(injection_curves_of(
                case, modes, fluctuation, error_metrics,
                package_energy=result.cases[case_index].energy))

        # Stack the simulations (all curves of an analysis have the same
        # length; trim to the shortest to be safe)
        stacked = {}
        for name in curves_per_case[0]:
            n_points = min(len(curves[name]) for curves in curves_per_case)
            stacked[name] = np.array(
                [curves[name][:n_points] for curves in curves_per_case])
        curves_by_analysis[key] = stacked
        logging.info("Injection diagnostics of %s done.", key)
    return curves_by_analysis


# =============================================================================
# Modes needed per threshold
# =============================================================================
def modes_needed(curves: np.ndarray, threshold: float) -> np.ndarray:
    """Per simulation: smallest ``r`` after which ``error <= threshold`` for
    all larger ``r`` (-1: still above it at the last mode analysed)."""
    out = []
    for curve in curves:
        n = modes_within_tolerance(np.nan_to_num(curve, nan=np.inf),
                                   threshold)
        out.append(-1 if n is None else n)
    return np.array(out, dtype=int)


def modes_table(heading: str, values, curves: np.ndarray,
                thresholds, parameter_label: str) -> list[str]:
    """Text table: one row per threshold, one column per simulation plus the
    minimum and maximum over the simulations."""
    n_max = curves.shape[1] - 1

    def cell(n: int) -> str:
        return f">{n_max}" if n < 0 else str(n)

    rows = []
    for thr in thresholds:
        n = modes_needed(curves, thr)
        reached = n[n >= 0]
        lo = int(reached.min()) if reached.size else -1
        hi = -1 if (n < 0).any() else int(n.max())
        rows.append((f"{100 * thr:g} %", [cell(v) for v in n],
                     cell(lo), cell(hi)))

    width = max(4, len(f">{n_max}"), *(len(str(v)) for v in values)) + 1
    head = ["error", *[str(v) for v in values]]
    lines = [heading, "-" * len(heading),
             f"Modes needed to reach the error threshold; columns: "
             f"{parameter_label}", ""]
    lines.append(f"{head[0]:>7} |" + "".join(f"{h:>{width}}" for h in head[1:])
                 + f" |{'min':>{width}}{'max':>{width}}")
    lines.append("-" * len(lines[-1]))
    for label, cells, lo, hi in rows:
        lines.append(f"{label:>7} |" + "".join(f"{c:>{width}}" for c in cells)
                     + f" |{lo:>{width}}{hi:>{width}}")
    return lines


# =============================================================================
# Plot
# =============================================================================
def x_axis_limit(curves: np.ndarray, thresholds, name: str = "") -> int:
    """Number of modes the x-axis has to extend to: as far as the slowest
    simulation needs for the strictest threshold, plus a small margin (the
    whole range if some simulation never gets there)."""
    n_avail = curves.shape[1] - 1
    needed = modes_needed(curves, min(thresholds))
    if (needed < 0).any():
        logging.warning("%s: not every simulation reaches %g %% within %d "
                        "modes.", name, 100 * min(thresholds), n_avail)
        return n_avail
    x_max = int(needed.max())
    return min(n_avail, x_max + max(2, round(0.08 * x_max)))


def plot_error_curves(curves: np.ndarray, values, thresholds,
                      metric: ErrorMetric, analysis_key: str,
                      analysis_title: str, parameter_label: str,
                      x_max: int | None = None):
    """Error versus modes: one line per simulation, min-max band, thresholds.

    Parameters
    ----------
    curves : ndarray, shape (n_cases, n_modes + 1)
        Error (fraction, not %) of every simulation after ``r = 0..n_modes``
        modes.
    values : array_like, shape (n_cases,)
        Sweep-parameter value of every simulation (colour of its line).
    thresholds : sequence of float
        Error thresholds (fractions), drawn as dashed lines if they lie
        within the error axis.
    metric : ErrorMetric
        Labels the figure; ``metric.auto_ylim`` (or ``Y_AXIS`` = DATA) takes
        the limits of the error axis from the data instead of the thresholds.
    analysis_key : str
        Key of the analysis.
    analysis_title : str
        Second line of the figure title.
    parameter_label : str
        Label of the colour bar.
    x_max : int, optional
        Upper limit of the x-axis (default: :func:`x_axis_limit`). Curves
        with fewer modes than ``x_max`` just end earlier.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    n_avail = curves.shape[1] - 1
    thresholds = sorted(thresholds)

    if x_max is None:
        x_max = x_axis_limit(curves, thresholds,
                             f"{analysis_title} / {metric.title}")
    n_show = min(x_max, n_avail)          # last mode that has data
    r = np.arange(n_show + 1)

    pct = 100.0 * np.where(np.isfinite(curves), curves, np.nan)[:, :n_show + 1]
    floor = 1e-9
    pct = np.where(pct > 0, pct, np.where(np.isnan(pct), np.nan, floor))

    norm = colors.Normalize(vmin=float(np.min(values)),
                            vmax=float(np.max(values)))
    # inferno without its pale yellow end (invisible on a white background)
    cmap = colors.LinearSegmentedColormap.from_list(
        "inferno_dark", plt.get_cmap("inferno")(np.linspace(0, 0.85, 256)))

    fig, ax = plt.subplots(figsize=FIG_SIZE, constrained_layout=True)
    # Columns without any value (e.g. the cosine where a vector vanishes) give
    # NaN without a warning
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanmin(pct, axis=0), np.nanmax(pct, axis=0)
    ax.fill_between(r, lo, hi, color="0.5", alpha=0.25, lw=0, zorder=1)
    for value, e in zip(values, pct):
        ax.plot(r, e, color=cmap(norm(value)), lw=1.2, zorder=2)

    # Limits of the error axis [%]
    top_thr = 100 * thresholds[-1]
    finite_top = np.nanmax(pct) if np.isfinite(pct).any() else top_thr
    bottom = 100 * thresholds[0] / 2.5
    if metric.auto_ylim or Y_AXIS is YAxisMode.DATA:
        # The data decides (errors far below the thresholds): the lower limit
        # is the decade of the smallest error that is not the plotting floor
        # (at most 7 decades below the top), the upper limit just above the
        # largest error
        positive = pct[np.isfinite(pct) & (pct > 10 * floor)]
        top = float(min(finite_top * 1.5, Y_TOP_MAX_PERCENT))
        if positive.size:
            bottom = max(10 ** np.floor(np.log10(positive.min())),
                         top * 1e-7)
        top = max(top, bottom * 10)
    else:
        # Thresholds decide: from just below the strictest one to above the
        # loosest one, or the largest error if that is higher
        top = float(np.clip(finite_top * 1.15, 2 * top_thr,
                            Y_TOP_MAX_PERCENT))
    # Only thresholds within the axis are drawn (and listed in the legend)
    drawn = [thr for thr in thresholds
             if metric.thresholds and bottom < 100 * thr < top]
    for thr in drawn:
        ax.axhline(100 * thr, color="0.2", ls="--", lw=0.9, zorder=3)
        ax.text(0.99, 100 * thr, f"{100 * thr:g} %", ha="right", va="bottom",
                fontsize=8, color="0.2", zorder=3,
                transform=ax.get_yaxis_transform())
    # Lower limit of the axis chosen in Y_MIN_DICT (None: automatic)
    y_min = Y_MIN_DICT.get(metric.key, {}).get(analysis_key)
    y_max = Y_MAX_DICT.get(metric.key, {}).get(analysis_key)
    log_y = metric.log_y if metric.log_y is not None else LOG_Y
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(y_min or bottom, y_max or top)
    else:
        ax.set_ylim(y_min or 0, y_max or top)
    ax.set_xlim(0, x_max)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.5, zorder=0, which="both" if LOG_Y else "major")
    ax.set_xlabel("Number of global modes r")
    ax.set_ylabel(metric.ylabel)
    ax.set_title(f"{metric.title}\n{analysis_title}", fontsize=10)
    # Legend: the threshold entry only if a threshold line is visible
    handles = [Patch(color="0.5", alpha=0.25, label="min-max range")]
    if drawn:
        handles.append(Line2D([], [], color="0.2", ls="--", lw=0.9,
                              label="error thresholds"))
    ax.legend(handles=handles, loc="upper right", fontsize=8,
              bbox_to_anchor=(1.0, 1.0))
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                 label=parameter_label)
    return fig


def plot_metric_summary(curves_by_key: dict[str, np.ndarray], thresholds,
                        analysis_key: str, analysis_title: str,
                        x_max: int):
    """Several metrics in one axis: median over the simulations and min-max
    range of each, plus the error thresholds.

    Parameters
    ----------
    curves_by_key : dict of {str: ndarray, shape (n_cases, n_modes + 1)}
        ``{metric key: curves (fractions, not %)}`` of the metrics of
        ``SUMMARY_METRICS`` to plot (others in the dict are ignored).
    thresholds : sequence of float
        Error thresholds (fractions) of the error of the total energy
        injection, drawn as dashed lines if they lie within the axis.
    analysis_key, analysis_title : str
        Key of the analysis (``Y_MIN_DICT`` / ``Y_MAX_DICT``) and the second
        line of the figure title.
    x_max : int
        Upper limit of the x-axis (curves with fewer modes end earlier).

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    entries = [(key, label, color) for key, label, color in SUMMARY_METRICS
               if key in curves_by_key]
    if not entries:
        raise ValueError("None of the summary metrics is available.")
    thresholds = sorted(thresholds)
    n_avail = min(curves_by_key[key].shape[1] for key, _, _ in entries) - 1
    n_show = min(x_max, n_avail)
    r = np.arange(n_show + 1)
    floor = 1e-9

    fig, ax = plt.subplots(figsize=FIG_SIZE, constrained_layout=True)
    handles, labels = [], []
    positive, tops = [], []
    for key, label, color in entries:
        curves = curves_by_key[key]
        pct = 100.0 * np.where(np.isfinite(curves), curves,
                               np.nan)[:, :n_show + 1]
        pct = np.where(pct > 0, pct, np.where(np.isnan(pct), np.nan, floor))
        # Columns without any value give NaN without a warning
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanmin(pct, axis=0), np.nanmax(pct, axis=0)
            median = np.nanmedian(pct, axis=0)
        ax.fill_between(r, lo, hi, color=color, alpha=0.2, lw=0, zorder=1)
        ax.plot(r, median, color=color, lw=1.6, zorder=2)
        handles.append((Patch(color=color, alpha=0.2),
                        Line2D([], [], color=color, lw=1.6)))
        labels.append(label)
        for arr in (lo, median):
            positive.append(arr[np.isfinite(arr) & (arr > 10 * floor)])
        if np.isfinite(hi).any():
            tops.append(np.nanmax(hi))

    # Limits of the axis [%]: from the data (as ``YAxisMode.DATA``)
    top_thr = 100 * thresholds[-1]
    top = float(min(1.5 * max(tops, default=top_thr), Y_TOP_MAX_PERCENT))
    positive = np.concatenate(positive)
    bottom = top * 1e-7
    if positive.size:
        bottom = max(10 ** np.floor(np.log10(positive.min())), bottom)
    top = max(top, bottom * 10)

    # Error thresholds (of the total energy injection) within the axis
    drawn = [thr for thr in thresholds
             if any(key == "energy_total" for key, _, _ in entries)
             and bottom < 100 * thr < top]
    for thr in drawn:
        ax.axhline(100 * thr, color="0.2", ls="--", lw=0.9, zorder=3)
        ax.text(0.99, 100 * thr, f"{100 * thr:g} %", ha="right", va="bottom",
                fontsize=8, color="0.2", zorder=3,
                transform=ax.get_yaxis_transform())
    if drawn:
        handles.append(Line2D([], [], color="0.2", ls="--", lw=0.9))
        labels.append("error thresholds")

    y_min = Y_MIN_DICT.get("summary", {}).get(analysis_key)
    y_max = Y_MAX_DICT.get("summary", {}).get(analysis_key)
    if LOG_Y:
        ax.set_yscale("log")
        ax.set_ylim(y_min or bottom, y_max or top)
    else:
        ax.set_ylim(y_min or 0, y_max or top)
    ax.set_xlim(0, x_max)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.5, zorder=0, which="both" if LOG_Y else "major")
    ax.set_xlabel("Number of global modes r")
    ax.set_ylabel("[%]")
    ax.set_title(f"Factors of the integrated energy-injection error\n"
                 f"{analysis_title}", fontsize=10)
    # Below the axis, so it covers neither the curves nor the thresholds
    fig.legend(handles, labels, loc="outside lower center", ncol=2,
               fontsize=8, title="line: median, band: min-max over the "
               "simulations", title_fontsize=7,
               handler_map={tuple: HandlerTuple(ndivide=1)})
    return fig


# =============================================================================
# Saving and reloading the settings
# =============================================================================
#: The user-configuration variables that define a run.
SETTINGS = (
    "SWEEP", "SWEEP_MODE", "SWEEP_VALUES", "BASE_PARAMS", "DATA_DIR",
    "DATA_DIRS", "POD_FIELD", "NORMALIZER", "FRAME", "R_ROOT", "F_FORCING",
    "DT", "N_SKIP_PERIODS", "N_SKIP", "BLADE_FILE", "FILE_PATTERN",
    "CENTERING", "WEIGHTING", "N_MODES_MAX", "RUN_LOO", "RUN_LOCAL",
    "ERROR_THRESHOLDS", "FORCE_METRIC", "ENERGY_METRICS",
    "INJECTION_DIAGNOSTICS", "LOG_Y", "Y_TOP_MAX_PERCENT", "X_AXIS",
    "Y_AXIS", "FIG_SIZE", "DPI")
SETTINGS_FILENAME = "error_curves_config.json"


def _encode(value):
    """JSON-compatible form of a setting."""
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {(k.name if isinstance(k, Enum) else k): _encode(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    return value


def settings_to_dict() -> dict:
    """The current user configuration as a JSON-compatible dict."""
    return {name: _encode(globals()[name]) for name in SETTINGS}


def _decode(name: str, value):
    if name == "SWEEP":
        return Sweep[value]
    if name == "SWEEP_MODE":
        return SweepMode[value]
    if name == "X_AXIS":
        return XAxisMode[value]
    if name == "Y_AXIS":
        return YAxisMode[value]
    if name == "SWEEP_VALUES":
        return {Sweep[k]: list(v) for k, v in value.items()}
    if name == "DATA_DIRS":
        return {Sweep[k]: Path(v) for k, v in value.items()}
    if name in ("DATA_DIR", "BLADE_FILE"):
        return Path(value)
    if name in ("ERROR_THRESHOLDS", "ENERGY_METRICS", "FIG_SIZE"):
        return tuple(value)
    if name == "NORMALIZER" and isinstance(value, list):
        return tuple(value)
    return value


def apply_settings(settings: dict) -> None:
    """Overwrite the user configuration with saved ``settings`` (as written by
    :func:`save_settings`; missing entries keep their current value)."""
    unknown = set(settings) - set(SETTINGS)
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    for name, value in settings.items():
        globals()[name] = _decode(name, value)


def save_settings(config: GlobalPODConfig, output_dir: Path) -> Path:
    """Write the settings of the run to ``output_dir``."""
    try:
        from importlib.metadata import version
        package_version = version("viv_rom")
    except Exception:   # not installed as a distribution
        package_version = None
    try:
        package_config = _encode(json.loads(json.dumps(
            dataclasses.asdict(config), default=str)))
    except Exception:   # a config field that does not serialise
        package_config = repr(config)
    record = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": Path(__file__).name,
        "viv_rom_version": package_version,
        "settings": settings_to_dict(),
        "resolved": {
            "parameter": config.parameter,
            "values": list(config.values),
            "case": config.case_label,
            "global_pod_config": package_config,
        },
    }
    output_dir = Path(output_dir)
    path = output_dir / SETTINGS_FILENAME
    path.write_text(json.dumps(record, indent=2, default=str),
                    encoding="utf-8")
    logging.info("Saved %s", path)
    return path


# =============================================================================
# Run
# =============================================================================
def run(config: GlobalPODConfig, output_dir: Path, *,
        run_loo: bool | None = None, thresholds=None) -> str:
    """Run gpod (+ loo), write the figures and the tables; returns the text.

    ``run_loo`` and ``thresholds`` default to ``RUN_LOO`` and
    ``ERROR_THRESHOLDS``.
    """

    run_loo = RUN_LOO if run_loo is None else run_loo
    thresholds = sorted(float(t) for t in (
        ERROR_THRESHOLDS if thresholds is None else thresholds))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_settings(config, output_dir)
    label = sweep_parameter(config.parameter).label

    cases, missing = load_snapshots(config, load_case)
    logging.info("Global POD ...")
    result = analyse_snapshots(cases, config, missing=missing)
    analyses = [("gpod", "Global POD (in-sample)", result)]
    if run_loo:
        logging.info("Leave-one-out analysis ...")
        loo = leave_one_out_snapshots(cases, config, with_energy=True)
        analyses.append(("loo", "Leave-one-out", loo))
    if RUN_LOCAL:
        if result.has_local:
            analyses.append(("local", "Local POD (own basis of each "
                             "simulation)", LocalErrors(result)))
        else:
            logging.warning("RUN_LOCAL is set but the result has no local "
                            "PODs (config.compute_local is off): skipped.")
    # Curves that need the snapshots (motion shape, velocity phase): compute
    # them before the snapshots are deleted
    extras = injection_curves(cases, analyses) if INJECTION_DIAGNOSTICS \
        else {}
    del cases
    # Let the metrics read these curves as ``res.extra``
    analyses = [(key, title, Curves(res, extras.get(key)))
                for key, title, res in analyses]

    base = config.base
    text = ["Global POD reconstruction error vs. number of modes",
            "=" * 50,
            f"Case: {config.case_label}, sweep: {config.parameter} = "
            f"{result.values.tolist()}",
            f"Field: {base.field}, frame: {base.frame_name}, normalisation: "
            f"{', '.join(map(str, base.normalization)) or 'none'}",
            f"Centering: {config.centering}, weighting: {config.weighting}, "
            f"modes analysed: {result.n_modes}",
            f"Force error metric: {FORCE_METRIC}; energy error metrics: "
            f"{', '.join(ENERGY_METRICS)}; injection diagnostics: "
            f"{'on' if INJECTION_DIAGNOSTICS else 'off'}",
            "Thresholds: " + ", ".join(f"{100 * t:g} %" for t in thresholds),
            ""]
    if missing:
        text += [f"Missing values (no file): {list(missing)}", ""]

    # First pass: curves of every metric and analysis and the x-axis limits
    # of the metrics that have thresholds to reach
    computed = []
    for metric in build_metrics(analyses[0][2]):
        all_curves = [metric.curves(res) for _, _, res in analyses]
        limits = None
        if metric.table:
            limits = [x_axis_limit(c, thresholds, f"{title} / {metric.title}")
                      if key not in ("energy_offphase_rms",
                                     "energy_offphase_total", "phi_perp")
                      else None
                      for c, (key, title, _) in zip(all_curves, analyses)]
            if X_AXIS is XAxisMode.SHARED:
                limits = [np.nanmax(limits)] * len(limits)
        computed.append((metric, all_curves, limits))
    # metrics without thresholds to reach (the off-phase parts) follow the
    # axes of the others
    follow = max((x for _, _, ls in computed if ls for x in ls), default=None)
    # Second pass: figures and tables
    resolved = {}      # {metric key: (curves per analysis, x limits)}
    for metric, all_curves, limits in computed:
        if limits is None:
            limits = [follow if follow is not None else c.shape[1] - 1
                      for c in all_curves]
        resolved[metric.key] = (all_curves, limits)
        for (key, title, res), curves, x_max in zip(analyses, all_curves,
                                                    limits):
            x_max = curves[0].shape[1] - 1 if X_AXIS is XAxisMode.FULL else x_max
            fig = plot_error_curves(curves, res.values, thresholds, metric,
                                    key, title, label,
                                    x_max=x_max)
            fig_name = f"error_curves_{key}_{metric.key}"
            fig.savefig(output_dir / (fig_name + ".png"), dpi=DPI)
            fig.savefig(output_dir / (fig_name + ".svg"))
            plt.close(fig)
            logging.info("Saved %s", output_dir / fig_name)
            if metric.table:
                text += modes_table(f"{title}: {metric.heading}", res.values,
                                    curves, thresholds, label) + ["", ""]

    # Summary figure: the factors of the total energy error in one axis, on
    # the x-axis of the total energy error (the metric with thresholds)
    summary_keys = [key for key, _, _ in SUMMARY_METRICS if key in resolved]
    if summary_keys:
        for index, (key, title, res) in enumerate(analyses):
            curves_by_key = {k: resolved[k][0][index] for k in summary_keys}
            if X_AXIS is XAxisMode.FULL:
                x_max = min(c.shape[1] for c in curves_by_key.values()) - 1
            else:
                x_max = (resolved["energy_total"][1][index]
                         if "energy_total" in resolved
                         else max(resolved[k][1][index]
                                  for k in summary_keys))
            fig = plot_metric_summary(curves_by_key, thresholds, key, title,
                                      x_max=x_max)
            fig_name = f"error_curves_{key}_summary"
            fig.savefig(output_dir / (fig_name + ".png"), dpi=DPI)
            fig.savefig(output_dir / (fig_name + ".svg"))
            plt.close(fig)
            logging.info("Saved %s", output_dir / fig_name)

    summary = "\n".join(text).rstrip() + "\n"
    print("\n" + summary)
    path = output_dir / "error_curves_modes_required.txt"
    path.write_text(summary, encoding="utf-8")
    logging.info("Saved %s", path)
    return summary


def main() -> None:
    import matplotlib
    matplotlib.use("Agg", force=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        description="Reconstruction-error curves of the global POD basis. "
                    "Without options the user configuration in this file is "
                    "used.")
    parser.add_argument("--config", type=Path, metavar="JSON",
                        help="recreate a run from the "
                             f"{SETTINGS_FILENAME} of an earlier run "
                             "(replaces the user configuration)")
    parser.add_argument("-o", "--output-dir", type=Path,
                        help="output folder (default: results folder of the "
                             "sweep)")
    args = parser.parse_args()

    if args.config:
        record = json.loads(args.config.read_text(encoding="utf-8"))
        apply_settings(record["settings"])
        logging.info("Settings loaded from %s", args.config)

    config = build_config()
    run(config, args.output_dir
        or output_root(SWEEP, config.base) / "gpod_error_curves")


if __name__ == "__main__":
    main()
