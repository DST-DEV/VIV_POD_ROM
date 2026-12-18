#!/usr/bin/env python3
"""
Single-simulation analysis: mean / harmonic / residual split and the full
spanwise correlation matrix.

What the script does
--------------------
1. Loads ONE CFD case with the ``viv_rom`` loader (``viv_rom.loading.load_case``).
2. Discards a user-specified number of forcing periods from the start of the
   record (initial transient) and trims what is left to a whole number of
   forcing periods.
3. Rotates the sectional forces into the selected frame of reference
   (``viv_rom.domain.frames``: "blade", "motion", "inflow", "rel_inflow") and
   selects one component of that frame.
4. Splits every spanwise station (and the span-integrated force) into

       F(y, t) = mean(y)  +  harmonic(y, t)  +  residual(y, t)

   where "harmonic" is the least-squares fit of the forcing frequency
   (optionally plus its higher harmonics) and "residual" is everything else.
   It reports how much of the force fluctuation is harmonic.
5. Computes the full (n_stations x n_stations) correlation matrix of the
   chosen part of the signal (default: the residual).
6. Prints a text report, writes it to disk, and produces two figures:
   a line plot of the decomposition and a pcolormesh of the correlation matrix.

How the code is organised (SOLID)
---------------------------------
Every class has exactly one job and the high-level class
(``SingleCaseAnalysis``) only depends on small interfaces (``Protocol``s), so
any step can be replaced without touching the others:

* ``WholePeriodTrimmer``     - cuts the record to whole forcing periods.
* ``HarmonicDecomposer``     - mean / harmonic / residual split
                               (implements ``SignalDecomposer``).
* ``PearsonCorrelation``     - correlation matrix
                               (implements ``CorrelationEstimator``).
* ``SingleCaseAnalysis``     - wires the steps together (no maths of its own).
* ``ReportBuilder``          - turns an ``AnalysisResult`` into text.
* ``ResultPublisher``        - prints / saves / shows; knows nothing about the
                               maths.

Open/closed examples: a new signal to correlate is one decorated function
(``@_CORRELATION_SIGNALS.register("name")``).

Conventions
-----------
* Arrays follow the package convention ``(n_stations, n_steps)``.
* The time axis is kept ABSOLUTE (the simulation time of the data file). The
  forcing is ``A * phi(y) * sin(omega * t)`` and its velocity
  ``A * omega * phi(y) * cos(omega * t)`` in absolute time, so the harmonic
  phases below are directly comparable with the prescribed motion.
* Harmonic model (same as ``viv_rom.signal_utils.fit_harmonics``):
      harmonic(t) = sum_n  A_n * sin(n * omega * t + phi_n)
  ``phi_n`` is the phase LEAD relative to sin(n omega t). The prescribed
  velocity is cos(omega t) = sin(omega t + 90 deg), so a force component that
  is exactly in phase with the velocity (maximum energy injection when the
  component is along the motion) has phi_1 = +90 deg and a force exactly
  against the velocity has phi_1 = -90 deg.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from viv_rom.config import CaseConfig
from viv_rom.domain.data import ForceFieldData, ForceFieldFile, ForceFileView
from viv_rom.domain.frames import (ForceFrame, available_frames, make_frame,
                                   transform_forces)
from viv_rom.domain.motion import FIRST_EDGEWISE_MODE, ForcedMotion
from viv_rom.loading import CaseLoader, load_case
from viv_rom.pod.preprocessing import remove_mean
from viv_rom.registry import Registry
from viv_rom.signal_utils import fit_harmonics
from viv_rom.spectral.snapshots import station_indices


# =============================================================================
# USER CONFIGURATION
# =============================================================================

# Data to load
# DATA_DIR = Path("./data/p85i50_a1p00_usweep")  # folder with the .1HY files
# DATA_DIR = Path("./data/a0p50_u18p00")  # folder with the .1HY files
DATA_DIR = Path("./data/a1p00_u18p00")  # folder with the .1HY files
FILE_PATTERN = "piau"        # file naming scheme, see viv_rom...cfd_reader.FILE_PATTERNS
AMPLITUDE = 1.0              # forced-motion amplitude
# AMPLITUDE = 0.5              # forced-motion amplitude
PITCH = 102.5                   # pitch angle [deg]
PITCH_SWEEP = (70, 75, 77.5, 80, 82.5, 90, 92.5, 95, 97.5, 100, 102.5, 105, 110)  # pitch angle [deg]
INCLINATION = 60             # inclination angle [deg]
WIND_SPEED = 18              # free-stream wind speed [m/s]
Y_ROOT = 2.8                 # drop stations with y < Y_ROOT [m] (None keeps all)

# Forcing
F_FORCING = 0.67             # forcing (motion) frequency [Hz]
MOTION: ForcedMotion = FIRST_EDGEWISE_MODE   # prescribed motion (mode shapes)

# Frame of reference
# One of viv_rom.domain.frames.available_frames():
FRAME = "blade"
# Component of that frame to analyse. None = the first component of the frame
# (fx / fpar / fdrag / fd_rel).
COMPONENT: str | None = None

# Trimming
N_SKIP_PERIODS = 2  # forcing periods discarded at the start (transient)

# Decomposition
N_HARMONICS = 1  # 1 = only the forcing frequency; 2 adds 2f, ...

# Correlation matrix
# Which part of the signal is correlated: "residual", "harmonic" or "fluctuation"
# (= harmonic + residual, i.e. the signal without its mean).
CORRELATE = "harmonic"

# Output
STATIONS = (10, 30, 50, 70, 90)   # stations shown in the plot / table, in % of span
# OUTPUT_DIR: Path | None = None    # None -> results/<data dir>/<case>/correlation
OUTPUT_DIR = Path(__file__).parent / "results/a1p00_u18p00/correlation" / f"p{PITCH:.2f}"
SAVE_OUTPUT = True                # write report.txt and the figures
SHOW_FIGURES = False               # open the figure windows at the end


# =============================================================================
# Settings (validated, immutable view of the user configuration)
# =============================================================================
@dataclass(frozen=True)
class AnalysisSettings:
    """Everything the analysis needs to know, validated once at construction.

    Attributes
    ----------
    case : CaseConfig
        Which simulation to load (the package's own configuration object;
        also carries ``f_forcing`` and the prescribed ``motion``).
    frame : str
        Registered frame name (see ``viv_rom.domain.frames``).
    component : str or None
        Key of the frame component to analyse (``None`` = first one).
    n_skip_periods : float
        Forcing periods discarded from the start of the record.
    n_harmonics : int
        Harmonics of the forcing frequency that count as "harmonic".
    correlate : str
        Name of the registered signal that is correlated.
    stations : tuple of float
        Stations for plot/table, in percent of the span (0 root, 100 tip).
    output_dir : Path or None
        Output folder (``None`` -> package default for this case).
    """
    case: CaseConfig
    frame: str = "motion"
    component: str | None = None
    n_skip_periods: float = 2
    n_harmonics: int = 1
    correlate: str = "residual"
    stations: tuple[float, ...] = (10, 30, 50, 70, 90)
    output_dir: Path | None = None

    def __post_init__(self):
        if self.n_skip_periods < 0:
            raise ValueError("n_skip_periods must be >= 0.")
        if self.n_harmonics < 1:
            raise ValueError("n_harmonics must be >= 1.")
        if self.case.f_forcing <= 0:
            raise ValueError("The forcing frequency must be positive.")
        if any(s < 0 or s > 100 for s in self.stations):
            raise ValueError("stations must lie within [0, 100] (% of span).")
        if self.frame not in available_frames():
            raise ValueError(f"Unknown frame {self.frame!r} "
                             f"(use one of {available_frames()}).")
        _CORRELATION_SIGNALS.get(self.correlate)   # raises with the choices

    @property
    def f_forcing(self) -> float:
        return self.case.f_forcing

    @property
    def period(self) -> float:
        """Forcing period T = 1 / f [s]."""
        return 1.0 / self.case.f_forcing

    @property
    def resolved_output_dir(self) -> Path:
        return (self.output_dir if self.output_dir is not None
                else self.case.output_dir_for("correlation"))


def settings_from_user_config() -> AnalysisSettings:
    """Translate the module-level USER CONFIGURATION into settings.

    The module globals are read when this function is called (not at import),
    so a driver script may override them before calling :func:`main`.
    """
    # ``n_skip`` / ``n_last`` of the CaseConfig are *row* counts and are left
    # at their defaults on purpose: skipping and trimming is done here in
    # whole forcing periods instead (see WholePeriodTrimmer).
    case = CaseConfig(data_dir=Path(DATA_DIR), amplitude=AMPLITUDE,
                      pitch=PITCH, inclination=INCLINATION,
                      wind_speed=WIND_SPEED, file_pattern=FILE_PATTERN,
                      y_root=Y_ROOT, f_forcing=F_FORCING, motion=MOTION)
    return AnalysisSettings(
        case=case, frame=FRAME, component=COMPONENT,
        n_skip_periods=N_SKIP_PERIODS, n_harmonics=N_HARMONICS,
        correlate=CORRELATE, stations=tuple(STATIONS), output_dir=OUTPUT_DIR)


# =============================================================================
# Step 1: trimming to whole forcing periods
# =============================================================================
@dataclass(frozen=True)
class TrimInfo:
    """Bookkeeping of what the trimming did (for the report)."""
    n_samples_loaded: int
    n_samples_kept: int
    n_periods_loaded: float     # periods spanned by the loaded record
    n_periods_skipped: float    # discarded at the start (user setting)
    n_periods_kept: int         # whole periods that remain
    n_samples_dropped_end: int  # samples dropped at the end (partial period)
    dt: float                   # median sampling interval [s]
    dt_spread: float            # max |dt_i - dt| / dt  (0 = perfectly uniform)
    window_mismatch: float      # (kept duration - n * T) / dt  [samples]
    t_start: float              # first kept sample [s]
    t_stop: float               # last kept sample [s]


class WholePeriodTrimmer:
    """Discard an initial transient and keep a whole number of periods.

    The record is cut in *time*, not in rows, so it works for any sampling
    interval, including one that does not divide the forcing period.

    * Start: ``t[0] + n_skip_periods * T`` (first sample at or after it).
    * Length: the largest whole number ``N`` of periods that still fits in
      the remaining record. Each sample represents one sampling interval, so
      the record ends at ``t[-1] + dt``. The window is half-open
      ``[t_start, t_start + N*T)`` so the end point is not duplicated.

    If ``T`` is not an integer multiple of ``dt`` the window can differ from
    ``N*T`` by up to one sample; this is reported as ``window_mismatch``.
    The time axis is *not* shifted: absolute simulation time is kept.
    """

    #: Smallest number of kept periods for which a harmonic/residual split
    #: and correlations are meaningful.
    MIN_PERIODS = 2

    def __init__(self, period: float, n_skip_periods: float):
        self.period = float(period)
        self.n_skip_periods = float(n_skip_periods)

    def trim(self, data: ForceFieldData) -> tuple[ForceFieldData, TrimInfo]:
        t = np.asarray(data.t, dtype=float)
        T = self.period
        dts = np.diff(t)
        dt = float(np.median(dts))
        tol = 1e-6 * dt            # absorbs floating-point noise in t

        t_first = t[0] + self.n_skip_periods * T
        n_kept = int(np.floor((t[-1] + dt - t_first) / T + 1e-6))
        if n_kept < self.MIN_PERIODS:
            raise ValueError(
                f"Only {max(n_kept, 0)} whole forcing period(s) remain after "
                f"skipping {self.n_skip_periods:g} of "
                f"{(t[-1] + dt - t[0]) / T:.2f}; at least "
                f"{self.MIN_PERIODS} are needed. Reduce N_SKIP_PERIODS.")

        t_end = t_first + n_kept * T
        i_start = int(np.searchsorted(t, t_first - tol, side="left"))
        i_stop = int(np.searchsorted(t, t_end - tol, side="left"))
        window = slice(i_start, i_stop)

        trimmed = ForceFieldData(t=data.t[window], y=data.y,
                                 Fx=data.Fx[:, window], Fz=data.Fz[:, window])
        n_kept_samples = i_stop - i_start
        info = TrimInfo(
            n_samples_loaded=len(t),
            n_samples_kept=n_kept_samples,
            n_periods_loaded=(t[-1] + dt - t[0]) / T,
            n_periods_skipped=self.n_skip_periods,
            n_periods_kept=n_kept,
            n_samples_dropped_end=len(t) - i_stop,
            dt=dt,
            dt_spread=float(np.max(np.abs(dts - dt)) / dt),
            window_mismatch=n_kept_samples - n_kept * T / dt,
            t_start=float(trimmed.t[0]), t_stop=float(trimmed.t[-1]))
        return trimmed, info


# =============================================================================
# Step 2: frame of reference
# =============================================================================
def build_frame(case: CaseConfig, name: str) -> ForceFrame:
    """The registered frame ``name`` for this case.

    Same context the package hands to its own analyses
    (``SpectralConfig.frame_instance``): pitch, inclination, blade file, wind
    speed, motion amplitude and forcing frequency. Frames ignore what they do
    not need.
    """
    return make_frame(name, case.motion, pitch=case.pitch,
                      inclination=case.inclination, blade_file=case.blade_file,
                      wind_speed=case.wind_speed,
                      amplitude=case.effective_motion_amplitude,
                      f_forcing=case.f_forcing)


def extract_component(frame: ForceFrame, data: ForceFieldData,
                      component: str | None) -> tuple[str, np.ndarray]:
    """Rotate ``(Fx, Fz)`` into ``frame`` and pick one component.

    Returns ``(key, array of shape (n_stations, n_steps))``. The time vector
    is handed to the frame (needed by time-dependent frames such as
    ``rel_inflow``) through ``transform_forces``.
    """
    components = transform_forces(frame, data.y, data.Fx, data.Fz, data.t)
    key = component if component is not None else next(iter(components))
    if key not in components:
        raise ValueError(f"Frame {frame.name!r} has no component {key!r} "
                         f"(use one of {tuple(components)}).")
    return key, np.asarray(components[key], dtype=float)


# =============================================================================
# Step 3: mean / harmonic / residual decomposition
# =============================================================================
@dataclass(frozen=True, eq=False)
class Decomposition:
    """``signal = mean + harmonic + residual`` for each of ``n_series`` rows.

    Attributes
    ----------
    t : ndarray, shape (n_t,)
    signal : ndarray, shape (n_series, n_t)
    mean : ndarray, shape (n_series,)
        Time mean.
    harmonic : ndarray, shape (n_series, n_t)
        Fitted harmonics (zero mean).
    residual : ndarray, shape (n_series, n_t)
        ``signal - mean - harmonic``.
    coefficients : complex ndarray, shape (n_series, n_harmonics)
        ``A_n * exp(i * phi_n)``; the harmonic part is
        ``sum_n Im(coefficients_n * exp(i n omega t))``.
    """
    t: np.ndarray
    signal: np.ndarray
    mean: np.ndarray
    harmonic: np.ndarray
    residual: np.ndarray
    coefficients: np.ndarray

    @property
    def fluctuation(self) -> np.ndarray:
        """Signal without its mean (= harmonic + residual)."""
        return self.harmonic + self.residual

    @property
    def amplitude(self) -> np.ndarray:
        """``A_n``, shape (n_series, n_harmonics)."""
        return np.abs(self.coefficients)

    @property
    def phase(self) -> np.ndarray:
        """``phi_n`` [rad] in (-pi, pi], shape (n_series, n_harmonics)."""
        return np.angle(self.coefficients)

    def integrate(self, y: np.ndarray) -> "Decomposition":
        """Span-integrated version (trapezoidal rule over the stations).

        The decomposition is linear, so integrating every part gives exactly
        the decomposition of the integrated signal (n_series = 1). The
        complex coefficients are linear too, which keeps amplitude and phase
        of the integrated force exact.
        """
        def over_span(a: np.ndarray) -> np.ndarray:
            return np.trapezoid(a, y, axis=0)[None, :]

        return Decomposition(
            t=self.t, signal=over_span(self.signal),
            mean=np.atleast_1d(np.trapezoid(self.mean, y)),
            harmonic=over_span(self.harmonic),
            residual=over_span(self.residual),
            coefficients=over_span(self.coefficients))


class SignalDecomposer(Protocol):
    """Interface: split a set of signals into mean + harmonic + residual."""

    def decompose(self, t: np.ndarray, signal: np.ndarray) -> Decomposition:
        ...


class HarmonicDecomposer:
    """Least-squares harmonic split using the package's ``fit_harmonics``.

    1. The temporal mean is removed (``viv_rom.pod.preprocessing.remove_mean``).
    2. The forcing frequency (and, optionally, its higher harmonics) are fitted
       jointly to the fluctuation (``viv_rom.signal_utils.fit_harmonics``).
       The fit is exact for a non-integer number of periods and the harmonics
       do not leak into each other, unlike reading FFT bins.
    3. The fitted harmonics are re-synthesised on the time vector; the
       residual is what is left.
    """

    def __init__(self, f_forcing: float, n_harmonics: int = 1):
        self.f_forcing = float(f_forcing)
        self.n_harmonics = int(n_harmonics)

    def decompose(self, t: np.ndarray, signal: np.ndarray) -> Decomposition:
        t = np.asarray(t, dtype=float)
        fluctuation, mean = remove_mean(signal)
        amplitude, phase, _ = fit_harmonics(fluctuation, t, self.f_forcing,
                                            self.n_harmonics)
        coefficients = amplitude * np.exp(1j * phase)
        harmonic = self._synthesise(coefficients, t)
        return Decomposition(t=t, signal=np.asarray(signal, dtype=float),
                             mean=mean, harmonic=harmonic,
                             residual=fluctuation - harmonic,
                             coefficients=coefficients)

    def _synthesise(self, coefficients: np.ndarray, t: np.ndarray
                    ) -> np.ndarray:
        """``sum_n A_n sin(n omega t + phi_n)``, shape (n_series, n_t)."""
        n = np.arange(1, self.n_harmonics + 1)
        phasors = np.exp(1j * np.outer(n, 2 * np.pi * self.f_forcing * t))
        return np.imag(coefficients @ phasors)


# =============================================================================
# How much of the signal is harmonic
# =============================================================================
def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """``num / den`` with NaN where ``den`` is zero."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    return np.divide(num, den, out=np.full(np.broadcast(num, den).shape,
                                           np.nan),
                     where=den > 0)


@dataclass(frozen=True, eq=False)
class EnergySplit:
    """Time-mean-square of the parts of each signal (all arrays (n_series,)).

    ``mean`` is ``mean(signal)**2``; ``harmonic`` and ``residual`` are the
    mean squares of those parts; ``fluctuation`` is the mean square of
    ``harmonic + residual`` (= variance of the signal). Because the least-squares
    fit makes harmonic and residual orthogonal, ``harmonic + residual``
    equals ``fluctuation`` up to a negligible cross term (checked in the
    report).
    """
    mean: np.ndarray
    harmonic: np.ndarray
    residual: np.ndarray
    fluctuation: np.ndarray

    @classmethod
    def from_decomposition(cls, dec: Decomposition) -> "EnergySplit":
        return cls(mean=dec.mean ** 2,
                   harmonic=np.mean(dec.harmonic ** 2, axis=1),
                   residual=np.mean(dec.residual ** 2, axis=1),
                   fluctuation=np.mean(dec.fluctuation ** 2, axis=1))

    def integrate(self, y: np.ndarray) -> "EnergySplit":
        """Mean squares integrated over the span (one 'series')."""
        def over_span(a: np.ndarray) -> np.ndarray:
            return np.atleast_1d(np.trapezoid(a, y))
        return EnergySplit(mean=over_span(self.mean),
                           harmonic=over_span(self.harmonic),
                           residual=over_span(self.residual),
                           fluctuation=over_span(self.fluctuation))

    # Shares of the FLUCTUATION (mean removed): the quantity asked for.
    @property
    def harmonic_share(self) -> np.ndarray:
        """Fraction of the fluctuation energy that is harmonic."""
        return _safe_ratio(self.harmonic, self.fluctuation)

    @property
    def nonharmonic_share(self) -> np.ndarray:
        """Fraction of the fluctuation energy that is residual (eta)."""
        return _safe_ratio(self.residual, self.fluctuation)

    # Shares of the TOTAL mean square (mean included).
    @property
    def total(self) -> np.ndarray:
        return self.mean + self.fluctuation

    @property
    def mean_share_of_total(self) -> np.ndarray:
        return _safe_ratio(self.mean, self.total)

    @property
    def harmonic_share_of_total(self) -> np.ndarray:
        return _safe_ratio(self.harmonic, self.total)

    @property
    def residual_share_of_total(self) -> np.ndarray:
        return _safe_ratio(self.residual, self.total)


# =============================================================================
# Step 4: correlation matrix
# =============================================================================
@dataclass(frozen=True, eq=False)
class CorrelationResult:
    """Correlation matrix between all pairs of stations.

    Attributes
    ----------
    signal_name : str
        Which part of the signal was correlated (``"residual"``...).
    matrix : ndarray, shape (n_stations, n_stations)
        Pearson correlation coefficients in [-1, 1]. Rows/columns of stations
        with (numerically) zero variance are NaN.
    valid : ndarray of bool, shape (n_stations,)
        Stations that have a defined correlation.
    """
    signal_name: str
    matrix: np.ndarray
    valid: np.ndarray

    def _valid_matrix(self) -> np.ndarray:
        return self.matrix[np.ix_(self.valid, self.valid)]

    def off_diagonal(self) -> np.ndarray:
        """All off-diagonal coefficients of the valid stations."""
        r = self._valid_matrix()
        return r[~np.eye(len(r), dtype=bool)]

    def neighbour_mean(self) -> float:
        """Mean correlation between neighbouring (valid) stations."""
        r = self._valid_matrix()
        return float(np.mean(np.diag(r, 1))) if len(r) > 1 else float("nan")


class CorrelationEstimator(Protocol):
    """Interface: correlation matrix between the rows of a signal matrix."""

    def estimate(self, signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(matrix, valid)`` (see :class:`CorrelationResult`)."""
        ...


class PearsonCorrelation:
    """Zero-lag Pearson correlation between all pairs of stations.

        C_ij = sum_k x_i(t_k) x_j(t_k) / (N - 1)        (rows made zero-mean)
        R_ij = C_ij / sqrt(C_ii C_jj)

    Stations whose variance is below ``rel_tol`` times the largest variance
    are treated as having no signal: their row and column are NaN instead of
    a meaningless ratio of two round-off numbers.

    Note: zero lag. A wave that travels along the span is coherent between
    stations but not in phase, and shows up as alternating positive and
    negative bands. A short zero-lag correlation length therefore does not
    by itself mean 'uncorrelated'.
    """

    def __init__(self, rel_tol: float = 1e-12):
        self.rel_tol = rel_tol

    def estimate(self, signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(signals, dtype=float)
        x = x - x.mean(axis=1, keepdims=True)
        cov = x @ x.T / (x.shape[1] - 1)
        var = np.diag(cov).copy()
        valid = var > self.rel_tol * var.max()
        std = np.sqrt(np.where(valid, var, 1.0))
        corr = np.clip(cov / np.outer(std, std), -1.0, 1.0)
        corr[~valid, :] = np.nan
        corr[:, ~valid] = np.nan
        return corr, valid


#: Which part of the decomposition can be correlated, selectable by name.
#: Add a signal by registering one more function here (open/closed).
_CORRELATION_SIGNALS: Registry[Callable[[Decomposition], np.ndarray]] = \
    Registry("correlation signal")


@_CORRELATION_SIGNALS.register("residual")
def _residual_signal(dec: Decomposition) -> np.ndarray:
    return dec.residual


@_CORRELATION_SIGNALS.register("harmonic")
def _harmonic_signal(dec: Decomposition) -> np.ndarray:
    return dec.harmonic


@_CORRELATION_SIGNALS.register("fluctuation")
def _fluctuation_signal(dec: Decomposition) -> np.ndarray:
    return dec.fluctuation


# =============================================================================
# Forced motion (from the package)
# =============================================================================
@dataclass(frozen=True)
class MotionSummary:
    """A few numbers describing the prescribed motion of this case."""
    amplitude: float           # motion amplitude factor A
    omega: float               # 2 pi f [rad/s]
    peak_speed: float          # max over span of the speed amplitude [m/s]
    y_peak_speed: float        # where that maximum is [m]
    tip_displacement: float    # displacement amplitude at the last station [m]
    tip_direction_deg: float   # direction of the tip motion in the (x, z)
    #                            plane, degrees from +x (edgewise) to +z


def summarise_motion(motion: ForcedMotion, y: np.ndarray, amplitude: float,
                     f_forcing: float) -> MotionSummary:
    """Evaluate the prescribed motion at the stations ``y``.

    Uses ``ForcedMotion.velocity_amplitude`` (``phi * A * omega``) for the
    edgewise (x) and flapwise (z) direction and ``ForcedMotion.direction`` for
    the unit direction of the motion.
    """
    omega = 2 * np.pi * f_forcing
    vx = motion.velocity_amplitude("Fx", y, amplitude, omega)
    vz = motion.velocity_amplitude("Fz", y, amplitude, omega)
    speed = np.hypot(vx, vz)
    cx, cz = motion.direction(y)
    k = int(np.argmax(speed))
    return MotionSummary(
        amplitude=amplitude, omega=omega, peak_speed=float(speed[k]),
        y_peak_speed=float(y[k]), tip_displacement=float(speed[-1] / omega),
        tip_direction_deg=float(np.degrees(np.arctan2(cz[-1], cx[-1]))))


# =============================================================================
# The analysis result and the pipeline that produces it
# =============================================================================
@dataclass(frozen=True, eq=False)
class AnalysisResult(ForceFileView):
    """Everything computed for one case (read-only).

    Inherits ``y``, ``t``, ``Fx`` and ``Fz`` from ``ForceFileView``; those
    refer to the TRIMMED blade-frame force field in ``force_file``.

    Attributes
    ----------
    settings : AnalysisSettings
    force_file : ForceFieldFile
        Loaded and trimmed force field (blade frame).
    trim : TrimInfo
    frame : ForceFrame
    component : str
        Key of the analysed frame component.
    motion : MotionSummary
    decomposition : Decomposition
        Per-station split, ``n_series = n_stations``.
    integrated : Decomposition
        Split of the span-integrated component, ``n_series = 1``.
    energy : EnergySplit
        Per-station mean squares of the parts.
    energy_spanwise : EnergySplit
        Mean squares integrated over the span (one series).
    energy_integrated : EnergySplit
        Mean squares of the span-integrated force (one series).
    correlation : CorrelationResult
    """
    settings: AnalysisSettings
    force_file: ForceFieldFile
    trim: TrimInfo
    frame: ForceFrame
    component: str
    motion: MotionSummary
    decomposition: Decomposition
    integrated: Decomposition
    energy: EnergySplit
    energy_spanwise: EnergySplit
    energy_integrated: EnergySplit
    correlation: CorrelationResult


class SingleCaseAnalysis:
    """Wires the steps together: load -> trim -> frame -> split -> correlate.

    The class contains no numerics of its own. Every collaborator is injected
    (dependency inversion) and defaults to the implementation above, so e.g.
    a different loader (``viv_rom.loading.CaseLoader``), a decomposer with a
    different model or another correlation estimator can be plugged in.
    """

    def __init__(self, settings: AnalysisSettings, *,
                 loader: CaseLoader = load_case,
                 trimmer: WholePeriodTrimmer | None = None,
                 decomposer: SignalDecomposer | None = None,
                 estimator: CorrelationEstimator | None = None):
        self.settings = settings
        self.loader = loader
        self.trimmer = trimmer or WholePeriodTrimmer(settings.period,
                                                     settings.n_skip_periods)
        self.decomposer = decomposer or HarmonicDecomposer(
            settings.f_forcing, settings.n_harmonics)
        self.estimator = estimator or PearsonCorrelation()

    def run(self) -> AnalysisResult:
        s = self.settings

        # 1. Load the whole record (no row skipping: done in periods below).
        loaded = self.loader(s.case)

        # 2. Discard the transient and keep whole periods.
        data, trim = self.trimmer.trim(loaded.data)
        force_file = dataclasses.replace(loaded, data=data)

        # 3. Frame of reference and component.
        frame = build_frame(s.case, s.frame)
        component, signal = extract_component(frame, data, s.component)

        # 4. Mean / harmonic / residual, per station and for the span integral.
        decomposition = self.decomposer.decompose(data.t, signal)
        integrated = decomposition.integrate(data.y)
        energy = EnergySplit.from_decomposition(decomposition)

        # 5. Full correlation matrix of the chosen part of the signal.
        selected = _CORRELATION_SIGNALS.get(s.correlate)(decomposition)
        matrix, valid = self.estimator.estimate(selected)

        return AnalysisResult(
            settings=s, force_file=force_file, trim=trim, frame=frame,
            component=component,
            motion=summarise_motion(s.case.motion, data.y,
                                    s.case.effective_motion_amplitude,
                                    s.f_forcing),
            decomposition=decomposition, integrated=integrated,
            energy=energy, energy_spanwise=energy.integrate(data.y),
            energy_integrated=EnergySplit.from_decomposition(integrated),
            correlation=CorrelationResult(s.correlate, matrix, valid))


# =============================================================================
# Text report
# =============================================================================
def _pct(x: float) -> str:
    """Percentage with one decimal, 'n/a' for NaN."""
    return "   n/a" if not np.isfinite(x) else f"{100 * x:6.1f}"


class ReportBuilder:
    """Turns an :class:`AnalysisResult` into a plain-text report.

    Only ASCII is used so that the report prints and saves correctly on any
    console / locale.
    """
    WIDTH = 78

    def build(self, r: AnalysisResult) -> str:
        sections = (self._header(r), self._motion(r), self._record(r),
                    self._harmonic(r), self._correlation(r))
        return "\n".join(line for sec in sections for line in sec) + "\n"

    # helpers
    def _title(self, text: str) -> list[str]:
        return ["", f"-- {text} " + "-" * max(0, self.WIDTH - len(text) - 4)]

    # sections
    def _header(self, r: AnalysisResult) -> list[str]:
        c, ff = r.settings.case, r.force_file
        return ["=" * self.WIDTH,
                " SINGLE-CASE ANALYSIS: mean / harmonic / residual + correlation",
                "=" * self.WIDTH,
                f"case ............: {c.case}  (U = {c.wind_speed:g} m/s)",
                f"source file .....: {ff.source_file}",
                f"pitch / incl. ...: {ff.pitch:g} deg / {ff.inclination:g} deg",
                f"frame / component: {r.frame.name} / {r.component}",
                f"forcing .........: f = {r.settings.f_forcing:g} Hz "
                f"(T = {r.settings.period:.4f} s), "
                f"{r.settings.n_harmonics} harmonic(s) fitted",
                f"stations ........: {len(r.y)}, y = {r.y[0]:.2f} ... "
                f"{r.y[-1]:.2f} m"]

    def _motion(self, r: AnalysisResult) -> list[str]:
        m = r.motion
        return [*self._title("Prescribed motion (ForcedMotion)"),
                f"amplitude factor A ........: {m.amplitude:g}",
                f"peak section speed ........: {m.peak_speed:.3f} m/s "
                f"at y = {m.y_peak_speed:.1f} m",
                f"tip displacement amplitude : {m.tip_displacement:.3f} m",
                f"tip motion direction ......: {m.tip_direction_deg:.1f} deg "
                "from +x (edgewise) towards +z"]

    def _record(self, r: AnalysisResult) -> list[str]:
        t = r.trim
        lines = [*self._title("Record and trimming"),
                 f"loaded ....: {t.n_samples_loaded} samples, dt = "
                 f"{t.dt:.6g} s, {t.n_periods_loaded:.2f} periods",
                 f"discarded .: {t.n_periods_skipped:g} periods at the start, "
                 f"{t.n_samples_dropped_end} samples at the end "
                 "(incomplete period)",
                 f"kept ......: {t.n_periods_kept} whole periods, "
                 f"{t.n_samples_kept} samples, "
                 f"t = {t.t_start:.3f} ... {t.t_stop:.3f} s",
                 f"window ....: {t.window_mismatch:+.2f} samples vs exactly "
                 f"{t.n_periods_kept} T"]
        if abs(t.window_mismatch) >= 0.5 + 1e-9:
            lines.append("  WARNING: window differs from a whole number of "
                         "periods by more than half a sample.")
        if t.dt_spread > 0.01:
            lines.append(f"  WARNING: sampling interval is not uniform "
                         f"(max deviation {100 * t.dt_spread:.1f} % of dt).")
        return lines

    def _harmonic(self, r: AnalysisResult) -> list[str]:
        dec, en, y = r.decomposition, r.energy, r.y
        idx = station_indices(len(y), r.settings.stations)
        n_h = r.settings.n_harmonics
        fund = "harmonic part = fitted force at f" if n_h == 1 else \
            f"harmonic part = fitted force at f, 2f, ... {n_h}f"
        lines = [*self._title("Harmonic content of the force"),
                 f"signal = mean + harmonic + residual ({fund}).",
                 "Shares refer to the fluctuation (signal minus mean).",
                 "phi1 = phase lead of the fundamental vs sin(w t); the "
                 "velocity is cos(w t),",
                 "i.e. phi1 = +90 deg is in phase with the velocity.",
                 "",
                 f"{'span %':>6} {'y [m]':>7} {'mean':>10} {'A1':>10} "
                 f"{'phi1 [deg]':>10} {'res. rms':>10} {'harm. [%]':>9} "
                 f"{'non-harm. [%]':>13}"]
        pct_span = np.linspace(0, 100, len(y))
        for i in idx:
            lines.append(
                f"{pct_span[i]:6.0f} {y[i]:7.1f} {dec.mean[i]:10.4g} "
                f"{dec.amplitude[i, 0]:10.4g} "
                f"{np.degrees(dec.phase[i, 0]):10.1f} "
                f"{np.sqrt(en.residual[i]):10.4g} "
                f"{_pct(en.harmonic_share[i]):>9} "
                f"{_pct(en.nonharmonic_share[i]):>13}")
        share = en.harmonic_share
        finite = share[np.isfinite(share)]
        lines += ["", "Harmonic share over all stations (fluctuation energy):"]
        if finite.size:
            lines.append(f"  min / median / max : {100 * finite.min():.1f} / "
                         f"{100 * np.median(finite):.1f} / "
                         f"{100 * finite.max():.1f} %")

        sp, ig, ii = r.energy_spanwise, r.energy_integrated, r.integrated
        lines += [
            f"  energy-weighted over the span (integral of the mean squares "
            f"dy):",
            f"      harmonic {_pct(sp.harmonic_share[0])} %   "
            f"non-harmonic (eta) {_pct(sp.nonharmonic_share[0])} %",
            "",
            "Span-integrated force Q = integral of the component dy "
            "[force units x m]:",
            f"  mean = {ii.mean[0]:.4g},  A1 = {ii.amplitude[0, 0]:.4g},  "
            f"phi1 = {np.degrees(ii.phase[0, 0]):.1f} deg",
            f"  harmonic {_pct(ig.harmonic_share[0])} %   "
            f"non-harmonic (eta) {_pct(ig.nonharmonic_share[0])} %"]
        if n_h > 1:
            amps = ", ".join(f"{k}f: {a:.3g}" for k, a in
                             enumerate(ii.amplitude[0], start=1))
            lines.append(f"  harmonic amplitudes of Q: {amps}")

        lines += [
            "",
            "Split of the total mean square (mean included), energy-weighted "
            "over the span:",
            f"  mean {_pct(sp.mean_share_of_total[0])} %   "
            f"harmonic {_pct(sp.harmonic_share_of_total[0])} %   "
            f"residual {_pct(sp.residual_share_of_total[0])} %",
            f"  check: harmonic + non-harmonic share = "
            f"{_pct(sp.harmonic_share[0] + sp.nonharmonic_share[0]).strip()}"
            " % (should be 100)"]
        return lines

    def _correlation(self, r: AnalysisResult) -> list[str]:
        c = r.correlation
        n, n_valid = len(c.valid), int(c.valid.sum())
        lines = [*self._title(f"Correlation matrix of the {c.signal_name}"),
                 f"size ..............: {n} x {n} stations "
                 f"({n_valid} with a defined correlation)"]
        if n_valid < 2:
            lines.append("  no pair of stations has a signal to correlate.")
            return lines
        off = c.off_diagonal()
        lines += [
            f"off-diagonal range ..: {off.min():+.2f} ... {off.max():+.2f}",
            f"mean |R| (all pairs) : {np.mean(np.abs(off)):.3f}",
            f"mean R of neighbours : {c.neighbour_mean():+.3f}",
            f"pairs with |R| > 0.5 : {100 * np.mean(np.abs(off) > 0.5):.1f} %",
            "zero-lag Pearson coefficients; waves travelling along the span "
            "appear as",
            "alternating positive / negative bands parallel to the diagonal."]
        if n_valid < n:
            lines.append(f"  {n - n_valid} station(s) without signal left "
                         "blank (NaN).")
        return lines


# =============================================================================
# Figures
# =============================================================================
COLOR_SIGNAL = "#52514e"
COLOR_MEAN = "#0b0b0b"
COLOR_HARMONIC = "#2a78d6"
COLOR_RESIDUAL = "#eb6834"


def _decomposition_figure(r: AnalysisResult) -> Figure:
    """Line plot: signal, mean and harmonic fit (left), residual (right).

    One row for the span-integrated force and one per selected station. Left
    and right panels of a row share the same *height* (peak-to-peak of the
    fluctuation), so the size of the residual can be compared with the signal
    at a glance. The time axis counts forcing periods since the start of the
    trimmed window; the grid lines mark whole periods.
    """
    dec, en = r.decomposition, r.energy
    idx = station_indices(len(r.y), r.settings.stations)
    pct_span = np.linspace(0, 100, len(r.y))

    # (title, decomposition, row index, unit, harmonic share)
    rows = [("span integral", r.integrated, 0, "N",
             r.energy_integrated.harmonic_share[0])]
    rows += [(f"y = {r.y[i]:.1f} m ({pct_span[i]:.0f} % span)", dec, i, "N/m",
              en.harmonic_share[i]) for i in idx]

    periods = (r.t - r.t[0]) * r.settings.f_forcing
    fig, axes = plt.subplots(len(rows), 2, sharex=True, squeeze=False,
                             figsize=(13, 2.0 * len(rows) + 1.2),
                             constrained_layout=True)
    label = r.frame.labels.get(r.component, r.component)

    for (title, d, k, unit, share), (ax_l, ax_r) in zip(rows, axes):
        half_range = 1.05 * np.max(np.abs(d.fluctuation[k]))
        half_range = half_range if half_range > 0 else 1.0
        mean = d.mean[k]

        ax_l.plot(periods, d.signal[k], color=COLOR_SIGNAL, lw=0.9,
                  label="signal")
        ax_l.axhline(mean, color=COLOR_MEAN, lw=1.0, ls="--", label="mean")
        ax_l.plot(periods, mean + d.harmonic[k], color=COLOR_HARMONIC,
                  lw=1.6, label="mean + harmonic")
        ax_l.set_ylim(mean - half_range, mean + half_range)

        ax_r.plot(periods, d.residual[k], color=COLOR_RESIDUAL, lw=0.9)
        ax_r.axhline(0.0, color=COLOR_MEAN, lw=0.6)
        ax_r.set_ylim(-half_range, half_range)

        ax_l.set_ylabel(f"{title}\n[{unit}]", fontsize=9)
        # Harmonic share as a small left-aligned panel title (never covers
        # the curves); the column headers below are centred.
        ax_l.set_title(f"harmonic: {100 * share:.1f} % of the fluctuation"
                       if np.isfinite(share) else "no fluctuation",
                       loc="left", fontsize=8, color="0.25")
        for ax in (ax_l, ax_r):
            ax.grid(True, color="0.9", lw=0.6)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.tick_params(labelsize=8)

    # One legend for the whole figure, below the panels (outside the axes so
    # it cannot hide data). It also defines the right column: left panels
    # show signal / mean / mean + harmonic, right panels the residual.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(axes[0, 1].lines[0])
    labels.append("residual = signal - mean - harmonic (right column)")
    fig.legend(handles, labels, loc="outside lower center", ncol=4,
               fontsize=9, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("forcing periods since the start of the trimmed window")
    fig.suptitle(f"{r.settings.case.case}, U = "
                 f"{r.settings.case.wind_speed:g} m/s - {r.frame.name} frame, "
                 f"{label}", fontsize=11)
    return fig


def _correlation_figure(r: AnalysisResult) -> Figure:
    """pcolormesh of the full station-by-station correlation matrix.

    Diverging colour map with a neutral midpoint at zero and fixed limits
    [-1, 1] so that figures of different cases are directly comparable.
    Stations without signal (NaN) are drawn blank.
    """
    c = r.correlation
    fig, ax = plt.subplots(figsize=(7.6, 6.4), constrained_layout=True)
    mesh = ax.pcolormesh(r.y, r.y, np.ma.masked_invalid(c.matrix),
                         shading="nearest", cmap="RdBu_r", vmin=-1, vmax=1,
                         rasterized=True)
    ax.set_aspect("equal")
    ax.set_xlabel("y [m]")
    ax.set_ylabel("y [m]")
    label = r.frame.labels.get(r.component, r.component)
    ax.set_title(f"Correlation of the {c.signal_name} of {label}\n"
                 f"{r.settings.case.case}, U = "
                 f"{r.settings.case.wind_speed:g} m/s", fontsize=11)
    fig.colorbar(mesh, ax=ax, label="correlation coefficient R", shrink=0.85)
    return fig


# =============================================================================
# Output
# =============================================================================
class ResultPublisher:
    """Prints the report and optionally saves / shows report and figures.
    """

    def __init__(self, output_dir: Path, *, save: bool, show: bool,
                 dpi: int = 150):
        self.output_dir = Path(output_dir)
        self.save = save
        self.show = show
        self.dpi = dpi

    def publish(self, result: AnalysisResult, report: str) -> None:
        print(report)
        if self.save:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / "report.txt"
            path.write_text(report, encoding="utf-8")
            print(f"report saved to {path}")

        figures = {
            "01_decomposition": _decomposition_figure(result),
            "02_correlation_matrix": _correlation_figure(result),
            }
        for name, fig in figures.items():
            if self.save:
                path = self.output_dir / f"{name}_{CORRELATE}.png"
                fig.savefig(path, dpi=self.dpi)
                print(f"figure saved to {path}")
        if self.show:
            plt.show()
        else:
            for fig in figures.values():
                plt.close(fig)


# =============================================================================
def main(settings: AnalysisSettings | None = None) -> AnalysisResult:
    """Run the analysis for ``settings`` (default: the USER CONFIGURATION)."""
    settings = settings or settings_from_user_config()
    result = SingleCaseAnalysis(settings).run()
    report = ReportBuilder().build(result)
    ResultPublisher(settings.resolved_output_dir, save=SAVE_OUTPUT,
                    show=SHOW_FIGURES).publish(result, report)
    return result


if __name__ == "__main__":
    for PITCH in PITCH_SWEEP:  # I know you shouldn't change constants but I'm lazy rn
        OUTPUT_DIR = Path(__file__).parent / "results/a1p00_u18p00/correlation" / f"p{PITCH:.2f}"
        main()
