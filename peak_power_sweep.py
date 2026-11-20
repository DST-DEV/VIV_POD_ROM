"""Instantaneous spanwise power at the power peak of the two dominant regions.

Supported sweeps: wind speed, pitch angle, inclination angle. The swept
parameter is varied over SWEEP_VALUES (or over all matching simulations), all
other parameters are fixed at the values in BASE_PARAMS.

For every case of a sweep:
  1. The time series are split based on a specified y-position.
  2. The regional power P_R(t) = int_region P(y, t) dy is computed.
  3. The time of the maximum of P_R(t) is found for each region.
  4. The spanwise power distribution P(y, t_peak) is extracted at that time.
  5. The lock-in position is estimated from the vortex-shedding frequencies.

Results are written to
    <DATA_DIR.parent>/results/<data subfolder>/<parameter>_sweep/<masked case>/peak_power/
where <masked case> is e.g. a1_p85_iXX_u18 for an inclination sweep.
"""
from __future__ import annotations

import re
from enum import Enum
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from intersect import intersection

from viv_rom.io.cfd.cfd_reader import HyReader, FILE_PATTERNS
from viv_rom.domain.frames import MotionAlignedFrame
from viv_rom.domain.motion import FIRST_EDGEWISE_MODE
from viv_rom.spectral.config import SpectralConfig
from viv_rom.spectral.pipeline import analyse as spectral_analyse


# =============================================================================
# Enums
# =============================================================================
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


class AbscissaMetric(Enum):
    TIME = "Time [s]"
    PERIOD = "Forcing period"


# =============================================================================
# User config
# =============================================================================
SWEEP = Sweep.WIND_SPEED
SWEEP_MODE = SweepMode.ALL

# Values of the swept parameter (used with SweepMode.VALUES)
SWEEP_VALUES: dict[Sweep, list[float]] = {
    Sweep.WIND_SPEED: list(range(8, 23)),   # 8..22 m/s in 1 m/s steps
    Sweep.PITCH: [70, 80, 90, 100, 110],
    Sweep.INCLINATION: [10, 20, 30, 40, 50, 60, 80],
}

# Fixed parameters (the entry of the swept parameter is ignored)
BASE_PARAMS: dict[str, float] = dict(
    amplitude=1.0 if SWEEP is Sweep.WIND_SPEED else 0.5,
    pitch=85,
    inclination=50,
    wind_speed=18,
)

# Folder with the *.1HY files for each sweep (must lie below DATA_DIR)
DATA_DIR = Path(__file__).parent / "data"
DATA_DIRS: dict[Sweep, Path] = {
    Sweep.WIND_SPEED: DATA_DIR / "p85i50_a1p00_usweep",
    Sweep.PITCH: DATA_DIR / "a0p50_u18p00",
    Sweep.INCLINATION: DATA_DIR / "a0p50_u18p00",
}

NAMING_SCHEME = "piau"
N_SKIP = 400
F_FORCING = 0.67  # [Hz]

FIXED_SPLIT_Y = 75

# True: fold the window onto one forcing period (average over all periods) and
# take the peak of that mean cycle. False: use the raw time series of the
# window (the single highest peak over all periods).
PHASE_AVERAGE = False

NORMALIZE_WIND_SPEED = False   # divide energy by U^2

SHARED_COLOR_SCALE = True  # same color limits for both regions
SAVE_FIGS = True

# Time vs. span plot (one figure per case) of the total injected power
# P = Fx*vx + Fz*vz, with the peak times of both regions marked.
PLOT_POWER_TIMESERIES = False
POWER_TIMESERIES_VALUES: list[float] | None = None  # None = all swept values
ABSCISSA_METRIC = AbscissaMetric.PERIOD
N_LEVELS = 50   # number of contour levels
REGION_MARK_COLORS = ("w", "magenta")   # peak-time markers of region 1 / 2

# Lock-in position estimate (same method as compare_parametric.py): the
# vortex-shedding frequency estimate f_vs = mean(f_low, f_high) is compared with
# the forcing/natural frequency f_n. Lock-in is estimated where
# |f_vs - f_n| / f_n crosses LOCK_IN_THRESHOLDS (5 % -> lock-in at f_n,
# 100 % -> lock-in at the harmonic); the outermost crossing is used.
SHOW_LOCK_IN = True
LOCK_IN_THRESHOLDS = (0.08, 1.0)
LOCK_IN_STYLE = dict(ls="--", lw=2, c="g")
R_ROOT = 2.8  # [m] Blade root radius (shedding estimate covers y >= R_ROOT)

REGION_NAMES = ("region 1 (inboard)", "region 2 (outboard)")

# Diverging colormap (blue - black at zero - inferno-like)
cmap_diverging = mpl.colors.LinearSegmentedColormap.from_list(
    "blue_black_inferno",
    ["#05bdfa", "#055be4", "#0c17bd", "#200677", "#000000",
     "#7f0000", "#d94801", "#fca50a", "#fafda1"], N=256)

PARAM_LETTERS = {"a": "amplitude", "p": "pitch", "i": "inclination",
                 "u": "wind_speed"}


# =============================================================================
# Case naming and sweep logic
# =============================================================================
def output_root(sweep: Sweep) -> Path:
    pitch = "XX" if sweep is Sweep.PITCH else f"{BASE_PARAMS['pitch']:02g}"
    incl = ("XX" if sweep is Sweep.INCLINATION
            else f"{BASE_PARAMS['inclination']:02g}")
    ws = ("XX" if sweep is Sweep.WIND_SPEED
          else f"{BASE_PARAMS['wind_speed']:02g}")
    masked_case = f"a{BASE_PARAMS['amplitude']:02g}_p{pitch}_i{incl}_u{ws}"

    path = DATA_DIR.parent / "results" \
        / DATA_DIRS[sweep].relative_to(DATA_DIR) \
        / f"{sweep.key}_sweep" \
        / masked_case
    return path


def case_pattern(scheme: str) -> re.Pattern:
    """Regex matching file names whose parameters follow `scheme`
    (e.g. 'apiu' -> a<amp>p<pitch>i<incl>u<speed>.1HY, '_' between optional)."""
    parts = [f"{letter}(?P<{PARAM_LETTERS[letter]}>[-+]?\\d*\\.?\\d+)"
             for letter in scheme]
    return re.compile("_?".join(parts) + r"\.1HY$", re.IGNORECASE)


FILE_PATTERN = case_pattern(NAMING_SCHEME)


def fixed_params(sweep: Sweep) -> list:
    """Fixed parameter names, e.g. ('amplitude', 'inclination', 'wind_speed')
    for a pitch sweep."""
    return [param for param in BASE_PARAMS.keys() if param != sweep.key]


def case_params(sweep: Sweep, value: float) -> dict[str, float]:
    params = dict(BASE_PARAMS)
    params[sweep.key] = value
    return params


def sweep_values(sweep: Sweep) -> list[float]:
    """Values of the swept parameter that are analysed."""
    if SWEEP_MODE is SweepMode.VALUES:
        return sorted(SWEEP_VALUES[sweep])

    if SWEEP_MODE is SweepMode.ALL:
        cases = []
        for file in sorted(DATA_DIRS[sweep].iterdir()):
            match = FILE_PATTERN.match(file.name)
            if match:
                cases.append({key: float(match.group(key))
                              for key in PARAM_LETTERS.values()})
        values = sorted({c[sweep.key] for c in cases
                         if all(c[param] == BASE_PARAMS[param]
                                for param in fixed_params(sweep))})
        if not values:
            raise OSError("No matching cases found.")
        return values

    raise ValueError("Invalid sweep mode")


def _num(v):
    """int for whole numbers, else float (as the reader expects)."""
    return int(v) if float(v).is_integer() else float(v)


# =============================================================================
# Helpers
# =============================================================================
def window_slice(t, f_forcing):
    """Slice of the samples covering an integer number of forcing periods."""
    n_periods = int(np.floor((t[-1] - t[0]) * f_forcing + 1e-9))
    if n_periods < 1:
        raise ValueError("Time series shorter than one forcing period")
    t_end = t[0] + n_periods / f_forcing
    idx_end = int(np.argmin(np.abs(t - t_end)))
    return slice(0, idx_end + 1), n_periods


def fourier_coeff(x, t, omega, k):
    """Complex amplitude c_k(y) such that x ~ Re[c_k exp(i k omega t)].

    x has shape (ny, nt). k = 0 returns the (real) time mean.
    """
    span = t[-1] - t[0]
    if k == 0:
        return np.trapezoid(x, t, axis=-1) / span
    return 2.0 / span * np.trapezoid(x * np.exp(-1j * k * omega * t), t,
                                     axis=-1)


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def region_weights(y, lo, hi):
    """Weights w such that  int_lo^hi f dy = w @ f  (trapezoid, exact edges)."""
    w = np.zeros_like(y, dtype=float)
    for i in range(len(y) - 1):
        a, b = max(y[i], lo), min(y[i + 1], hi)  # Clip to interval limits
        if b <= a:
            continue
        dy = y[i + 1] - y[i]

        # Calculate fractional interval
        sa, sb = (a - y[i]) / dy, (b - y[i]) / dy

        # Calculate weight of left and right edge of interval
        w[i] += 0.5 * (b - a) * ((1 - sa) + (1 - sb))
        w[i + 1] += 0.5 * (b - a) * (sa + sb)
    return w


def lock_in_positions(params, y):
    """Spanwise lock-in position estimate for one case (y: all stations).

    Returns one y-position per entry of LOCK_IN_THRESHOLDS (NaN if the
    relative frequency difference never crosses the threshold).
    """
    shedding = spectral_analyse(SpectralConfig(
        amplitude=float(params["amplitude"]), pitch=float(params["pitch"]),
        inclination=float(params["inclination"]),
        wind_speed=float(params["wind_speed"]),
        data_dir=DATA_DIRS[SWEEP], field="both", frame="motion",
        unwrap_phase=True, n_skip=N_SKIP)).shedding

    f_n = shedding.f_forcing
    f_vs = np.mean([shedding.f_low, shedding.f_high], axis=0)
    rel_diff = np.abs(f_vs - f_n) / f_n

    # Shedding estimate lives on the stations y >= R_ROOT
    y_span = y[y >= R_ROOT]
    if len(y_span) != len(rel_diff):
        raise ValueError(f"Shedding estimate has {len(rel_diff)} stations but "
                         f"{len(y_span)} stations have y >= {R_ROOT}")

    positions = []
    for thr in LOCK_IN_THRESHOLDS:
        inter = intersection(y_span, rel_diff, y_span,
                             np.full_like(y_span, thr))
        positions.append(inter[0][-1] if len(inter) else np.nan)
        # x_int, _ = intersection(y_span, rel_diff, y_span,
        #                         np.full_like(y_span, thr))
        # positions.append(x_int[-1] if len(x_int) else np.nan)
    return positions


def analyse_case(reader, params):
    data = reader.retrieve_force_field(amplitude=_num(params["amplitude"]),
                                       pitch=_num(params["pitch"]),
                                       inclination=_num(params["inclination"]),
                                       wind_speed=_num(params["wind_speed"]),
                                       n_skip=N_SKIP, n_last=None).data
    wind_speed = float(params["wind_speed"])
    amplitude = float(params["amplitude"])
    y, t = data.y, data.t
    omega = 2 * np.pi * F_FORCING

    vx = FIRST_EDGEWISE_MODE.velocity(component="x", y=y, t=t,
                                      amplitude=amplitude, omega=omega)
    vz = FIRST_EDGEWISE_MODE.velocity(component="z", y=y, t=t,
                                      amplitude=amplitude, omega=omega)
    frame = MotionAlignedFrame(FIRST_EDGEWISE_MODE)
    v_par = frame.transform(y, vx, vz)["fpar"]
    P = data.Fx * vx + data.Fz * vz  # instantaneous power [W/m]
    if NORMALIZE_WIND_SPEED:
        P = P / wind_speed**2

    # Slice data into full period window
    sl, n_periods = window_slice(t, F_FORCING)
    tw, Pw = t[sl], P[:, sl]

    # Regions
    Pbar = fourier_coeff(Pw, tw, omega, 0).real  # Time mean sectional power
    Vh = fourier_coeff(v_par[:, sl], tw, omega, 1)
    v_amp = np.abs(Vh)

    regions = [(y[0], FIXED_SPLIT_Y), (FIXED_SPLIT_Y, y[-1])]

    # Cycle to search for the peaks
    if PHASE_AVERAGE:
        dt = np.median(np.diff(tw))
        nb = max(int(round(1 / (F_FORCING * dt))), 8)  # bins per period
        u = ((tw - tw[0]) * F_FORCING) % 1.0  # fractional position in forcing period
        ib = np.minimum((u * nb).astype(int), nb - 1)  # bin index of each sample

        # Calculate mean power over all samples in each bin
        Pc = np.full((len(y), nb), np.nan)
        for b in range(nb):
            m = ib == b
            if m.any():
                Pc[:, b] = Pw[:, m].mean(axis=1)

        # Calculate bin center times
        t_c = tw[0] + (np.arange(nb) + 0.5) / (nb * F_FORCING)
    else:
        Pc, t_c = Pw, tw

    # Phase of the motion: theta = 0 at maximum of the parallel velocity
    # (measured at the station with the largest velocity amplitude)
    phi_v = np.angle(Vh[int(np.argmax(v_amp))])
    theta_c = wrap_deg(np.degrees(omega * t_c + phi_v))
    theta_c[theta_c <= -90] = 360 + theta_c[theta_c <= -90]

    # Peak time per region and spanwise power at that time
    out = {"y": y, "regions": np.array(regions), "n_periods": n_periods,
           "p_peak": np.zeros((2, len(y))), "t_peak": np.zeros(2),
           "theta": np.zeros(2), "P_R_peak": np.zeros(2),
           "P_R_mean": np.zeros(2),
           "t": t, "P": P, "t_peak_abs": [None, None]}
    for r, (lo, hi) in enumerate(regions):
        w = region_weights(y, lo, hi)
        P_R = w @ Pc  # regional power vs time [W]

        idx_lo = np.argwhere(y >= lo)[0].item() if y.max() >= lo else 0
        idx_hi = np.argwhere(y <= hi)[-1].item() if y.min() <= hi else len(y)
        Pc_region = Pc[idx_lo:idx_hi, :]
        ip_lin = int(np.nanargmax(Pc_region))  # linear index
        # ip_span = ip_lin // Pc.shape[1]  # Spanwise index of the peak
        ip_time = ip_lin % Pc.shape[1]  # Time index of the peak

        out["p_peak"][r] = Pc[:, ip_time]
        out["t_peak"][r] = (t_c[ip_time] - tw[0]) if PHASE_AVERAGE \
            else t_c[ip_time]
        out["theta"][r] = theta_c[ip_time]
        out["P_R_peak"][r] = P_R[ip_time]
        out["P_R_mean"][r] = w @ Pbar

        # Peak time(s) on the time axis of the data: the phase-averaged peak
        # recurs once per forcing period, the raw peak occurs once.
        if PHASE_AVERAGE:
            t_abs = t_c[ip_time] + np.arange(n_periods) / F_FORCING
            out["t_peak_abs"][r] = t_abs[t_abs <= tw[-1] + 1e-9]
        else:
            out["t_peak_abs"][r] = np.array([t_c[ip_time]])
    return out


def plot_power_timeseries(res, value):
    """Time vs. span contour of the total injected power of one case, with the
    peak times of the two regions marked."""
    y, t, P = res["y"], res["t"], res["P"]
    if ABSCISSA_METRIC is AbscissaMetric.TIME:
        scale, xticks = 1.0, None
    elif ABSCISSA_METRIC is AbscissaMetric.PERIOD:
        scale = F_FORCING   # time -> forcing periods
        xticks = np.arange(t[0] * scale, t[-1] * scale + .1, 1)
    else:
        raise ValueError("Invalid abscissa metric.")
    Y, X = np.meshgrid(y, t * scale)
    Z = P.T

    vmin = min(np.nanmin(Z), -1e-12)
    vmax = max(np.nanmax(Z), 1e-12)
    norm = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    levels = np.linspace(vmin, vmax, N_LEVELS + 1)

    fig, ax = plt.subplots(figsize=(8, 7))
    CS = ax.contourf(X, Y, Z, levels=levels, cmap=cmap_diverging, norm=norm)
    ax.set_xlabel(ABSCISSA_METRIC.value)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_ylabel("y [m]")
    ax.set_title(f"Total injected power, {SWEEP.key} = {value:g}")

    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    cbar = fig.colorbar(CS, cax=cax, orientation="vertical")
    cbar.ax.set_ylabel("P [W/m / (m/s)^2]" if NORMALIZE_WIND_SPEED
                       else "P [W/m]")

    # Region split and peak times used for the spanwise plots
    ax.axhline(FIXED_SPLIT_Y, color="0.7", ls=":", lw=1, label="region split")
    for r, t_marks in enumerate(res["t_peak_abs"]):
        for k, tm in enumerate(t_marks):
            ax.axvline(tm * scale, color=REGION_MARK_COLORS[r],
                       ls="-" if r == 0 else "--", lw=1.2,
                       label=f"peak of {REGION_NAMES[r]}" if k == 0 else None)
    ax.legend(loc="upper right", fontsize="small", framealpha=0.7)
    fig.tight_layout()
    return fig


# =============================================================================
# Sweep
# =============================================================================
values_list = sweep_values(SWEEP)
values = np.asarray(values_list, dtype=float)
nV = len(values)
out_root = output_root(SWEEP)
OUTPUT_DIR = out_root / "peak_power"
print(f"{SWEEP.key} sweep {values_list}\nresults in {OUTPUT_DIR}")

reader = HyReader(DATA_DIRS[SWEEP], file_pattern=FILE_PATTERNS[NAMING_SCHEME])

y_ref = None
results = [None] * nV
for i, v in enumerate(values_list):
    try:
        results[i] = analyse_case(reader, case_params(SWEEP, v))
    except Exception as exc:  # keep the sweep going, leave a gap in the plot
        print(f"{SWEEP.key} = {v:g} skipped: {exc!r}")
        continue
    if y_ref is None:
        y_ref = results[i]["y"]

if y_ref is None:
    raise SystemExit("No case could be analysed")

p_peak = np.full((nV, 2, len(y_ref)), np.nan)
reg = np.full((nV, 2, 2), np.nan)
theta = np.full((nV, 2), np.nan)
t_peak = np.full((nV, 2), np.nan)
pr_peak = np.full((nV, 2), np.nan)
pr_mean = np.full((nV, 2), np.nan)
for i, res in enumerate(results):
    if res is None:
        continue
    for r in range(2):  # interpolate onto a common spanwise grid
        p_peak[i, r] = np.interp(y_ref, res["y"], res["p_peak"][r])
    reg[i] = res["regions"]
    theta[i] = res["theta"]
    t_peak[i] = res["t_peak"]
    pr_peak[i] = res["P_R_peak"]
    pr_mean[i] = res["P_R_mean"]
dtheta = np.abs(wrap_deg(theta[:, 1] - theta[:, 0]))

# Lock-in position estimate per case: shape (nV, len(LOCK_IN_THRESHOLDS))
lock_in = np.full((nV, len(LOCK_IN_THRESHOLDS)), np.nan)
if SHOW_LOCK_IN:
    for i, v in enumerate(values_list):
        try:
            lock_in[i] = lock_in_positions(case_params(SWEEP, v), y_ref)
        except Exception as exc:  # leave a gap in the lock-in lines
            print(f"{SWEEP.key} = {v:g} lock-in estimate skipped: {exc!r}")

# =============================================================================
# Printed results
# =============================================================================
tlabel = "tau [s]" if PHASE_AVERAGE else "t [s]"
pr_label = ("P_R,pk [W / (m/s)^2]" if NORMALIZE_WIND_SPEED else "P_R,pk [W]")
print("\nPeak of the regional power "
      f"({'phase-averaged cycle' if PHASE_AVERAGE else 'raw time series'}); "
      "theta = phase rel. to max. velocity")
region_header = (f"{'y [m]':>15} {tlabel:>8} {'theta':>7} {pr_label:>21}")
print(f"{SWEEP.letter:>8} | region 1: {region_header} | region 2: "
      f"{region_header} | {'dtheta':>7}")
for i, v in enumerate(values_list):
    if results[i] is None:
        print(f"{v:8g} | skipped")
        continue
    cells = []
    for r in range(2):
        cells.append(f"{reg[i, r, 0]:6.1f}-{reg[i, r, 1]:<8.1f} "
                     f"{t_peak[i, r]:8.3f} {theta[i, r]:7.1f} "
                     f"{pr_peak[i, r]:21.1f}")
    print(f"{v:8g} | {cells[0]} | {cells[1]} | {dtheta[i]:7.1f}")

# =============================================================================
# Plots
# =============================================================================
# Figure 1: spanwise power at the peak time of each region
vmin_all = min(np.nanmin(p_peak), -1e-12)
vmax_all = max(np.nanmax(p_peak), 1e-12)

fig1, axes = plt.subplots(ncols=2, sharey=True, figsize=(15, 6.5))
for r, ax in enumerate(axes):
    if SHARED_COLOR_SCALE:
        vmin, vmax = vmin_all, vmax_all
    else:
        vmin = min(np.nanmin(p_peak[:, r]), -1e-12)
        vmax = max(np.nanmax(p_peak[:, r]), 1e-12)
    norm = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    mesh = ax.pcolormesh(y_ref, values, p_peak[:, r, :], shading="nearest",
                         cmap=cmap_diverging, norm=norm)
    if SHOW_LOCK_IN:
        for k, thr in enumerate(LOCK_IN_THRESHOLDS):
            ax.plot(lock_in[:, k], values, **LOCK_IN_STYLE,
                    label=f"lock-in estimate ({thr:.0%} $|f_{{vs}}-f_n|/f_n$)")
    ax.set_title(f"P(y) at the peak of {REGION_NAMES[r]}")
    ax.set_xlabel("y [m]")
    cbar = fig1.colorbar(mesh, ax=ax, pad=0.02)
    if NORMALIZE_WIND_SPEED:
        cbar_label = "P [W/m / (m/s)^2]"
    else:
        cbar_label = "P [W/m]"
    cbar.set_label(cbar_label)
axes[0].set_ylabel(SWEEP.label)
if SHOW_LOCK_IN:
    axes[0].legend(loc="lower left", fontsize="small")
fig1.tight_layout()

# Figure 2: when the peaks occur and how large they are
fig2, (axa, axb, axc) = plt.subplots(ncols=3, figsize=(16, 4.8))
for r in range(2):
    axa.plot(values, theta[:, r], "o-", label=REGION_NAMES[r])
    axc.plot(values, pr_peak[:, r], "o-", label=REGION_NAMES[r])
axa.set_ylabel("Peak phase [deg] (0 = max. velocity)")
axa.set_ylim(-90, np.nanmax(theta+10))
axa.set_yticks(np.arange(-90, 181, 90))
axb.plot(values, dtheta, "ko-")
axb.axhline(180, color="0.5", ls="--", lw=0.8)
axb.set_ylabel("|Phase difference| of the peaks [deg]")
axb.set_ylim(0, 190)
if NORMALIZE_WIND_SPEED:
    axc_ylabel = "Peak regional power [W / (m/s)^2]"
else:
    axc_ylabel = "Peak regional power [W]"
axc.set_ylabel(axc_ylabel)
for a in (axa, axb, axc):
    a.set_xlabel(SWEEP.label)
    a.grid(True, alpha=0.3)
axa.legend(fontsize="small")
axc.legend(fontsize="small")
fig2.tight_layout()

if SAVE_FIGS:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig1.savefig(OUTPUT_DIR / "peak_power_spanwise.png", dpi=150)
    fig1.savefig(OUTPUT_DIR / "peak_power_spanwise.svg")
    fig2.savefig(OUTPUT_DIR / "peak_phase.png", dpi=150)

# Figures 3+: time vs. span power injection, one figure per case
if PLOT_POWER_TIMESERIES:
    for i, v in enumerate(values_list):
        if results[i] is None:
            continue
        if POWER_TIMESERIES_VALUES is not None and not any(
                np.isclose(v, w) for w in POWER_TIMESERIES_VALUES):
            continue
        fig_ts = plot_power_timeseries(results[i], v)
        if SAVE_FIGS:
            name = f"power_timeseries_{SWEEP.letter}{v:g}"
            fig_ts.savefig(OUTPUT_DIR / (name + ".png"), dpi=150)
            fig_ts.savefig(OUTPUT_DIR / (name + ".svg"))

plt.show()
