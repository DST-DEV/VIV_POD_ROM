from dataclasses import dataclass
from pathlib import Path
from enum import Enum

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.animation import FuncAnimation

from viv_rom.io.cfd.cfd_reader import HyReader, FILE_PATTERNS
from viv_rom.domain.frames import MotionAlignedFrame
from viv_rom.domain.motion import FIRST_EDGEWISE_MODE


class PlotMetric(Enum):
    FORCE = "force"
    COMBINED_FORCE = "combined_force"  # magnitude sqrt(Fx^2 + Fz^2)
    POWER = "power"


class AbscissaMetric(Enum):
    TIME = "Time [s]"
    PERIOD = "Forcing period"


class MotionMetric(Enum):
    NONE = "none"  # no motion panel in the animation
    DISPLACEMENT = "displacement"
    VELOCITY = "velocity"


@dataclass
class Case:
    """One time series, fully specified by the parameters of a .1HY file."""
    pitch: float
    inclination: float
    wind_speed: float  # free-stream wind speed [m/s]
    amplitude: float = 1  # forced motion amplitude factor
    f_forcing: float = .624  # [Hz]
    label: str | None = None  # legend label (auto-generated if None)

    def __post_init__(self):
        if self.label is None:
            self.label = (f"A={self.amplitude}, pitch={self.pitch}, "
                          f"incl={self.inclination}, U={self.wind_speed}, "
                          f"f={self.f_forcing}")


@dataclass
class CaseResult:
    """Everything computed for one Case."""
    data: object  # force field returned by the reader
    lines: tuple  # 1 or 2 arrays (n_y, n_t) shown in contour + animation
    labels: tuple  # labels matching `lines`
    unit: str  # unit of `lines`
    motion: tuple | None  # 2 arrays (n_y, n_t), or None if disabled
    motion_labels: tuple | None
    motion_unit: str | None


# Define diverging colormap (only used if CENTER_CONTOURS_AT_ZERO = True)
cmap_colors = [
    "#05bdfa",  # light blue
    "#055be4",  # vibrant blue
    "#0c17bd",  # deep vibrant blue
    "#200677",  # deep blue
    "#000000",  # black at zero
    "#7f0000",  # dark red
    "#d94801",  # orange-red
    "#fca50a",  # orange
    "#fafda1",  # inferno-like yellow
]

cmap_diverging = mpl.colors.LinearSegmentedColormap.from_list(
    "blue_black_inferno", cmap_colors, N=256)

# =============================================================================
# User config
# =============================================================================
# DATA_DIR = Path("./data/archive_1D")  # folder containing the *.1HY files
# DATA_DIR = Path("./data/p85i50_a1p00_usweep")  # folder containing the *.1HY files
# DATA_DIR = Path("./data/a0p50_u18p00")  # folder containing the *.1HY files
DATA_DIR = Path("./data/a1p00_u18p00")  # folder containing the *.1HY files
N_SKIP_CYCLES = 2
CLIP_TO_WHOLE_CYCLES = True

# Add one Case per line to be shown in each axis
# F_FORCING = .624  # [Hz]
F_FORCING = .67  # [Hz]
# CASES = [
#     Case(pitch=85, inclination=50, wind_speed=18, amplitude=.5,
#          f_forcing=F_FORCING),
# ]
# CASES = [
#     Case(pitch=85, inclination=50, wind_speed=8, amplitude=1,
#          f_forcing=F_FORCING),
#     Case(pitch=85, inclination=50, wind_speed=10, amplitude=1,
#          f_forcing=F_FORCING),
#     Case(pitch=85, inclination=50, wind_speed=14, amplitude=1,
#          f_forcing=F_FORCING),
#     Case(pitch=85, inclination=50, wind_speed=18, amplitude=1,
#          f_forcing=F_FORCING),
#     Case(pitch=85, inclination=50, wind_speed=22, amplitude=1,
#          f_forcing=F_FORCING),
# ]
CASES = [
    Case(pitch=70, inclination=60, wind_speed=18, amplitude=1,
         f_forcing=F_FORCING),
    Case(pitch=80, inclination=60, wind_speed=18, amplitude=1,
         f_forcing=F_FORCING),
    Case(pitch=90, inclination=60, wind_speed=18, amplitude=1,
         f_forcing=F_FORCING),
    Case(pitch=100, inclination=60, wind_speed=18, amplitude=1,
         f_forcing=F_FORCING),
    Case(pitch=110, inclination=60, wind_speed=18, amplitude=1,
         f_forcing=F_FORCING),
]

ALIGN_FRAME = True
REMOVE_MEAN = False
NORMALIZE_ANIMATION = True  # normalizes the force/power lines (not the motion)
# FORCE: two components, COMBINED_FORCE: magnitude of Fx & Fz, POWER: power
PLOTMETRIC = PlotMetric.FORCE
# Motion panel in the animation: NONE, DISPLACEMENT or VELOCITY
MOTION_METRIC = MotionMetric.DISPLACEMENT
ABSCISSA_METRIC = AbscissaMetric.TIME
PLOT_CONTOURS = True  # one contour figure (1 or 2 axes) per case
N_LEVELS = 50  # Number of levels for the contour plot
CENTER_CONTOURS_AT_ZERO = True  # Whether to center the colormap for the contours at zero
CONTOURS_EQUAL_LIMS = False  # Whether the positive and negative cbar lims of the contour plot should be equal
OUTPUT_DIR = Path(__file__).parent / "results" / DATA_DIR.stem
SAVE_FIGS = False

# Metrics that produce a single line/contour (no second component)
SINGLE_COMPONENT = (PLOTMETRIC is PlotMetric.COMBINED_FORCE
                    or (PLOTMETRIC is PlotMetric.POWER and ALIGN_FRAME))


# =============================================================================
# Data loading
# =============================================================================
def compute_motion(case, data):
    """Return ((m1, m2), (label_1, label_2), unit) or (None, None, None)."""
    if MOTION_METRIC is MotionMetric.NONE:
        return None, None, None

    omega = 2 * np.pi * case.f_forcing

    if MOTION_METRIC is MotionMetric.VELOCITY:
        vx, vz = (FIRST_EDGEWISE_MODE.velocity(component=c, y=data.y, t=data.t,
                                               amplitude=case.amplitude,
                                               omega=omega)
                  for c in ("x", "z"))
        m1, m2, symbol, unit = vx, vz, "v", "m/s"
    elif MOTION_METRIC is MotionMetric.DISPLACEMENT:
        mode_x, mode_z = (FIRST_EDGEWISE_MODE.modeshape(component=c, y=data.y,
                                                        normalize=False)
                          for c in ("x", "z"))
        scaling = case.amplitude * np.sin(omega * data.t)

        m1 = np.atleast_2d(mode_x).T * scaling
        m2 = np.atleast_2d(mode_z).T * scaling
        symbol, unit = "u", "m"
    else:
        raise ValueError("Invalid motion metric selected")

    if ALIGN_FRAME:
        frame = MotionAlignedFrame(FIRST_EDGEWISE_MODE)
        transformed = frame.transform(data.y, m1, m2)
        m1 = np.round(transformed["fpar"], 5)
        m2 = np.round(transformed["fperp"], 5)
        labels = (f"{symbol}∥", f"{symbol}⊥")
    else:
        labels = (f"{symbol}x", f"{symbol}z")

    return (m1, m2), labels, unit


def compute_case(reader, case):
    """Return a CaseResult for one case."""
    data = reader.retrieve_force_field(amplitude=case.amplitude,
                                       pitch=case.pitch,
                                       inclination=case.inclination,
                                       wind_speed=case.wind_speed,
                                       n_skip_cycles=N_SKIP_CYCLES,
                                       f_forcing=F_FORCING,
                                       whole_cycles=CLIP_TO_WHOLE_CYCLES).data

    if PLOTMETRIC is PlotMetric.FORCE:
        if ALIGN_FRAME:
            frame = MotionAlignedFrame(FIRST_EDGEWISE_MODE)
            forces_transformed = frame.transform(data.y, data.Fx, data.Fz)
            lines = (forces_transformed["fpar"], forces_transformed["fperp"])

            labels = tuple(frame.labels.values())
        else:
            lines = (data.Fx, data.Fz)
            labels = ("Fx", "Fz")

        unit = "N/m"
    elif PLOTMETRIC is PlotMetric.COMBINED_FORCE:
        # Magnitude is invariant to the frame rotation, so ALIGN_FRAME has no
        # effect here
        lines = (np.hypot(data.Fx, data.Fz),)
        labels = ("|F|",)
        unit = "N/m"
    elif PLOTMETRIC is PlotMetric.POWER:
        omega = 2 * np.pi * case.f_forcing
        vx = FIRST_EDGEWISE_MODE.velocity(component="x", y=data.y, t=data.t,
                                          amplitude=case.amplitude,
                                          omega=omega)
        vz = FIRST_EDGEWISE_MODE.velocity(component="z", y=data.y, t=data.t,
                                          amplitude=case.amplitude,
                                          omega=omega)

        if ALIGN_FRAME:
            # Power perpendicular to motion is always zero => single line
            lines = (data.Fx * vx + data.Fz * vz,)
            labels = ("P∥",)
        else:
            lines = (data.Fx * vx, data.Fz * vz)
            labels = ("Px", "Pz")

        unit = "W/m"
    else:
        raise ValueError("Invalid plot metric selected")

    if REMOVE_MEAN:
        # Not in-place, so the arrays stored in `data` are never modified
        lines = tuple(ld - ld.mean(axis=1)[:, None] for ld in lines)

    motion, motion_labels, motion_unit = compute_motion(case, data)
    return CaseResult(data, lines, labels, unit, motion, motion_labels,
                      motion_unit)


reader = HyReader(DATA_DIR, file_pattern=FILE_PATTERNS["piau"])
results = [compute_case(reader, case) for case in CASES]

# Labels/units are identical for all cases (they only depend on the metric)
labels = results[0].labels
lines_unit = results[0].unit
n_components = len(labels)

# One distinct color per case
case_colors = [plt.get_cmap("tab10")(i % 10) for i in range(len(CASES))]

# =============================================================================
# 2D contour plots (one figure per case)
# =============================================================================
if PLOT_CONTOURS:
    for case, res in zip(CASES, results):
        data = res.data
        if n_components == 1:
            fig_cont, ax_cont = plt.subplots(figsize=(8, 7))
            ax_cont = [ax_cont,]
        else:
            fig_cont, ax_cont = plt.subplots(figsize=(16, 7), ncols=2)
        fig_cont.suptitle(case.label)
        if ABSCISSA_METRIC is AbscissaMetric.TIME:
            Y, X = np.meshgrid(data.y, data.t)
            xticks = None
        elif ABSCISSA_METRIC is AbscissaMetric.PERIOD:
            period_len = 1 / F_FORCING
            period_fraction = data.t / period_len
            Y, X = np.meshgrid(data.y, period_fraction)
            xticks = np.arange(period_fraction[0], period_fraction[-1]+.1, 1)
        else:
            raise ValueError("Invalid abscissa metric.")

        for idx_ax, ax in enumerate(ax_cont):
            ax.set_title(labels[idx_ax])

            Z = res.lines[idx_ax].T
            if np.nanmin(Z) == np.nanmax(Z):
                continue

            vmin = np.floor(np.nanmin(Z) / 10) * 10
            vmax = np.ceil(np.nanmax(Z) / 10) * 10
            # Centering at zero only makes sense if the data crosses zero
            # (e.g. not for the force magnitude)
            if CENTER_CONTOURS_AT_ZERO and vmin < 0 < vmax:
                if CONTOURS_EQUAL_LIMS:
                    vmax = np.nanmax([np.abs(vmin), np.abs(vmax)])
                    vmin = -vmax

                norm = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
                cmap_contourf = cmap_diverging
            else:
                norm = None
                cmap_contourf = "inferno"
            levels = np.linspace(vmin, vmax, N_LEVELS+1)
            CS = ax.contourf(X, Y, Z, levels=levels, cmap=cmap_contourf,
                             norm=norm)

            ax.set_xlabel(ABSCISSA_METRIC.value)
            if xticks is not None:
                ax.set_xticks(xticks)
            ax.set_ylabel("y [m]")

            divider = make_axes_locatable(ax)
            cax = divider.append_axes('right', size='5%', pad=0.05)

            cbar = fig_cont.colorbar(CS, cax=cax, orientation='vertical')
            cbar.ax.set_ylabel(labels[idx_ax] + " " + lines_unit)

            # Set ticks for colorbar
            cbar_mag_log = np.log10(max(abs(vmin), abs(vmax)))
            if cbar_mag_log-int(cbar_mag_log) >= .35:
                cbar_tick_step = 10**int(cbar_mag_log)
            else:
                cbar_tick_step = 2 * 10**(int(cbar_mag_log) - 1)  # 20 steps

            cbar_ticks = np.arange(
                np.ceil(vmin / cbar_tick_step) * cbar_tick_step,
                np.floor(vmax / cbar_tick_step) * cbar_tick_step + 1e-3,
                cbar_tick_step)
            cbar.set_ticks(cbar_ticks)

        if len(ax_cont) == 1:
            fig_cont.subplots_adjust(left=0.1, right=0.9,
                                     top=0.92, bottom=0.1,
                                     wspace=0.25)
        else:
            fig_cont.subplots_adjust(left=0.05, right=0.95,
                                     top=0.92, bottom=0.1,
                                     wspace=0.25)

        if SAVE_FIGS:
            case_dir = OUTPUT_DIR / (f"a{case.amplitude:.1f}"
                                     + f"_p{case.pitch:.2f}"
                                     + f"_i{case.inclination:.2f}"
                                     + f"_u{case.wind_speed:.2f}") \
                                     / "data"
            case_dir.mkdir(exist_ok=True, parents=True)
            fig_cont_name = "Hovmoller_" + PLOTMETRIC.value
            fig_cont.savefig(case_dir / (fig_cont_name + ".png"), dpi=150)
            fig_cont.savefig(case_dir / (fig_cont_name + ".svg"))
            print(f"Figures saved to {case_dir}")

# =============================================================================
# Animation
# =============================================================================
show_motion = MOTION_METRIC is not MotionMetric.NONE
fig_anim, force_axes = plt.subplots(figsize=(10, 4 * n_components + 1),
                                    nrows=n_components, sharex=True,
                                    squeeze=False)
force_axes = list(force_axes[:, 0])

# Motion components shown on the twin axis of each force/power axis: with two
# components, axis k shows motion component k; with a single force/power axis
# both motion components share its twin axis.
if n_components == 2:
    motion_idx = [[0], [1]]
else:
    motion_idx = [[0, 1]]
motion_ls = ["--", ":"]  # solid lines are always the force/power

if NORMALIZE_ANIMATION:
    norm_factors = [[np.abs(r.lines[k]).max() or 1 for r in results]
                    for k in range(n_components)]
else:
    norm_factors = [[1.0] * len(results) for _ in range(n_components)]

# force_lines[k][i]: line of component k for case i
force_lines = [[] for _ in range(n_components)]
for case, color in zip(CASES, case_colors):
    for k, ax in enumerate(force_axes):
        line, = ax.plot([], [], color=color, label=case.label)
        force_lines[k].append(line)

# Motion on twin axes: motion_lines[k][i] = list of lines (one per component)
twin_axes = []
motion_lines = [[] for _ in range(n_components)]
if show_motion:
    for k, ax in enumerate(force_axes):
        twin_axes.append(ax.twinx())
        for case, color in zip(CASES, case_colors):
            motion_lines[k].append([
                twin_axes[k].plot([], [], color=color, ls=motion_ls[j],
                                  alpha=.8)[0]
                for j in range(len(motion_idx[k]))])

title = force_axes[0].text(0.5, 0.85, "",
                           bbox={'facecolor': 'w', 'alpha': 0.5, 'pad': 5},
                           transform=force_axes[0].transAxes, ha="center")

# Axis limits cover all cases
span_min = min(r.data.y.min() for r in results)
span_max = max(r.data.y.max() for r in results)


def padded_limits(lo, hi, margin=0.0):
    if lo == hi:  # e.g. an all-zero line: avoid a degenerate axis
        return lo - 1, hi + 1
    return lo - margin * (hi - lo), hi + margin * (hi - lo)


for k, ax in enumerate(force_axes):
    lo = min(r.lines[k].min()/n for r, n in zip(results, norm_factors[k]))
    hi = max(r.lines[k].max()/n for r, n in zip(results, norm_factors[k]))
    ax.set_ylim(*padded_limits(lo, hi))
    ax.set_ylabel(f"{labels[k]} [{lines_unit}]")
    ax.grid(True)

if show_motion:
    motion_unit = results[0].motion_unit
    motion_labels = results[0].motion_labels
    for k, tax in enumerate(twin_axes):
        lo = min(r.motion[j].min() for r in results for j in motion_idx[k])
        hi = max(r.motion[j].max() for r in results for j in motion_idx[k])
        tax.set_ylim(*padded_limits(lo, hi, margin=0.05))
        tax.set_ylabel(", ".join(motion_labels[j] for j in motion_idx[k])
                       + f" [{motion_unit}]")

    # Line style legend: solid = force/power, dashed/dotted = motion
    for k, tax in enumerate(twin_axes):
        handles = [Line2D([], [], color="k", ls="-", label=labels[k])]
        handles += [Line2D([], [], color="k", ls=motion_ls[j], alpha=.8,
                           label=motion_labels[mj])
                    for j, mj in enumerate(motion_idx[k])]
        tax.legend(handles=handles, loc="lower right", fontsize="small")

force_axes[0].set_xlim(span_min, span_max)
force_axes[-1].set_xlabel('y [m]')
force_axes[0].legend(loc="upper right", fontsize="small")

# In case the number of time steps doesn't match: animate up to the shortest
n_frames = min(len(r.data.t) for r in results)


def update(frame):
    for i, res in enumerate(results):
        for k in range(n_components):
            force_lines[k][i].set_data(
                res.data.y, res.lines[k][:, frame]/norm_factors[k][i])
            if show_motion:
                for j, mj in enumerate(motion_idx[k]):
                    motion_lines[k][i][j].set_data(res.data.y,
                                                   res.motion[mj][:, frame])

    # Time of the first case is shown (cases are stepped frame by frame)
    title.set_text(f"t = {results[0].data.t[frame]:.2f} s")

    artists = [ln for comp in force_lines for ln in comp]
    artists += [ln for comp in motion_lines for case_l in comp for ln in case_l]
    return (*artists, title)


ani = FuncAnimation(
    fig_anim,
    update,
    frames=n_frames,
    interval=10,
    blit=True
)

plt.show()
