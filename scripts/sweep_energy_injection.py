"""Per-cycle mean energy injection over a parameter sweep.

For every simulation of the sweep the sectional power transferred from the
flow to the prescribed first-edgewise-mode motion,

    p(y, t) = Fx * vx + Fz * vz        [W/m],

is integrated over every complete forcing cycle, E_c(y) = int p dt [J/m],
and averaged over the cycles. Two figures are made:

1. Mean energy injection per cycle integrated over the span [J/cycle]
   (one scalar per simulation) versus the swept parameter.
2. Mean spanwise energy injection per cycle E(y) [J/m] of all simulations
   overlaid, coloured by the swept parameter (inferno colour map).
3. Amplitude of the force component parallel to the motion (F_par, see
   ``viv_rom.domain.frames.MotionAlignedFrame``) that is in phase with the
   motion velocity, i.e. the cos(omega t) coefficient of F_par at the forcing
   frequency [N/m]. Positive values inject energy into the motion. Shown as
   span mean (marker) with the min/max over the span (bars).

For a wind speed sweep, U^1 and U^2 trend lines are added to plots 1 and 3.
``TREND_FIT`` selects the least-squares model: c * U^n (through the origin)
or c * U^n + b (with intercept).
"""
from enum import Enum
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from viv_rom.domain.frames import MotionAlignedFrame
from viv_rom.domain.motion import FIRST_EDGEWISE_MODE
from viv_rom.io.cfd.cfd_reader import HyReader
from viv_rom.spectral.cycle_energy import (cycle_energy_analysis,
                                           per_cycle_integral)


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


class TrendFit(Enum):
    """Least-squares model of the U^n trend lines."""
    THROUGH_ORIGIN = "c * U^n"
    WITH_INTERCEPT = "c * U^n + b"


# =============================================================================
# User configuration
# =============================================================================
SWEEP = Sweep.PITCH
SWEEP_MODE = SweepMode.VALUES

# Values of the swept parameter
SWEEP_VALUES: dict[Sweep, list[float]] = {
    Sweep.WIND_SPEED: list(range(8, 19)),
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
DATA_DIR = Path().cwd() / "data"
DATA_DIRS: dict[Sweep, Path] = {
    Sweep.WIND_SPEED: DATA_DIR / "p85i50_a1p00_usweep",
    # Sweep.PITCH: DATA_DIR / "a0p50_u18p00_extended",
    Sweep.PITCH: DATA_DIR / "a1p00_u18p00",
    Sweep.INCLINATION: DATA_DIR / "a0p50_u18p00_extended",
}

R_ROOT = 2.8       # [m] Blade root radius
N_SKIP_PERIODS = 2  # How many periods to skip at the beginning of each file
F_FORCING = .67    # [Hz] Forcing frequency (= first edgewise natural freq.)

DT = .006 if SWEEP is Sweep.WIND_SPEED else 1/F_FORCING/200  # [s] Time step

PER_PERIOD = 200 if SWEEP is Sweep.WIND_SPEED else 1/(DT*F_FORCING)
N_SKIP = int(np.floor(N_SKIP_PERIODS * PER_PERIOD))  # Time steps to skip

FILE_PATTERN = re.compile(
    r"p(?P<pitch>[-+]?\d*\.?\d+)i(?P<inclination>[-+]?\d*\.?\d+)"
    r"a(?P<amplitude>[-+]?\d*\.?\d+)u(?P<speed>[-+]?\d*\.?\d+)\.1HY$",
    re.IGNORECASE
)

# Model of the U^1 / U^2 trend lines (wind speed sweep only)
TREND_FIT = TrendFit.THROUGH_ORIGIN

SHOW_PLOTS = True   # Open the figures in addition to saving them
SAVE_PLOTS = True   # Save the figures to output_root(SWEEP)


# =============================================================================
# Helpers
# =============================================================================
def output_root(sweep: Sweep) -> Path:
    pitch = "XX" if sweep is Sweep.PITCH else f"{BASE_PARAMS["pitch"]:02g}"
    incl = ("XX" if sweep is Sweep.INCLINATION
            else f"{BASE_PARAMS["inclination"]:02g}")
    ws = ("XX" if sweep is Sweep.WIND_SPEED
          else f"{BASE_PARAMS["wind_speed"]:02g}")
    masked_case = f"a{BASE_PARAMS["amplitude"]:02g}_p{pitch}_i{incl}_u{ws}"

    path = DATA_DIR.parent / "results" \
        / DATA_DIRS[sweep].relative_to(DATA_DIR) \
        / f"{sweep.key}_sweep" \
        / masked_case
    return path


def case_params(sweep: Sweep, value: float) -> dict[str, float]:
    params = dict(BASE_PARAMS)
    params[sweep.key] = value
    return params


def discover_sweep_values(sweep: Sweep) -> list[float]:
    """Values of the swept parameter of all files in the data folder whose
    other parameters match ``BASE_PARAMS``."""
    values = []
    for path in DATA_DIRS[sweep].glob("*.1HY"):
        m = FILE_PATTERN.search(path.name)
        if m is None:
            continue
        found = {"pitch": float(m["pitch"]),
                 "inclination": float(m["inclination"]),
                 "amplitude": float(m["amplitude"]),
                 "wind_speed": float(m["speed"])}
        fixed = all(np.isclose(found[k], v) for k, v in BASE_PARAMS.items()
                    if k != sweep.key)
        if fixed:
            values.append(found[sweep.key])
    return values


def sweep_values(sweep: Sweep, mode: SweepMode) -> np.ndarray:
    """Swept values in ascending order."""
    if mode is SweepMode.ALL:
        values = discover_sweep_values(sweep)
    else:
        values = SWEEP_VALUES[sweep]
    return np.unique(np.asarray(values, dtype=float))  # sorted ascending


def analyse_simulation(reader: HyReader, params: dict[str, float]
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cycle-averaged spanwise results of one simulation (complete forcing
    cycles only).

    Returns
    -------
    y : ndarray, shape (n_sections,)
    energy : ndarray, shape (n_sections,)
        Mean energy injected per cycle and unit span ``E(y)`` [J/m].
    f_in_phase : ndarray, shape (n_sections,)
        Amplitude of the component of ``F_par`` that is in phase with the
        motion velocity [N/m]: the ``cos(omega t)`` coefficient
        ``2/T * int F_par cos(omega t) dt`` averaged over the cycles. The
        velocity is ``phi(y) A omega cos(omega t)`` along the (signed)
        direction of motion, so a positive value means the force is in sync
        with the velocity and injects energy.
    """
    file = reader.retrieve_force_field(n_skip=N_SKIP, y_root=R_ROOT, **params)
    data = file.data
    omega = 2 * np.pi * F_FORCING
    vx = FIRST_EDGEWISE_MODE.velocity("x", data.y, data.t,
                                      params["amplitude"], omega)
    vz = FIRST_EDGEWISE_MODE.velocity("z", data.y, data.t,
                                      params["amplitude"], omega)
    cycles = cycle_energy_analysis(data.Fx, data.Fz, vx, vz, data.y, data.t,
                                   f_forcing=F_FORCING)

    f_par = MotionAlignedFrame(FIRST_EDGEWISE_MODE).transform(
        data.y, data.Fx, data.Fz)["fpar"]
    projection, _, _ = per_cycle_integral(f_par * np.cos(omega * data.t),
                                          data.t, period=1 / F_FORCING)
    f_in_phase = 2 * F_FORCING * projection.mean(axis=0)
    return data.y, cycles.energy.mean(axis=0), f_in_phase


def fit_power_trend(values: np.ndarray, data: np.ndarray, n: int,
                    mode: TrendFit) -> tuple[float, float]:
    """Least-squares fit of ``data ~ c * values**n (+ b)``; returns (c, b)."""
    x = values**n
    if mode is TrendFit.THROUGH_ORIGIN:
        return float(np.sum(data * x) / np.sum(x**2)), 0.0
    c, b = np.polyfit(x, data, 1)
    return float(c), float(b)


def add_power_trends(ax, values: np.ndarray, data: np.ndarray):
    """Add U^1 and U^2 trend lines (model: ``TREND_FIT``) for a wind speed
    sweep."""
    if SWEEP is not Sweep.WIND_SPEED:
        return
    u = np.linspace(values.min(), values.max(), 200)
    for n, style in ((1, "--"), (2, ":")):
        c, b = fit_power_trend(values, data, n, TREND_FIT)
        label = (f"$\\propto U^{n}$ (LSQ fit)"
                 if TREND_FIT is TrendFit.THROUGH_ORIGIN
                 else f"$c\\,U^{n} + b$ (LSQ fit)")
        ax.plot(u, c * u**n + b, style, color="0.35", lw=1.3, label=label)


# =============================================================================
# Plots
# =============================================================================
def plot_total_energy(values: np.ndarray, total: np.ndarray, sweep: Sweep):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.plot(values, total, "o-", label="Simulations")
    add_power_trends(ax, values, total)
    ax.set_xlabel(sweep.label)
    ax.set_ylabel("Mean energy injection per cycle [J/cycle]")
    ax.set_title("Energy injection integrated over cycle and span")
    ax.grid(alpha=0.3)
    if sweep is Sweep.WIND_SPEED:
        ax.legend()
    return fig


def plot_spanwise_energy(values: np.ndarray, y: np.ndarray,
                         energy: np.ndarray, sweep: Sweep):
    """``energy`` has shape (n_values, n_sections)."""
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    norm = Normalize(vmin=values.min(), vmax=values.max())
    cmap = colormaps["inferno"]
    ax.axhline(0, color="0.6", lw=0.8)
    for value, E in zip(values, energy):
        ax.plot(y, E, color=cmap(norm(value)), lw=1.4)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                 label=sweep.label)
    ax.set_xlabel("Spanwise position y [m]")
    ax.set_ylabel("Mean energy injection per cycle [J/m]")
    ax.set_title("Spanwise energy injection")
    ax.grid(alpha=0.3)
    return fig


def plot_in_phase_force(values: np.ndarray, f_in_phase: np.ndarray,
                        sweep: Sweep):
    """``f_in_phase`` has shape (n_values, n_sections)."""
    mean = f_in_phase.mean(axis=1)
    lo, hi = f_in_phase.min(axis=1), f_in_phase.max(axis=1)
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.errorbar(values, mean, yerr=[mean - lo, hi - mean], fmt="o",
                capsize=4, lw=1.2, label="Span mean (bars: span min/max)")
    add_power_trends(ax, values, mean)
    ax.set_xlabel(sweep.label)
    ax.set_ylabel(r"In-phase amplitude of $F_\parallel$ [N/m]")
    ax.set_title("Force along the motion in sync with the motion velocity")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig


# =============================================================================
# Main
# =============================================================================
def main():
    reader = HyReader(data_dir=DATA_DIRS[SWEEP])
    values = sweep_values(SWEEP, SWEEP_MODE)

    used, ys, energies, in_phase = [], [], [], []
    for value in values:
        try:
            y, E, f_ip = analyse_simulation(reader,
                                             case_params(SWEEP, value))
        except (FileNotFoundError, OSError):
            print(f"Skipping {SWEEP.key}={value:g}: no .1HY file found.")
            continue
        used.append(value)
        ys.append(y)
        energies.append(E)
        in_phase.append(f_ip)
    if not used:
        raise SystemExit("No simulations found.")

    values = np.asarray(used)
    y = ys[0]
    energies = np.vstack(energies)                   # (n_values, n_sections)
    in_phase = np.vstack(in_phase)                   # (n_values, n_sections)
    total = np.trapezoid(energies, y, axis=1)        # [J/cycle]

    for v, e in zip(values, total):
        print(f"{SWEEP.key} = {v:g}: {e:.4g} J/cycle")

    figs = {"energy_injection_total": plot_total_energy(values, total, SWEEP),
            "energy_injection_spanwise":
                plot_spanwise_energy(values, y, energies, SWEEP),
            "in_phase_force_parallel":
                plot_in_phase_force(values, in_phase, SWEEP)}

    if SAVE_PLOTS:
        out = output_root(SWEEP)
        out.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            fig.savefig(out / f"{name}.png", dpi=200)
            fig.savefig(out / f"{name}.svg")
        print(f"Figures saved to {out}")
    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
