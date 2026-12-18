"""Convergence of the global POD basis as simulations are added.

Starts with a single simulation of a parameter sweep and adds, step by step,
the simulation that the current global basis reproduces worst, until the
whole pool is in the basis. After every step the force and energy-injection
errors of *all* simulations of the pool are evaluated, giving

* the number of modes the basis needs for the simulations it contains,
  against the two limits ``max_i r_i`` (the simulations share one subspace)
  and ``sum_i r_i`` (their subspaces are orthogonal), with ``r_i`` the modes
  of the POD of simulation ``i`` alone,
* the number of modes it needs for the whole pool, and
* the error of the simulations it has not seen yet.

The text summary and the figures are written to the results folder of the
sweep (``.../gpod_convergence``), together with an ``.npz`` export of the
result.

Edit the user configuration below, then run ``python gpod_convergence.py``.
"""
from enum import Enum
from pathlib import Path

import numpy as np

from viv_rom.gpod import GlobalPODConfig
from viv_rom.gpod.convergence import ConvergenceConfig
from viv_rom.gpod.discovery import discover_values
from viv_rom.pod.config import PODConfig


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
# NORMALIZER = ("dynamic_pressure", "work")
NORMALIZER = ("work",)
# NORMALIZER = ()
FRAME = "blade"

R_ROOT = 2.8       # [m] Blade root radius
F_FORCING = .67    # [Hz] Forcing frequency (= first edgewise natural freq.)
DT = 1/F_FORCING/200 if SWEEP is Sweep.WIND_SPEED else .006  # [s] Time step of the simulations
N_SKIP_PERIODS = 2  # How many periods to skip at the beginning of each file
BLADE_FILE = Path(__file__).parent / "data" / "IEA_10MW" \
    / "IEA-10-198-RWT.yaml"

PER_PERIOD = 1/(DT*F_FORCING)
N_SKIP = int(np.floor(N_SKIP_PERIODS * PER_PERIOD))  # Time steps to skip

# -----------------------------------------------------------------------------
# Convergence analysis
# -----------------------------------------------------------------------------
# How the global basis is fitted (see GlobalPODConfig)
CENTERING = "case"           # "case", "global" or "none"
WEIGHTING = "time_average"   # "time_average", "snapshots" or "unit_energy"
N_MODES_MAX = 150            # Modes of the basis that are analysed (None: all)

# Accepted reconstruction errors (0.01 = 99 %)
FORCE_TOLERANCE = 0.03
FORCE_METRICS = ("rms", "energy")  # relative rms error / energy not captured
ENERGY_TOLERANCE = 0.03
ENERGY_METRICS = ("rms", "total")  # spanwise rms / span-integrated

# First simulation of the basis: "middle", "first", "last", "most_demanding"
# (needs the most modes on its own) or "value" (then set START_VALUE)
START = "middle"
START_VALUE: int | None = None

# Criterion that selects the next simulation, e.g. "force/normalized/rms",
# "force/physical/energy" or "energy/total" (None: the first force criterion)
# SELECTION_CRITERION: str | None = "force/normalized/energy"
SELECTION_CRITERION: str | None = "force/normalized/energy" if NORMALIZER != () else "force/physical/energy"
# Modes of the basis at which the pool is compared for the selection
# (None: the modes the basis needs for the simulations it already contains)
N_MODES_SELECT: int | None = None

MAX_CASES: int | None = None   # Stop when the basis holds this many (None: all)
# Modes at which the error of the simulations not in the basis is reported
# (None: a quarter, half and all of the modes the final basis needs)
REPORT_RANKS: tuple[int, ...] | None = None
FILE_PATTERN = "piau"          # Naming of the .1HY files (see cfd_reader)


# =============================================================================
# Case naming and configs
# =============================================================================
def _fmt(value: float) -> str:
    """Format a parameter value for folder names (85 -> '85', 87.5 -> '87p5').
    """
    if float(value).is_integer():
        return f"{int(value):02d}"
    return f"{value:g}".replace(".", "p")


def case_params(sweep: Sweep, value: float) -> dict[str, float]:
    params = dict(BASE_PARAMS)
    params[sweep.key] = value
    return params


def fixed_params(sweep: Sweep) -> list:
    """Fixed parameter names, e.g. ('amplitude', 'inclination', 'wind_speed')
    for a pitch sweep."""
    return [param for param in BASE_PARAMS.keys() if param != sweep.key]


def fixed_tag(sweep: Sweep) -> str:
    """Tag of the fixed parameters, e.g. 'a01_i50_u12' for a pitch sweep."""
    parts = []
    for key, letter in (("amplitude", "a"), ("pitch", "p"),
                        ("inclination", "i"), ("wind_speed", "u")):
        if key != sweep.key:
            parts.append(f"{letter}{_fmt(BASE_PARAMS[key])}")
    return "_".join(parts)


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
        if isinstance(NORMALIZER, str):
            normalizer = (NORMALIZER,)
        else:
            normalizer = NORMALIZER
    else:
        normalizer = ()
    return PODConfig(
        data_dir=DATA_DIRS[sweep], file_pattern=FILE_PATTERN,
        n_skip=N_SKIP, y_root=R_ROOT, f_forcing=F_FORCING,
        blade_file=BLADE_FILE, frame=FRAME, field=POD_FIELD,
        normalization=normalizer,
        energy_tolerance=ENERGY_TOLERANCE, force_tolerance=FORCE_TOLERANCE,
        force_error_metrics=FORCE_METRICS, do_power_check=False,
        **BASE_PARAMS)


def sweep_values(sweep: Sweep, base: PODConfig) -> list[int]:
    """The simulations of the pool."""
    if SWEEP_MODE is SweepMode.VALUES:
        return [float(v) for v in SWEEP_VALUES[sweep]]
    values = discover_values(base, sweep.key)
    if not values:
        raise SystemExit(
            f"No simulation of the {sweep.key} sweep found in "
            f"{base.data_dir} for the fixed parameters "
            f"{{k: BASE_PARAMS[k] for k in fixed_params(sweep)}}.")
    return list(values)


def build_config(sweep: Sweep = SWEEP) -> ConvergenceConfig:
    base = base_config(sweep)
    pod = GlobalPODConfig(
        base=base, parameter=sweep.key, values=sweep_values(sweep, base),
        centering=CENTERING, weighting=WEIGHTING, compute_local=True,
        n_modes_keep=N_MODES_MAX, energy_comparison_metrics=ENERGY_METRICS)
    return ConvergenceConfig(
        pod=pod, selection=SELECTION_CRITERION, n_modes_select=N_MODES_SELECT,
        start=START, start_value=START_VALUE, n_modes_max=N_MODES_MAX,
        max_cases=MAX_CASES, report_ranks=REPORT_RANKS)


def main() -> None:
    import logging

    import matplotlib
    matplotlib.use("Agg", force=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from viv_rom.gpod.convergence_pipeline import run

    config = build_config()
    run(config, output_dir=output_root(SWEEP, config.pod.base)
        / "gpod_convergence"
        / ("no_norm" if NORMALIZER == ()
           else "norm_" + "_".join(NORMALIZER).replace(" ", "_"))
        / f"frame_{FRAME}" / f"{START}_p{int(100*(1-FORCE_TOLERANCE))}"
        # / "floor_p05"
        )


if __name__ == "__main__":
    main()
