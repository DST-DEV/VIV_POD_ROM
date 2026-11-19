from enum import Enum
from pathlib import Path
import re

import numpy as np

from viv_rom.domain.data import ForceFieldData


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
SWEEP = Sweep.WIND_SPEED
SWEEP_MODE = SweepMode.ALL

# Values of the swept parameter
SWEEP_VALUES: dict[Sweep, list[float]] = {
    Sweep.WIND_SPEED: list(range(8, 23)),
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

# Folder with the *.1HY files for each sweep
DATA_DIR = Path().cwd() / "data"
DATA_DIRS: dict[Sweep, Path] = {
    Sweep.WIND_SPEED: DATA_DIR / "p85i50_a1p00_usweep",
    Sweep.PITCH: DATA_DIR / "a0p50_u18p00",
    Sweep.INCLINATION: DATA_DIR / "a0p50_u18p00",
}

R_ROOT = 2.8       # [m] Blade root radius
N_SKIP_PERIODS = 4  # How many periods to skip at the beginning of each file
F_FORCING = .67    # [Hz] Forcing frequency (= first edgewise natural freq.)

DT = .006 if SWEEP is Sweep.WIND_SPEED else 1/F_FORCING/200  # [s] Time step of the simulations

PER_PERIOD = 200 if SWEEP is Sweep.WIND_SPEED else 1/(DT*F_FORCING)
N_SKIP = int(np.floor(N_SKIP_PERIODS * PER_PERIOD))  # Time steps to skip

FILE_PATTERN = re.compile(
    r"p(?P<pitch>[-+]?\d*\.?\d+)i(?P<inclination>[-+]?\d*\.?\d+)"
    r"a(?P<amplitude>[-+]?\d*\.?\d+)u(?P<speed>[-+]?\d*\.?\d+)\.1HY$",
    re.IGNORECASE
)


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

    path = Path(__file__).parent / "results" \
        / DATA_DIRS[sweep].relative_to(DATA_DIR) \
        / f"{sweep.key}_sweep" \
        / masked_case
    return path


def case_params(sweep: Sweep, value: float) -> dict[str, float]:
    params = dict(BASE_PARAMS)
    params[sweep.key] = value
    return params


def trim_to_whole_periods(data: ForceFieldData):
    t = np.asarray(data.t, dtype=float)
    T = 1/F_FORCING
    dts = np.diff(t)
    dt = float(np.median(dts))
    tol = 1e-6 * dt            # absorbs floating-point noise in t

    t_first = t[0]
    n_kept = int(np.floor((t[-1] + dt - t[0]) / T + 1e-6))
    t_end = t_first + n_kept * T
    i_start = int(np.searchsorted(t, t_first - tol, side="left"))
    i_stop = int(np.searchsorted(t, t_end - tol, side="left"))
    window = slice(i_start, i_stop)

    trimmed = ForceFieldData(t=data.t[window], y=data.y,
                             Fx=data.Fx[:, window], Fz=data.Fz[:, window])

    return trimmed
