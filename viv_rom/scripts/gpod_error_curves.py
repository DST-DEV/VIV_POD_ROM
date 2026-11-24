"""Reconstruction-error curves of the global POD basis.

Runs the global POD (``gpod``), the leave-one-out analysis (``loo``) and the
local PODs (``local``) of a parameter sweep and plots, for each error metric,
the reconstruction error versus the number of modes:

* normalized force field   (space the POD is computed in)
* physical force field     (N/m; only if a normalisation is applied)
* spanwise energy injection, aggregated by the rms over the span
* integrated (span-total) energy injection

Every figure has one line per simulation, a shaded band between the smallest
and largest error over the simulations and horizontal dashed lines at the
error thresholds. The x-axis extends to the number of modes at which the
slowest simulation reaches the strictest threshold, either for every plot
separately or, with ``X_AXIS = "shared"``, as the largest of the gpod, loo
and local plots of a metric (same limits, directly comparable).

Output (folder ``.../gpod_error_curves`` of the sweep):

* ``error_curves_<gpod|loo|local>_<metric>.png``   one figure per analysis
  and metric
* ``error_curves_modes_required.txt``        tables: modes needed per
  threshold (one row per threshold, one column per simulation, plus the
  minimum and maximum), also printed to the console
* ``error_curves_config.json``               all settings of the run (user
  configuration, simulations found, package configs), written before the
  analysis starts
* ``error_curves_script.py``                 copy of this script as it was run

``gpod``: every simulation projected onto the global basis (fitted to all
simulations). ``loo``: projected onto the basis fitted without it. ``local``:
reconstructed with the modes of its own single-simulation POD (the best
possible rank-r basis of that simulation, a lower bound for the other two).

"Modes needed" follows the package convention (``modes_within_tolerance``):
the smallest ``r`` with ``error(r) <= threshold``.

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
import shutil
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np

from viv_rom.gpod import GlobalPODConfig
from viv_rom.gpod.discovery import discover_values
from viv_rom.parameters import sweep_parameter
from viv_rom.pod.config import PODConfig
from viv_rom.pod.core import modes_within_tolerance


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
DATA_DIR = Path(__file__).parent.parent.parent / "data"
DATA_DIRS: dict[Sweep, Path] = {
    Sweep.WIND_SPEED: DATA_DIR / "p85i50_a1p00_usweep",
    Sweep.PITCH: DATA_DIR / "a0p50_u18p00",
    Sweep.INCLINATION: DATA_DIR / "a0p50_u18p00",
}

POD_FIELD = "combined"
NORMALIZER = ("dynamic_pressure",)
FRAME = "blade"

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

# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------
LOG_Y = True            # logarithmic error axis
Y_TOP_MAX_PERCENT = 200.0   # upper limit of the error axis (errors above are
#                             cut off, e.g. the huge energy errors of r = 0)
FIG_SIZE = (7.5, 4.8)
DPI = 150
# Limit of the x-axis (number of modes):
# "individual": every plot extends to the number of modes its own slowest
#               simulation needs for the strictest threshold
# "shared":     the plots of one metric (gpod, loo and local) all use the
#               largest of these limits, so they can be compared directly
X_AXIS = "shared"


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
        return [int(v) for v in SWEEP_VALUES[sweep]]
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

    ``curves(result)`` returns the error (fraction, not %) of every
    simulation after ``r = 0..n`` modes, shape ``(n_cases, n + 1)``.
    """
    key: str                     # used in file names
    title: str                   # figure title / table heading
    ylabel: str
    curves: Callable[[object], np.ndarray]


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
    return metrics


# =============================================================================
# Modes needed per threshold
# =============================================================================
def modes_needed(curves: np.ndarray, threshold: float) -> np.ndarray:
    """Per simulation: smallest ``r`` with ``error <= threshold`` (-1: never
    reached with the modes analysed)."""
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
    lines.append(f"{head[0]:>7} |" + "".join(f"{h:>{width}}"
                                              for h in head[1:])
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
                      metric: ErrorMetric, analysis_title: str,
                      parameter_label: str, x_max: int | None = None):
    """Error versus modes: one line per simulation, min-max band, thresholds.

    ``x_max``: upper limit of the x-axis (default: :func:`x_axis_limit`).
    Curves with fewer modes than ``x_max`` just end earlier.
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
    with np.errstate(all="ignore"):
        lo, hi = np.nanmin(pct, axis=0), np.nanmax(pct, axis=0)
    ax.fill_between(r, lo, hi, color="0.5", alpha=0.25, lw=0, zorder=1)
    for value, e in zip(values, pct):
        ax.plot(r, e, color=cmap(norm(value)), lw=1.2, zorder=2)

    for thr in thresholds:
        ax.axhline(100 * thr, color="0.2", ls="--", lw=0.9, zorder=3)
        ax.text(0.99, 100 * thr, f"{100 * thr:g} %", ha="right", va="bottom",
                fontsize=8, color="0.2", zorder=3,
                transform=ax.get_yaxis_transform())

    top_thr = 100 * thresholds[-1]
    finite_top = np.nanmax(pct) if np.isfinite(pct).any() else top_thr
    top = float(np.clip(finite_top * 1.15, 2 * top_thr, Y_TOP_MAX_PERCENT))
    if LOG_Y:
        ax.set_yscale("log")
        ax.set_ylim(100 * thresholds[0] / 2.5, top)
    else:
        ax.set_ylim(0, top)
    ax.set_xlim(0, x_max)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.5, zorder=0, which="both" if LOG_Y else "major")
    ax.set_xlabel("Number of global modes r")
    ax.set_ylabel(metric.ylabel)
    ax.set_title(f"{metric.title}\n{analysis_title}", fontsize=10)
    ax.legend(handles=[Patch(color="0.5", alpha=0.25, label="min-max range"),
                       Line2D([], [], color="0.2", ls="--", lw=0.9,
                              label="error thresholds")],
              loc="upper right", fontsize=8,
              bbox_to_anchor=(1.0, 1.0))
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                 label=parameter_label)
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
    "ERROR_THRESHOLDS", "FORCE_METRIC", "ENERGY_METRICS", "LOG_Y", "Y_TOP_MAX_PERCENT", "X_AXIS",
    "FIG_SIZE", "DPI")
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
def run(config: GlobalPODConfig, output_dir: Path, *, loader=None,
        run_loo: bool | None = None, thresholds=None) -> str:
    """Run gpod (+ loo), write the figures and the tables; returns the text.

    ``run_loo`` and ``thresholds`` default to ``RUN_LOO`` and
    ``ERROR_THRESHOLDS``.
    """
    import matplotlib.pyplot as plt

    from viv_rom.gpod.analysis import (analyse_snapshots,
                                       leave_one_out_snapshots)
    from viv_rom.gpod.snapshots import load_snapshots
    from viv_rom.loading import load_case

    run_loo = RUN_LOO if run_loo is None else run_loo
    thresholds = sorted(float(t) for t in (
        ERROR_THRESHOLDS if thresholds is None else thresholds))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_settings(config, output_dir)
    label = sweep_parameter(config.parameter).label

    cases, missing = load_snapshots(config, loader or load_case)
    logging.info("Global POD ...")
    result = analyse_snapshots(cases, config, missing=missing)
    analyses = [("gpod", "Global POD (in-sample)", result)]
    if run_loo:
        logging.info("Leave-one-out analysis ...")
        loo = leave_one_out_snapshots(cases, config, with_energy=True)
        analyses.append(("loo", "Leave-one-out", loo))
    del cases
    if RUN_LOCAL:
        if result.has_local:
            analyses.append(("local", "Local POD (own basis of each "
                             "simulation)", LocalErrors(result)))
        else:
            logging.warning("RUN_LOCAL is set but the result has no local "
                            "PODs (config.compute_local is off): skipped.")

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
            f"{', '.join(ENERGY_METRICS)}",
            "Thresholds: " + ", ".join(f"{100 * t:g} %" for t in thresholds),
            ""]
    if missing:
        text += [f"Missing values (no file): {list(missing)}", ""]

    if X_AXIS not in ("individual", "shared"):
        raise ValueError(f"X_AXIS must be 'individual' or 'shared', got "
                         f"{X_AXIS!r}.")
    for metric in build_metrics(result):
        all_curves = [metric.curves(res) for _, _, res in analyses]
        limits = [x_axis_limit(c, thresholds, f"{title} / {metric.title}")
                  for c, (_, title, _) in zip(all_curves, analyses)]
        if X_AXIS == "shared":
            limits = [max(limits)] * len(limits)
        for (key, title, res), curves, x_max in zip(analyses, all_curves,
                                                    limits):
            fig = plot_error_curves(curves, res.values, thresholds, metric,
                                    title, label, x_max)
            fig_name = f"error_curves_{key}_{metric.key}"
            fig.savefig(output_dir / (fig_name + ".png"), dpi=DPI)
            fig.savefig(output_dir / (fig_name + ".svg"))
            plt.close(fig)
            logging.info("Saved %s", output_dir / fig_name)
            text += modes_table(f"{title}: {metric.title}", res.values,
                                curves, thresholds, label) + ["", ""]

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
