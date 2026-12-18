"""Combined POD + spectral post-processing for a parameter sweep.

Supported sweeps: wind speed, pitch angle, inclination angle. The swept
parameter is varied over SWEEP_VALUES, all other parameters are fixed at
the values in BASE_PARAMS.

Results are written to
    ./results/<parameter>_sweep/<fixed_parameters>/{pod,spectral}/
where <fixed_parameters> is e.g. a01_i50_u12 for a pitch sweep.

Each analysis result is cached per sweep value (pod/cache, spectral/cache)
together with a fingerprint of the settings that produced it. A cached
result is only reused if the fingerprint still matches; otherwise the
analysis is recomputed. Missing / outdated cases are computed in parallel.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

# Avoid BLAS thread oversubscription when several worker processes run
# numpy-heavy POD/SVD code at the same time. Must be set before numpy import.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from intersect import intersection  # noqa: E402

import viv_rom  # noqa: E402
from viv_rom.pod.config import PODConfig  # noqa: E402
from viv_rom.pod.pipeline import analyse as pod_analyse  # noqa: E402
from viv_rom.pod.power import PowerCheck  # noqa: E402
from viv_rom.spectral.config import SpectralConfig  # noqa: E402
from viv_rom.spectral.pipeline import analyse as spectral_analyse  # noqa: E402
from viv_rom.spectral.forcing_response import ForcingResponse  # noqa: E402
from viv_rom.spectral.shedding import SheddingFrequencies  # noqa: E402
from viv_rom.signal_utils import (dominant_frequency,  # noqa: E402
                                  fit_harmonics)
from viv_rom.domain.blade import BladeGeometry  # noqa: E402
from viv_rom.domain.inflow import InflowConvention  # noqa: E402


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


class AbcissaType(Enum):
    SPAN_POS = "spanwise position (root y-coordinate) [m]"
    RED_VEL = "reduced velocity [-]"
    CHORD = "chord length [m]"


class CharacteristicLength(Enum):
    CHORD = "chord length"
    PROJECTED_CHORD = "Chord projected with pitch and twist angle"


class SheddingPlotMode(Enum):
    MEAN_RATIO = "mean f_vs/f_n"
    MEAN_REL_DIFF = "mean abs(f_vs-f_n)/f_n"
    POT_LOCK_IN = "Potential lock in region"


# =============================================================================
# User configuration
# =============================================================================
SWEEP = Sweep.PITCH
SWEEP_MODE = SweepMode.VALUES

# Values of the swept parameter
SWEEP_VALUES: dict[Sweep, list[float]] = {
    Sweep.WIND_SPEED: list(range(8, 23)),
    Sweep.PITCH: [70, 80, 90, 100, 110],
    # Sweep.PITCH: [75, 80, 85, 90, 95, 100, 105],
    Sweep.PITCH: [70.0, 75.0, 77.5, 80.0, 82.5, 85.0, 87.5, 90.0, 92.5,
                  95.0, 97.5, 100.0, 102.5, 105.0, 110.0],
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
DATA_DIR = Path(__file__).parent / "data"
DATA_DIRS: dict[Sweep, Path] = {
    Sweep.WIND_SPEED: DATA_DIR / "p85i50_a1p00_usweep",
    # Sweep.PITCH: DATA_DIR / "a0p50_u18p00_extended",
    Sweep.PITCH: DATA_DIR / "a1p00_u18p00",
    Sweep.INCLINATION: DATA_DIR / "a0p50_u18p00_extended",
}

POD_FIELD = "combined"
NORMALIZER = ()
# NORMALIZER = "work"
SPEC_FIELD = "both"
FRAME = "motion"

R_ROOT = 2.8       # [m] Blade root radius
F_FORCING = .67    # [Hz] Forcing frequency (= first edgewise natural freq.)
N_HARMONICS = 2    # Harmonics of f_forcing counted as periodic content
DT = 1/F_FORCING/200 if SWEEP is Sweep.WIND_SPEED else .006  # [s] Time step of the simulations
N_SKIP_PERIODS = 6  # How many periods to skip at the beginning of each file
BLADE_FILE = Path(__file__).parent / "data" / "IEA_10MW" \
    / "IEA-10-198-RWT.yaml"

PER_PERIOD = 1/(DT*F_FORCING)
N_SKIP = int(np.floor(N_SKIP_PERIODS * PER_PERIOD))  # Time steps to skip

NORMALIZE_WIND_SPEED = False   # divide forces / energies by U^2
UNWRAP_PHASE = False
ABSCISSA_COORD = AbcissaType.SPAN_POS
RED_VEL_AXIS_MAX = 50
CHAR_LENGTH = CharacteristicLength.PROJECTED_CHORD
SHEDDING_PLOT_MODE = SheddingPlotMode.MEAN_REL_DIFF
CMAP = "inferno"

# Execution
FORCE_RECOMPUTE = False   # ignore the cache and recompute everything
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)   # 1 = run serially

# Diverging colormap for the sectional energy mesh
_div_colors = ["#05bdfa", "#055be4", "#0c17bd", "#200677", "#000000",
               "#7f0000", "#d94801", "#fca50a", "#fafda1"]
cmap_diverging = mpl.colors.LinearSegmentedColormap.from_list(
    "blue_black_inferno", _div_colors, N=256)

FILE_PATTERN = re.compile(
    r"p(?P<pitch>[-+]?\d*\.?\d+)i(?P<inclination>[-+]?\d*\.?\d+)"
    r"a(?P<amplitude>[-+]?\d*\.?\d+)u(?P<speed>[-+]?\d*\.?\d+)\.1HY$",
    re.IGNORECASE
)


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


def make_configs(sweep: Sweep, values: list[float]):
    pod_cfgs, spec_cfgs = {}, {}
    for v in values:
        p = case_params(sweep, v)
        common = dict(amplitude=p["amplitude"], pitch=p["pitch"],
                      inclination=p["inclination"],
                      wind_speed=p["wind_speed"], data_dir=DATA_DIRS[sweep])
        pod_cfgs[v] = PODConfig(**common, field=POD_FIELD,
                                frame=FRAME,
                                normalization=NORMALIZER, n_skip=N_SKIP)
        spec_cfgs[v] = SpectralConfig(**common, field=SPEC_FIELD,
                                      frame=FRAME, unwrap_phase=UNWRAP_PHASE,
                                      n_skip=N_SKIP)
    return pod_cfgs, spec_cfgs


# =============================================================================
# Caching with settings fingerprint
# =============================================================================
def _config_dict(config: Any) -> dict:
    if dataclasses.is_dataclass(config):
        return dataclasses.asdict(config)
    if hasattr(config, "__dict__"):
        return dict(vars(config))
    return {"repr": repr(config)}


_code_hash_cache: str | None = None


def code_hash() -> str:
    """Hash of all viv_rom source files: changes if the algorithms change."""
    global _code_hash_cache
    if _code_hash_cache is None:
        h = hashlib.sha256()
        for f in sorted(Path(viv_rom.__file__).parent.rglob("*.py")):
            h.update(str(f.name).encode())
            h.update(f.read_bytes())
        _code_hash_cache = h.hexdigest()
    return _code_hash_cache


def case_file_prefix(config: Any) -> str:
    """Filename prefix of the simulation files belonging to a case."""
    return (f"p{float(config.pitch):.2f}i{float(config.inclination):.2f}"
            f"a{float(config.amplitude):.2f}u{float(config.wind_speed):.2f}")


def data_signature(config: Any) -> list:
    """Name, size and mtime of the *.1HY files belonging to this case only.

    Files are matched by the naming convention
    p<pitch>i<inclination>a<amplitude>u<wind_speed> (each formatted with
    ``.2g``)..
    """
    prefix = case_file_prefix(config)
    files = sorted(f for f in Path(config.data_dir).glob(f"{prefix}.1HY"))
    if not files:
        raise FileNotFoundError(
            f"No *.1HY files matching '{prefix}' in {config.data_dir}")
    return [(f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in files]


def fingerprint(kind: str, config: Any) -> str:
    payload = {"kind": kind, "config": _config_dict(config),
               "code": code_hash(), "data": data_signature(config)}
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def cache_path(root: Path, kind: str, value: float) -> Path:
    return root / kind / "cache" / f"{kind}_{_fmt(value)}.pkl"


def load_cached(path: Path, fp: str):
    """Return the cached result if it exists and was made with the same
    settings, otherwise None."""
    if FORCE_RECOMPUTE or not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            entry = pickle.load(f)
        if entry.get("fingerprint") == fp:
            return entry["result"]
    except Exception as exc:  # corrupt file or changed class definitions
        print(f"  cache {path.name} unreadable ({exc!r}), recomputing")
    return None


def save_cached(path: Path, fp: str, config: Any, result: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"fingerprint": fp, "config": config, "result": result}, f)
    tmp.replace(path)


# =============================================================================
# Computation (parallel over cases and analysis types)
# =============================================================================
def _run_analysis(kind: str, config: Any):
    """Top-level so it can be pickled for worker processes."""
    return pod_analyse(config) if kind == "pod" else spectral_analyse(config)


def compute_all(root: Path, pod_cfgs: Mapping, spec_cfgs: Mapping):
    """Return (pod_results, spectral_results), each {value: result}."""
    configs = {"pod": pod_cfgs, "spectral": spec_cfgs}
    results: dict[str, dict] = {"pod": {}, "spectral": {}}
    pending = []   # (kind, value, config, fingerprint, path)

    for kind, cfgs in configs.items():
        for v, cfg in cfgs.items():
            fp = fingerprint(kind, cfg)
            path = cache_path(root, kind, v)
            res = load_cached(path, fp)
            if res is not None:
                results[kind][v] = res
            else:
                pending.append((kind, v, cfg, fp, path))

    n_total = len(pod_cfgs) + len(spec_cfgs)
    print(f"{n_total - len(pending)}/{n_total} analyses loaded from cache, "
          f"{len(pending)} to compute")

    def _store(kind, v, cfg, fp, path, res):
        results[kind][v] = res
        save_cached(path, fp, cfg, res)

    if len(pending) > 1 and N_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            futures = {pool.submit(_run_analysis, k, c): (k, v, c, fp, p)
                       for k, v, c, fp, p in pending}
            for n, fut in enumerate(as_completed(futures), 1):
                k, v, c, fp, p = futures[fut]
                _store(k, v, c, fp, p, fut.result())
                print(f"  [{n}/{len(pending)}] {k} {_fmt(v)} done")
    else:
        for n, (k, v, c, fp, p) in enumerate(pending, 1):
            _store(k, v, c, fp, p, _run_analysis(k, c))
            print(f"  [{n}/{len(pending)}] {k} {_fmt(v)} done")

    # Keep the sweep ordering
    pod_res = {v: results["pod"][v] for v in pod_cfgs}
    spec_res = {v: results["spectral"][v] for v in spec_cfgs}
    return pod_res, spec_res


# =============================================================================
# Plot context (abscissa handling)
# =============================================================================
@dataclasses.dataclass
class PlotContext:
    sweep: Sweep
    values: list[float]
    span_mask: np.ndarray            # boolean mask over all span stations
    abscissa: list[np.ndarray]       # one array per sweep value
    char_lengths: list[np.ndarray] | None
    span_pos: np.ndarray

    def wind_speed(self, value: float) -> float:
        return case_params(self.sweep, value)["wind_speed"]

    def norm_factor(self, value: float) -> float:
        return self.wind_speed(value) ** 2 if NORMALIZE_WIND_SPEED else 1.0

    @property
    def norm(self):
        return mpl.colors.Normalize(vmin=min(self.values),
                                    vmax=max(self.values))

    def mesh_xy(self):
        X = np.asarray(self.abscissa)
        Y = np.tile(np.asarray(self.values, dtype=float)[:, None],
                    (1, X.shape[1]))
        return X, Y


def build_context(sweep: Sweep, values: list[float],
                  y: np.ndarray) -> PlotContext:
    span_mask = y >= R_ROOT
    span_pos = y[span_mask]
    n = len(values)
    char_lengths = None

    if ABSCISSA_COORD is AbcissaType.SPAN_POS:
        abscissa = [span_pos] * n
    else:
        blade = BladeGeometry.from_windio(BLADE_FILE)
        chord = blade.chord_at(span_pos)
        if ABSCISSA_COORD is AbcissaType.CHORD:
            abscissa = [chord] * n
        elif ABSCISSA_COORD is AbcissaType.RED_VEL:
            inflow = InflowConvention()
            twist = blade.twist_at(span_pos)
            abscissa, char_lengths = [], []
            for v in values:
                p = case_params(sweep, v)
                if CHAR_LENGTH is CharacteristicLength.CHORD:
                    length = chord
                elif CHAR_LENGTH is CharacteristicLength.PROJECTED_CHORD:
                    aoa = inflow.angle_of_attack(pitch_deg=p["pitch"],
                                                 twist_rad=twist)
                    length = chord * np.sin(aoa)
                else:
                    raise ValueError(f"Invalid characteristic length "
                                     f"{CHAR_LENGTH}")
                char_lengths.append(length)
                abscissa.append(p["wind_speed"] / (F_FORCING * length))
        else:
            raise ValueError(f"Invalid abscissa {ABSCISSA_COORD}")

    return PlotContext(sweep, values, span_mask, abscissa, char_lengths,
                       span_pos)


def _colorbar(fig, ax, ctx: PlotContext):
    sm = mpl.cm.ScalarMappable(norm=ctx.norm, cmap=mpl.colormaps[CMAP])
    sm.set_array([])
    return fig.colorbar(sm, ax=ax, pad=0.02, label=ctx.sweep.label)


def _set_red_vel_xlim(ax):
    if ABSCISSA_COORD is AbcissaType.RED_VEL:
        ax.set_xlim([0, RED_VEL_AXIS_MAX])


def save_fig(fig: Figure, folder: Path, name: str):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / (name + ".png"), dpi=150)
    fig.savefig(folder / (name + ".svg"))


# =============================================================================
# POD plots
# =============================================================================
def plot_temporal_coefficients_overlayed(pod_res: Mapping, ctx: PlotContext,
                                         f_forcing: float, n_show: int = 4,
                                         n_harmonics: int = 6) -> Figure:
    """Temporal coefficients and spectra of the leading modes."""
    fig, axes = plt.subplots(n_show, 2, figsize=(11, 2.4 * n_show),
                             squeeze=False)
    cmap = mpl.colormaps[CMAP]

    for k in range(n_show):
        f_dom = np.nan
        for v, res in pod_res.items():
            color = cmap(ctx.norm(v))
            a_k = res.pod.time_coeff[k, :]
            a_n = a_k / np.max(a_k)
            f_dom, freqs, amp = dominant_frequency(a_n, res.dt)
            axes[k, 0].plot(res.force_file.data.t, a_n, c=color)
            axes[k, 1].plot(freqs, amp, c=color)

        axes[k, 0].set_ylabel(f"a_{k+1}(t)")
        axes[k, 0].set_title(f"Mode {k+1} normalized time coefficient "
                             f"({100*res.pod.energy_frac[k]:.1f}% energy, "
                             f"last case)")
        axes[k, 0].grid(alpha=.8, zorder=0)

        axes[k, 1].axvline(f_forcing, color="r", ls="--", lw=1,
                           label="Forcing frequency")
        for i in range(2, n_harmonics + 1):
            axes[k, 1].axvline(f_forcing * i, color="r", ls="--", lw=1)
        axes[k, 1].axvline(f_dom, color="g", ls=":", lw=1.5,
                           label="Dominant peak (last case)")
        axes[k, 1].set_xlim(0, max(n_harmonics * f_forcing, 2 * f_dom, 1e-6))
        axes[k, 1].set_title(f"Spectrum (peak = {f_dom:.3f} Hz, "
                             f"{f_dom / f_forcing:.2f} x forcing)")
        axes[k, 1].grid(alpha=.8, zorder=0)
        _colorbar(fig, axes[k, 1], ctx)

    axes[-1, 0].set_xlabel("Time [s]")
    axes[-1, 1].set_xlabel("Frequency [Hz]")
    fig.tight_layout()
    return fig


def plot_sectional_energy_overlayed(ctx: PlotContext,
                                    power: Mapping[float, PowerCheck],
                                    normalize: bool = True) -> Figure:
    fig, ax = plt.subplots(figsize=(6, 4))
    cmap = mpl.colormaps[CMAP]
    for i, (v, pwr) in enumerate(power.items()):
        factor = ctx.norm_factor(v) if normalize else 1.0
        ax.plot(ctx.abscissa[i], pwr.sectional_energy[ctx.span_mask] / factor,
                c=cmap(ctx.norm(v)), label=_fmt(v), zorder=1)
    ax.set_xlabel(ABSCISSA_COORD.value)
    _set_red_vel_xlim(ax)
    ylabel = "Sectional energy injection [J/m"
    ylabel = ylabel + " / (m/s)^2]" if NORMALIZE_WIND_SPEED else ylabel + "]"
    ax.set_ylabel(ylabel)
    ax.set_title("Sectional aerodynamic energy injection")
    ax.grid(alpha=.8, zorder=0)
    ax.legend(title=ctx.sweep.label, fontsize=8, loc="upper left",
              bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return fig


def plot_sectional_energy_pcolormesh(ctx: PlotContext,
                                     power: Mapping[float, PowerCheck],
                                     sheddings: Mapping[float, SheddingFrequencies],
                                     normalize: bool = True) -> Figure:
    Z = np.asarray([pwr.sectional_energy[ctx.span_mask]
                    / (ctx.norm_factor(v) if normalize else 1.0)
                    for v, pwr in power.items()])
    X, Y = ctx.mesh_xy()

    # Expected lock-in position estimate
    span_lock_1, span_lock_2 = lock_in_intersection(sheddings, ctx)

    fig, ax = plt.subplots(figsize=(7, 4))
    pcm = ax.pcolormesh(X, Y, Z, shading="auto", cmap=cmap_diverging,
                        norm=mpl.colors.TwoSlopeNorm(vcenter=0))

    values = list(sheddings.keys())
    ax.plot(span_lock_1, values, ls="--", lw=1, c="g")
    ax.plot(span_lock_2, values, ls="--", lw=1, c="g")

    _set_red_vel_xlim(ax)
    cbar_label = "Sectional energy injection [J/m"
    cbar_label = cbar_label + " / (m/s)^2]" if NORMALIZE_WIND_SPEED \
        else cbar_label + "]"
    fig.colorbar(pcm, ax=ax).set_label(cbar_label)
    ax.set_xlabel(ABSCISSA_COORD.value)
    ax.set_ylabel(ctx.sweep.label)
    ax.set_title("Sectional aerodynamic energy injection")
    fig.tight_layout()
    return fig


def physical_components(res) -> np.ndarray:
    """Physical (not normalised) force field of a POD result, split into its
    force components: shape (n_components, n_stations, n_t)."""
    info = res.field_info
    if info.kind == "combined":
        return np.stack(info.split(res.field))
    return np.asarray(res.field)[None]


def force_fluctuation(res) -> np.ndarray:
    """RMS over time of the force fluctuation (time mean removed) at every
    station [N/m], both force components combined: shape (n_stations,)."""
    comps = physical_components(res)
    fluct = comps - comps.mean(axis=-1, keepdims=True)
    return np.sqrt(np.mean(fluct ** 2, axis=-1).sum(axis=0))


def nonperiodic_share(res, f_forcing: float, n_harmonics: int) -> np.ndarray:
    """Share of the force variance that is not periodic at the first
    ``n_harmonics`` multiples of ``f_forcing``: shape (n_stations,).

    ``1 - R^2`` of the joint least-squares harmonic fit (see
    :func:`viv_rom.signal_utils.fit_harmonics`), with the variances of the
    force components added up before dividing. ``nan`` where the force does
    not vary at all.
    """
    comps = physical_components(res)
    n_comp, n_st, n_t = comps.shape
    flat = comps.reshape(-1, n_t)
    _, _, explained = fit_harmonics(signals=flat, t=res.t, f=f_forcing,
                                    n_harmonics=n_harmonics)
    total = np.sum((flat - flat.mean(axis=1, keepdims=True)) ** 2, axis=1)
    resid = ((1.0 - explained) * total).reshape(n_comp, n_st).sum(axis=0)
    total = total.reshape(n_comp, n_st).sum(axis=0)
    return np.divide(resid, total, out=np.full_like(resid, np.nan),
                     where=total > 0)


def plot_force_fluctuation(ctx: PlotContext,
                           fluctuation: Mapping[float, np.ndarray],
                           normalize: bool = True) -> Figure:
    """RMS of the force fluctuation along the span, one line per case."""
    fig, ax = plt.subplots(figsize=(6, 4))
    cmap = mpl.colormaps[CMAP]
    for i, (v, fluct) in enumerate(fluctuation.items()):
        factor = ctx.norm_factor(v) if normalize else 1.0
        ax.plot(ctx.abscissa[i], fluct[ctx.span_mask] / factor,
                c=cmap(ctx.norm(v)), zorder=1)
    ax.set_xlabel(ABSCISSA_COORD.value)
    _set_red_vel_xlim(ax)
    unit = "N/m" if not NORMALIZE_WIND_SPEED else "N/m / (m/s)^2"
    ax.set_ylabel(f"RMS force fluctuation [{unit}]")
    ax.set_title("Fluctuation of the physical force field")
    ax.grid(alpha=.8, zorder=0)
    _colorbar(fig, ax, ctx)
    fig.tight_layout()
    return fig


def plot_nonperiodic_share(ctx: PlotContext,
                           share: Mapping[float, np.ndarray],
                           title: str) -> Figure:
    """Non-periodic share of the force variance along the span, one line per
    case; periodic = the first ``n_harmonics`` multiples of f_forcing."""
    fig, ax = plt.subplots(figsize=(6, 4))
    cmap = mpl.colormaps[CMAP]
    for i, (v, s) in enumerate(share.items()):
        ax.plot(ctx.abscissa[i], s[ctx.span_mask], c=cmap(ctx.norm(v)),
                zorder=1)
    ax.set_xlabel(ABSCISSA_COORD.value)
    _set_red_vel_xlim(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Non-periodic share of the variance [-]")
    ax.set_title(f"Non-periodic variance share ({title})")
    ax.grid(alpha=.8, zorder=0)
    _colorbar(fig, ax, ctx)
    fig.tight_layout()
    return fig


def plot_force_fluctuation_pcolormesh(ctx: PlotContext,
                                      fluctuation: Mapping[float, np.ndarray],
                                      normalize: bool = True,
                                      normalize_max: bool = True) -> Figure:
    """RMS of the force fluctuation, sweep value against span."""
    Z = np.asarray([fluct[ctx.span_mask]
                    / (ctx.norm_factor(v) if normalize else 1.0)
                    / (np.nanmax(np.abs(fluct[ctx.span_mask]))
                       if normalize_max else 1.0)
                    for v, fluct in fluctuation.items()])
    X, Y = ctx.mesh_xy()
    fig, ax = plt.subplots(figsize=(7, 4))
    pcm = ax.pcolormesh(X, Y, Z, shading="auto", cmap=CMAP)
    if normalize_max:
        unit = "normalized"
    else:
        unit = "N/m" if not NORMALIZE_WIND_SPEED else "N/m / (m/s)^2"
    fig.colorbar(pcm, ax=ax).set_label(f"RMS force fluctuation [{unit}]")
    _set_red_vel_xlim(ax)
    ax.set_xlabel(ABSCISSA_COORD.value)
    ax.set_ylabel(ctx.sweep.label)
    ax.set_title("Fluctuation of the physical force field")
    fig.tight_layout()
    return fig


def plot_nonperiodic_share_pcolormesh(ctx: PlotContext,
                                      share: Mapping[float, np.ndarray],
                                      title: str) -> Figure:
    """Non-periodic variance share, sweep value against span."""
    Z = np.asarray([s[ctx.span_mask] for s in share.values()])
    X, Y = ctx.mesh_xy()
    fig, ax = plt.subplots(figsize=(7, 4))
    pcm = ax.pcolormesh(X, Y, Z, shading="auto", cmap=CMAP, vmin=0, vmax=1)
    fig.colorbar(pcm, ax=ax).set_label("Non-periodic share of the variance "
                                       "[-]")
    _set_red_vel_xlim(ax)
    ax.set_xlabel(ABSCISSA_COORD.value)
    ax.set_ylabel(ctx.sweep.label)
    ax.set_title(f"Non-periodic variance share ({title})")
    fig.tight_layout()
    return fig


# =============================================================================
# Spectral plots
# =============================================================================
def plot_forcing_response(responses: Mapping[float, ForcingResponse],
                          ctx: PlotContext, comp: str,
                          harmonic: int = 1) -> Figure:
    cmap = mpl.colormaps[CMAP]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5),
                                   constrained_layout=True)

    for i, (v, response) in enumerate(responses.items()):
        h = int(np.flatnonzero(response.harmonics == harmonic)[0])
        color = cmap(ctx.norm(v))
        amplitude = response.amplitude[comp][:, h]
        if NORMALIZE_WIND_SPEED:
            amplitude = amplitude / ctx.wind_speed(v) ** 2
        ax1.plot(ctx.abscissa[i], amplitude[ctx.span_mask], color=color, lw=2)
        ax2.plot(ctx.abscissa[i],
                 response.phase_deg(comp)[:, h][ctx.span_mask], ".-", ms=3,
                 color=color)

    first = next(iter(responses.values()))
    h = int(np.flatnonzero(first.harmonics == harmonic)[0])
    f_h = first.frequencies[h]

    ax1.set_xlabel(ABSCISSA_COORD.value)
    unit = "N/m" if not NORMALIZE_WIND_SPEED else "N/m * (m/s)^-2"
    ax1.set_ylabel(f"Amplitude [{unit}]")
    ax1.set_title(f"Amplitude at {harmonic} × f_forcing ({f_h:.3g} Hz)")
    _set_red_vel_xlim(ax1)
    ax1.grid(alpha=0.8)

    if not UNWRAP_PHASE:
        for level in (-180, -90, 0, 90, 180):
            ax2.axhline(level, color="gray", lw=0.8,
                        ls="-" if level == 0 else ":")
        ax2.set_yticks([-180, -90, 0, 90, 180])
        ax2.set_ylim(-190, 190)
    else:
        phases = [r.phase_deg(comp)[:, h] for r in responses.values()]
        y_max, y_min = np.nanmax(phases), np.nanmin(phases)
        y_min_360 = np.floor(y_min / 360) * 360
        y_max_360 = np.ceil(y_max / 360) * 360
        y_min_90 = np.floor(y_min / 90) * 90
        y_max_90 = np.ceil(y_max / 90) * 90
        ax2.set_yticks(np.arange(y_min_360, y_max_360 + 1, 360))
        ax2.set_yticks(np.arange(y_min_90, y_max_90 + 1, 90), minor=True)
        ax2.set_ylim(y_min_90, y_max_90)

    _set_red_vel_xlim(ax2)
    ax2.set_xlabel(ABSCISSA_COORD.value)
    ax2.set_ylabel("Phase lead vs. displacement [deg]")
    ax2.set_title("Phase (+90° = in phase with velocity)")
    ax2.grid(alpha=0.8, which="both")

    _colorbar(fig, [ax1, ax2], ctx)
    fig.suptitle(f"Force response for {comp}")
    return fig


def plot_shedding_frequency(sheddings: Mapping[float, SheddingFrequencies],
                            ctx: PlotContext,
                            f_max_factor: float = 3.0) -> Figure:
    first = next(iter(sheddings.values()))
    f_n = first.f_forcing
    cmap = mpl.colormaps[CMAP]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (v, shedding) in enumerate(sheddings.items()):
        lock_lo, lock_hi = shedding.lock_in_frequencies
        color = cmap(ctx.norm(v))
        ax.fill_between(ctx.abscissa[i], shedding.f_low, shedding.f_high,
                        color=color, alpha=0.35, lw=0)
        ax.plot(ctx.abscissa[i], shedding.f_low, color=color, lw=1.2,
                label=f"St = {shedding.strouhal[0]:g}" if i == 0 else "")
        ax.plot(ctx.abscissa[i], shedding.f_high, color=color, lw=1.2,
                ls="--",
                label=f"St = {shedding.strouhal[1]:g}" if i == 0 else "")

    ax.axhspan(lock_lo, lock_hi, color="C1", alpha=0.25, lw=0,
               label=f"lock-in range ({shedding.lock_in_band[0]:g}-"
               f"{shedding.lock_in_band[1]:g} $f_n$)", zorder=1)
    ax.axhline(f_n, color="k", ls="--", lw=1.2,
               label=f"natural / forcing frequency ({f_n:.3g} Hz)", zorder=2)

    _set_red_vel_xlim(ax)
    ax.set_ylim(0, f_max_factor * f_n)
    ax.set_xlabel(ABSCISSA_COORD.value)
    ax.set_ylabel("frequency [Hz]")
    ax.set_title("Estimated vortex-shedding frequency")
    ax.secondary_yaxis("right", functions=(lambda f: f / f_n,
                                           lambda r: r * f_n)
                       ).set_ylabel("$f / f_n$")
    ax.legend(fontsize=7, loc="upper left")
    _colorbar(fig, ax, ctx)
    fig.tight_layout()
    return fig


def lock_in_intersection(sheddings: Mapping[float, SheddingFrequencies],
                         ctx: PlotContext):
    values = list(sheddings.keys())
    f_n = sheddings[values[0]].f_forcing
    mean_f = np.asarray([np.mean([s.f_low, s.f_high], axis=0)
                         for s in sheddings.values()])
    X, _ = ctx.mesh_xy()
    Z = np.abs(mean_f - f_n) / f_n

    # Span position of lock-in at f_n (5 %) and at the harmonic (100 %)
    span_lock_1, span_lock_2 = [], []
    for i in range(len(values)):
        inter_1 = intersection(X[i, :], Z[i, :], X[i, :],
                               np.full_like(X[i, :], 0.05))
        span_lock_1.append(inter_1[0][-1] if len(inter_1[0]) else np.nan)
        inter_2 = intersection(X[i, :], Z[i, :], X[i, :],
                               np.full_like(X[i, :], 1.0))
        span_lock_2.append(inter_2[0][-1] if len(inter_2[0]) else np.nan)

    return span_lock_1, span_lock_2


def plot_shedding_frequency_mesh(
        sheddings: Mapping[float, SheddingFrequencies],
        ctx: PlotContext, f_max_factor: float = 3.0) -> Figure:
    X, Y = ctx.mesh_xy()
    values = list(sheddings.keys())
    span_lock_1, span_lock_2 = [], []

    if SHEDDING_PLOT_MODE is SheddingPlotMode.MEAN_RATIO:
        Z = np.asarray([np.mean([s.ratio_low, s.ratio_high], axis=0)
                        for s in sheddings.values()])
        Z = np.clip(Z, None, f_max_factor)
    elif SHEDDING_PLOT_MODE is SheddingPlotMode.MEAN_REL_DIFF:
        f_n = sheddings[values[0]].f_forcing
        mean_f = np.asarray([np.mean([s.f_low, s.f_high], axis=0)
                             for s in sheddings.values()])
        Z = np.clip(np.abs(mean_f - f_n) / f_n, None, f_max_factor)

        # Span position of lock-in at f_n (5 %) and at the harmonic (100 %)
        # for i in range(len(values)):
        #     inter_1 = intersection(X[i, :], Z[i, :], X[i, :],
        #                            np.full_like(X[i, :], 0.05))
        #     span_lock_1.append(inter_1[0][-1] if len(inter_1[0]) else np.nan)
        #     inter_2 = intersection(X[i, :], Z[i, :], X[i, :],
        #                            np.full_like(X[i, :], 1.0))
        #     span_lock_2.append(inter_2[0][-1] if len(inter_2[0]) else np.nan)

        span_lock_1, span_lock_2 = lock_in_intersection(sheddings, ctx)
    elif SHEDDING_PLOT_MODE is SheddingPlotMode.POT_LOCK_IN:
        Z = np.zeros(X.shape)
        for i, s in enumerate(sheddings.values()):
            Z[i, s.possible_lock_in] = 1
    else:
        raise ValueError(f"Invalid plot mode {SHEDDING_PLOT_MODE}")

    fig, ax = plt.subplots(figsize=(7, 4))
    fcm = ax.pcolormesh(X, Y, Z, shading="auto", cmap=CMAP)

    if SHEDDING_PLOT_MODE is SheddingPlotMode.MEAN_REL_DIFF:
        cmap_inv = mpl.colormaps[CMAP + "_r"]
        norm = mpl.colors.Normalize(vmin=np.nanmin(Z), vmax=np.nanmax(Z))
        ax.plot(span_lock_1, values, ls="--", lw=1, c=cmap_inv(norm(0.0)))
        ax.plot(span_lock_2, values, ls="--", lw=1, c=cmap_inv(norm(1.0)))

    _set_red_vel_xlim(ax)
    fig.colorbar(fcm, ax=ax).set_label(SHEDDING_PLOT_MODE.value)
    ax.set_xlabel(ABSCISSA_COORD.value)
    ax.set_ylabel(ctx.sweep.label)
    ax.set_title("Lock-in region estimate")
    fig.tight_layout()
    return fig


def plot_char_length(ctx: PlotContext) -> Figure:
    """Chord / characteristic length over the span (all sweep values)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = mpl.colormaps[CMAP]
    if ABSCISSA_COORD is AbcissaType.CHORD:
        ax.plot(ctx.span_pos, ctx.abscissa[0])
        ax.set_ylabel("chord [m]")
    else:
        for v, length in zip(ctx.values, ctx.char_lengths):
            ax.plot(ctx.span_pos, length, color=cmap(ctx.norm(v)))
        ax.set_ylabel(CHAR_LENGTH.value + " [m]")
        _colorbar(fig, ax, ctx)
    ax.set_xlabel(AbcissaType.SPAN_POS.value)
    ax.set_title("Spanwise characteristic length")
    ax.grid(alpha=0.8)
    return fig


def plot_red_vel_span(ctx: PlotContext) -> Figure:
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = mpl.colormaps[CMAP]
    for v, red_vel in zip(ctx.values, ctx.abscissa):
        ax.plot(ctx.span_pos, red_vel, color=cmap(ctx.norm(v)))
    ax.set_ylabel(AbcissaType.RED_VEL.value)
    ax.set_xlabel(AbcissaType.SPAN_POS.value)
    ax.set_title("Spanwise reduced velocity distribution")
    ax.grid(alpha=0.8)
    _colorbar(fig, ax, ctx)
    return fig


# =============================================================================
# Main
# =============================================================================
def main():
    sweep = SWEEP

    if SWEEP_MODE is SweepMode.VALUES:
        values = sorted(SWEEP_VALUES[sweep])
    elif SWEEP_MODE is SweepMode.ALL:
        # Collect all cases
        cases = []
        for file in sorted(DATA_DIRS[sweep].iterdir()):
            match = FILE_PATTERN.match(file.name)
            if match:
                cases.append({"pitch": float(match.group("pitch")),
                              "inclination": float(match.group("inclination")),
                              "amplitude": float(match.group("amplitude")),
                              "wind_speed": float(match.group("speed"))})

        values = sorted([c[sweep.key] for c in cases
                         if all(c[param] == BASE_PARAMS[param]
                                for param in fixed_params(sweep))])

        if not values:
            raise OSError("No matching cases found.")
    else:
        raise ValueError("Invalid sweep mode")

    root = output_root(sweep)
    pod_dir, spec_dir = root / "pod", root / "spectral"
    pod_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)
    print(f"{sweep.key} sweep {values}\nresults in {root}")

    pod_cfgs, spec_cfgs = make_configs(sweep, values)
    pod_res, spec_res = compute_all(root, pod_cfgs, spec_cfgs)

    ctx = build_context(sweep, values, pod_res[values[0]].y)
    suffix = ABSCISSA_COORD.name.lower()

    # Spectral
    force_responses = {v: r.forcing_response for v, r in spec_res.items()}
    name = "force_response_" + suffix \
        + ("_unwrapped" if UNWRAP_PHASE else "_wrapped")
    save_fig(plot_forcing_response(force_responses, ctx, comp="fpar"),
             spec_dir, name)

    sheddings = {v: r.shedding for v, r in spec_res.items()}
    save_fig(plot_shedding_frequency(sheddings, ctx),
             spec_dir, "shedding_frequency_" + suffix)
    save_fig(plot_shedding_frequency_mesh(sheddings, ctx),
             spec_dir, "shedding_frequency_mesh_" + suffix)

    if ABSCISSA_COORD in (AbcissaType.CHORD, AbcissaType.RED_VEL):
        save_fig(plot_char_length(ctx), spec_dir,
                 "characteristic_length_vs_span")
    if ABSCISSA_COORD is AbcissaType.RED_VEL:
        save_fig(plot_red_vel_span(ctx), spec_dir, "red_vel_vs_span")

    # POD
    fig = plot_temporal_coefficients_overlayed(
        pod_res, ctx, f_forcing=pod_cfgs[values[0]].f_forcing)
    save_fig(fig, pod_dir, "temporal_coefficients")

    power = {v: pod_res[v].power for v in values}
    save_fig(plot_sectional_energy_overlayed(ctx, power),
             pod_dir, "power_sectional_" + suffix)
    save_fig(plot_sectional_energy_pcolormesh(ctx, power,
                                              sheddings=sheddings),
             pod_dir, "power_sectional_mesh_" + suffix)

    f_forcing = pod_cfgs[values[0]].f_forcing
    fluctuation = {v: force_fluctuation(pod_res[v]) for v in values}
    save_fig(plot_force_fluctuation(ctx, fluctuation),
             pod_dir, "force_fluctuation_" + suffix)
    save_fig(plot_force_fluctuation_pcolormesh(ctx, fluctuation),
             pod_dir, "force_fluctuation_mesh_" + suffix)

    for n_h, tag, title in (
        (1, "f_forcing", "$f_{forcing}$ only"),
        (N_HARMONICS, "harmonics",
         f"first {N_HARMONICS} harmonics of $f_{{forcing}}$")):
        share = {v: nonperiodic_share(pod_res[v], f_forcing, n_h)
                 for v in values}
        save_fig(plot_nonperiodic_share(ctx, share, title),
                 pod_dir, f"nonperiodic_share_{tag}_" + suffix)
        save_fig(plot_nonperiodic_share_pcolormesh(ctx, share, title),
                 pod_dir, f"nonperiodic_share_{tag}_mesh_" + suffix)

    # Plot non-periodic share of harmonics 2 - N_HARMONICS
    share2nh = {v: 1 - nonperiodic_share(pod_res[v], f_forcing, 1)
                + nonperiodic_share(pod_res[v], f_forcing, N_HARMONICS)
                for v in values}
    save_fig(plot_nonperiodic_share_pcolormesh(
        ctx, share2nh, f"Harmonics 2 - {N_HARMONICS} of $f_{{forcing}}$"),
        pod_dir, f"nonperiodic_share_2_{N_HARMONICS}_mesh_" + suffix)

    print("done")


if __name__ == "__main__":  # required for multiprocessing on Windows/macOS
    main()
    sys.exit(0)
