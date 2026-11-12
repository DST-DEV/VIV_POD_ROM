"""Post-processing of saved POD results of VIV simulations.

The POD itself is not run here. For every results file in ``RESULT_FILES`` the
script loads the stored analysis (``viv_rom.io.results.export.load_result``)
and, for every entry of ``MODES``, writes three separate outputs into the
directory the results file was loaded from:

* ``correlation_<modes>``  spanwise correlation matrix (pcolormesh) of the
                           field reconstructed from these modes
* ``contour_<modes>``      time (x) vs. span (y) contour of that reconstruction
* ``animation_<modes>``    animation of the spanwise force distribution of the
                           reconstruction, together with the original data

The results files are processed in parallel (one process per file).

``MODES`` entries are 1-based POD mode numbers. An ``int`` is a single mode, a
tuple is a group of modes that are summed, e.g.::

    MODES = [1, 2, 3, 4, (1, 2), (3, 4)]

plots modes 1-4 individually plus the reconstructions from modes 1 & 2 and
modes 3 & 4 (-> files ``*_mode1``, ``*_mode2``, ..., ``*_mode1_2``,
``*_mode3_4``).

Quantity plotted
----------------
The force component(s) are those the stored POD was computed for:

* single component: that component [N/m].
* combined Fx/Fz field: the total force per station,
  ``|F| = sqrt(Fx**2 + Fz**2)``, computed from the reconstructed Fx and Fz.

Quantity plotted
----------------
``COMPONENT`` selects what is plotted. The POD is not recomputed, so it is
limited by what the stored POD contains:

* POD of a combined Fx/Fz field: ``"fx"`` / ``"fz"`` plot that part of the
  reconstruction, ``"combined"`` the total force per station,
  ``|F| = sqrt(Fx**2 + Fz**2)``. (The modes and the energy fractions are
  those of the combined POD in all three cases.)
* POD of a single component: only that component exists. ``"combined"``
  plots it as stored; asking for the other component raises an error for
  that file.

Mean
----
The POD acts on the fluctuation (temporal mean removed). With
``INCLUDE_MEAN = True`` the temporal mean is added back before plotting, so
the plots show physical forces and the original data is shown as measured.
With ``False`` only the fluctuation is plotted. Note: for the total force
|F| the mean matters -- without it a single mode would give |F| = |a(t)| times
a fixed shape, i.e. a trivial correlation matrix of all ones.

Animation length
----------------
``ANIMATION_N_PERIODS`` limits the animation to that many forcing periods
(``T = 1 / config.f_forcing``) of the time series; ``None`` animates the
whole series. Which end of the series is used is set by
``ANIMATION_PERIODS_FROM``.
"""
from __future__ import annotations

import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # files only; no windows pop up
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

from viv_rom.io.results.export import load_result

logger = logging.getLogger("pod_reconstruction_analysis")


# Define diverging colormap (only used if the plotted values change sign)
colors = [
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
    "blue_black_inferno", colors, N=256)

# =============================================================================
# USER CONFIGURATION
# =============================================================================
# Results files (as written by the POD run, readable by load_result).
# The plots of each file are saved next to it.

# BASE_RESULTS_DIR = Path(__file__).parent / "results" / "p85i50_a1p00_usweep" \
#     / "no_normalization_motion"
# SUFFIX = "pod/pod_results.npz"
# CASES = [
#     "a1.0_p85.00_i50.00_u8.00",
#     "a1.0_p85.00_i50.00_u9.00",
#     "a1.0_p85.00_i50.00_u10.00",
#     "a1.0_p85.00_i50.00_u11.00",
#     "a1.0_p85.00_i50.00_u12.00",
#     "a1.0_p85.00_i50.00_u13.00",
#     "a1.0_p85.00_i50.00_u14.00",
#     "a1.0_p85.00_i50.00_u15.00",
#     "a1.0_p85.00_i50.00_u16.00",
#     "a1.0_p85.00_i50.00_u17.00",
#     "a1.0_p85.00_i50.00_u18.00",
#     "a1.0_p85.00_i50.00_u19.00",
#     "a1.0_p85.00_i50.00_u20.00",
#     "a1.0_p85.00_i50.00_u21.00",
#     "a1.0_p85.00_i50.00_u22.00",

# ]

BASE_RESULTS_DIR = Path(__file__).parent / "results" / "a0p50_u18p00"
SUFFIX = "pod/no_norm/pod_results.npz"
CASES = [
    "a0.5_p100.00_i0.00_u18.00",
    "a0.5_p100.00_i10.00_u18.00",
    "a0.5_p100.00_i20.00_u18.00",
    "a0.5_p100.00_i30.00_u18.00",
    "a0.5_p100.00_i40.00_u18.00",
    "a0.5_p100.00_i50.00_u18.00",
    "a0.5_p100.00_i60.00_u18.00",
    "a0.5_p100.00_i80.00_u18.00",
    "a0.5_p102.22_i68.89_u18.00",
    "a0.5_p103.33_i6.67_u18.00",
    "a0.5_p105.00_i10.00_u18.00",
    "a0.5_p105.00_i25.00_u18.00",
    "a0.5_p105.00_i30.00_u18.00",
    "a0.5_p105.00_i35.00_u18.00",
    "a0.5_p105.00_i50.00_u18.00",
    "a0.5_p106.67_i66.67_u18.00",
    "a0.5_p107.78_i51.11_u18.00",
    "a0.5_p110.00_i0.00_u18.00",
    "a0.5_p110.00_i20.00_u18.00",
    "a0.5_p110.00_i40.00_u18.00",
    "a0.5_p110.00_i60.00_u18.00",
    "a0.5_p110.00_i80.00_u18.00",
    "a0.5_p70.00_i0.00_u18.00",
    "a0.5_p70.00_i20.00_u18.00",
    "a0.5_p70.00_i40.00_u18.00",
    "a0.5_p70.00_i60.00_u18.00",
    "a0.5_p70.00_i80.00_u18.00",
    "a0.5_p70.01_i70.81_u18.00",
    "a0.5_p73.33_i53.33_u18.00",
    "a0.5_p74.97_i9.92_u18.00",
    "a0.5_p75.00_i10.00_u18.00",
    "a0.5_p75.00_i30.00_u18.00",
    "a0.5_p75.00_i45.00_u18.00",
    "a0.5_p75.00_i50.00_u18.00",
    "a0.5_p76.67_i66.67_u18.00",
    "a0.5_p78.89_i53.33_u18.00",
    "a0.5_p80.00_i0.00_u18.00",
    "a0.5_p80.00_i10.00_u18.00",
    "a0.5_p80.00_i20.00_u18.00",
    "a0.5_p80.00_i30.00_u18.00",
    "a0.5_p80.00_i40.00_u18.00",
    "a0.5_p80.00_i45.00_u18.00",
    "a0.5_p80.00_i50.00_u18.00",
    "a0.5_p80.00_i60.00_u18.00",
    "a0.5_p80.00_i80.00_u18.00",
    "a0.5_p82.65_i68.81_u18.00",
    "a0.5_p83.33_i46.67_u18.00",
    "a0.5_p85.00_i10.00_u18.00",
    "a0.5_p85.00_i20.00_u18.00",
    "a0.5_p85.00_i30.00_u18.00",
    "a0.5_p85.00_i40.00_u18.00",
    "a0.5_p85.00_i50.00_u18.00",
    "a0.5_p85.56_i35.56_u18.00",
    "a0.5_p85.56_i43.71_u18.00",
    "a0.5_p85.93_i56.30_u18.00",
    "a0.5_p86.04_i14.37_u18.00",
    "a0.5_p86.67_i26.67_u18.00",
    "a0.5_p86.67_i6.67_u18.00",
    "a0.5_p87.78_i48.89_u18.00",
    "a0.5_p87.95_i66.43_u18.00",
    "a0.5_p89.38_i51.59_u18.00",
    "a0.5_p90.00_i0.00_u18.00",
    "a0.5_p90.00_i10.00_u18.00",
    "a0.5_p90.00_i20.00_u18.00",
    "a0.5_p90.00_i30.00_u18.00",
    "a0.5_p90.00_i31.11_u18.00",
    "a0.5_p90.00_i40.00_u18.00",
    "a0.5_p90.00_i50.00_u18.00",
    "a0.5_p90.00_i60.00_u18.00",
    "a0.5_p90.00_i80.00_u18.00",
    "a0.5_p90.36_i45.87_u18.00",
    "a0.5_p91.11_i13.33_u18.00",
    "a0.5_p93.33_i26.67_u18.00",
    "a0.5_p93.33_i46.67_u18.00",
    "a0.5_p93.33_i66.67_u18.00",
    "a0.5_p94.44_i35.56_u18.00",
    "a0.5_p94.44_i55.56_u18.00",
    "a0.5_p95.00_i10.00_u18.00",
    "a0.5_p95.00_i20.00_u18.00",
    "a0.5_p95.00_i30.00_u18.00",
    "a0.5_p95.00_i50.00_u18.00",
    "a0.5_p96.67_i13.33_u18.00",
    "a0.5_p98.52_i65.19_u18.00",
    "a0.5_p99.26_i56.30_u18.00",
]
RESULT_FILES = [BASE_RESULTS_DIR / case / SUFFIX for case in CASES]
N_WORKERS = None  # parallel processes; None: min(n files, cpu count), 1: serial

# Analysis
COMPONENT = "fx"  # "fx", "fz" or "combined" (-> total force |F|)
# 1-based mode numbers; int = single mode, tuple = modes summed together
MODES = [1, 2, 3, 4, (1, 2), (3, 4), (1, 2, 3, 4)]
INCLUDE_MEAN = True  # add the temporal mean back to the reconstructions

# Output
MAKE_CORRELATION = True
MAKE_CONTOUR = True
MAKE_ANIMATION = True
FIGURE_FORMATS = ("png",)  # e.g. ("png", "pdf", "svg")
DPI = 150

# Appearance
# CMAP_SIGNED = "RdBu_r"  # used if the plotted values change sign
CMAP_SIGNED = cmap_diverging  # used if the plotted values change sign
CMAP_UNSIGNED = "inferno"  # used if all plotted values have one sign
CMAP_CORRELATION = "RdBu_r"
CONTOUR_LEVELS = 50
# Contour colour limits taken from the original data, so all figures of one
# run are directly comparable. False: scale each figure to its own range.
COMMON_COLOR_SCALE = False

# Animation
ANIMATION_FORMAT = "gif"  # "gif" (needs Pillow) or "mp4" (needs ffmpeg)
ANIMATION_FPS = 20
ANIMATION_FRAME_STEP = 5  # use every n-th snapshot (increase to speed up)
ANIMATION_DPI = 70
ANIMATION_N_PERIODS = 1  # forcing periods to animate; None: whole series
ANIMATION_PERIODS_FROM = "end"  # "end" (settled state) or "start"


# =============================================================================
# Mode selection
# =============================================================================
def parse_mode_spec(spec, n_modes: int) -> tuple[tuple[int, ...], str, str]:
    """Interpret one ``MODES`` entry.

    Returns
    -------
    indices : tuple of int
        0-based mode indices.
    tag : str
        File-name tag, e.g. ``"mode3"`` or ``"mode1_2"``.
    title : str
        Human-readable label, e.g. ``"Mode 3"`` or ``"Modes 1 + 2"``.
    """
    numbers = (spec,) if isinstance(spec, (int, np.integer)) else tuple(spec)
    if not numbers:
        raise ValueError("Empty mode group in MODES.")
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"Duplicate mode in {spec!r}.")
    for k in numbers:
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= n_modes:
            raise ValueError(f"Mode {k!r} in {spec!r} is invalid; modes are "
                             f"numbered 1..{n_modes}.")
    numbers = tuple(int(k) for k in numbers)
    tag = "mode" + "_".join(map(str, numbers))
    title = (f"Mode {numbers[0]}" if len(numbers) == 1
             else "Modes " + " + ".join(map(str, numbers)))
    return tuple(k - 1 for k in numbers), tag, title


# =============================================================================
# Access to the loaded POD
# =============================================================================
class Analysis:
    """A loaded POD result plus access to the plotted quantity."""

    def __init__(self, loaded, include_mean: bool, component: str):
        result, config = loaded.result, loaded.config
        self.result, self.config = result, config
        self.include_mean = include_mean
        self.component = self._check_component(component, result.field_info)

        self.pod = result.pod
        self.field_info = result.field_info
        self.recon = result.reconstruct  # PhysicalReconstructor
        self._mean = self.recon.mean()  # (n_points, 1)

        self.t = np.asarray(result.t)
        self.y = np.asarray(result.y)

        raw = getattr(result, "field", None)
        if raw is None:  # export written without the raw field
            raw = self.recon(self.pod.n_modes)  # all modes = raw field
        self._raw = np.asarray(raw)

    @staticmethod
    def _check_component(component: str, info) -> str:
        component = str(component).lower()
        if component not in ("fx", "fz", "combined"):
            raise ValueError(f"COMPONENT must be 'fx', 'fz' or 'combined', "
                             f"got {component!r}.")
        if info.kind == "single":
            stored = str(info.component).lower()
            if component not in ("combined", stored):
                raise ValueError(
                    f"The stored POD only contains {info.component}; "
                    f"COMPONENT = {component!r} is not available.")
            return stored
        return component

    @property
    def n_modes(self) -> int:
        return self.pod.n_modes

    @property
    def forcing_period(self) -> float:
        """Forcing period [s]."""
        return 1.0 / float(self.config.f_forcing)

    def _quantity(self, points: np.ndarray) -> np.ndarray:
        """Field in snapshot-matrix layout -> plotted quantity (n_y, n_t)."""
        if self.field_info.kind == "combined":
            fx, fz = self.field_info.split(points)
            if self.component == "fx":
                return fx
            if self.component == "fz":
                return fz
            return np.hypot(fx, fz)
        return points

    @property
    def quantity_label(self) -> str:
        if self.component == "combined":
            return r"$|F| = \sqrt{F_x^2 + F_z^2}$ [N/m]"
        return rf"$F_{{{self.component[1]}}}$ [N/m]"

    def original(self) -> np.ndarray:
        """Original data, shape (n_y, n_t)."""
        pts = self._raw if self.include_mean else self._raw - self._mean
        return self._quantity(pts)

    def reconstruction(self, indices: tuple[int, ...]) -> np.ndarray:
        """Sum of the given (0-based) modes, shape (n_y, n_t)."""
        pts = sum(self.recon.mode(k) for k in indices)
        if self.include_mean:
            pts = pts + self._mean
        return self._quantity(pts)

    def energy_fraction(self, indices: tuple[int, ...]) -> float:
        return float(np.sum(self.pod.energy_frac[list(indices)]))

    def animation_frames(self) -> np.ndarray:
        """Snapshot indices of the animation (period window and step)."""
        n = len(self.t)
        first, last = 0, n
        if ANIMATION_N_PERIODS is not None:
            span = ANIMATION_N_PERIODS * self.forcing_period
            if ANIMATION_PERIODS_FROM == "end":
                first = int(np.searchsorted(self.t, self.t[-1] - span))
            elif ANIMATION_PERIODS_FROM == "start":
                last = int(np.searchsorted(self.t, self.t[0] + span,
                                           side="right"))
            else:
                raise ValueError("ANIMATION_PERIODS_FROM must be 'end' or "
                                 f"'start', got {ANIMATION_PERIODS_FROM!r}.")
        return np.arange(first, last, max(1, int(ANIMATION_FRAME_STEP)))


# =============================================================================
# Figures
# =============================================================================
def correlation_matrix(q: np.ndarray) -> np.ma.MaskedArray:
    """Spanwise correlation (over time) of the stations; shape (n_y, n_y).

    Stations without any variation have no defined correlation and are
    masked.
    """
    qc = q - q.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(qc**2, axis=1))
    valid = norm > 1e-12 * max(norm.max(), 1e-300)
    safe = np.where(valid, norm, 1.0)
    corr = (qc @ qc.T) / np.outer(safe, safe)
    corr = np.clip(corr, -1.0, 1.0)
    return np.ma.masked_where(~np.outer(valid, valid), corr)


def color_limits(reference: np.ndarray, own: np.ndarray, common: bool
                 ) -> tuple[float, float, bool]:
    """(vmin, vmax, signed) for the colour scale of a contour plot."""
    ref = reference if common else own
    lo, hi = float(np.min(ref)), float(np.max(ref))
    signed = lo < 0 < hi
    if signed:
        lim = max(abs(lo), abs(hi))
        lo, hi = -lim, lim
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi, signed


def save_figure(fig, folder: Path, name: str) -> list[Path]:
    paths = []
    for fmt in FIGURE_FORMATS:
        path = folder / f"{name}.{fmt}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def plot_correlation(an: Analysis, q: np.ndarray, title: str):
    y = an.y
    corr = correlation_matrix(q)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    mesh = ax.pcolormesh(y, y, corr, cmap=CMAP_CORRELATION, vmin=-1, vmax=1,
                         shading="nearest")
    ax.set_aspect("equal")
    ax.set_xlabel("Spanwise position $y$ [m]")
    ax.set_ylabel("Spanwise position $y$ [m]")
    ax.set_title(f"Spanwise correlation - {title}")
    fig.colorbar(mesh, ax=ax, label="Correlation coefficient [-]")
    return fig


def plot_contour(an: Analysis, q: np.ndarray, ref: np.ndarray, title: str):
    vmin, vmax, signed = color_limits(ref, q, COMMON_COLOR_SCALE)
    levels = np.linspace(vmin, vmax, CONTOUR_LEVELS)
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    cs = ax.contourf(an.t, an.y, q, levels=levels, extend="both",
                     cmap=CMAP_SIGNED if signed else CMAP_UNSIGNED)
    ax.set_xlabel("Time $t$ [s]")
    ax.set_ylabel("Spanwise position $y$ [m]")
    ax.set_title(f"Reconstruction - {title}")
    fig.colorbar(cs, ax=ax, label=an.quantity_label)
    return fig


def make_animation(an: Analysis, q: np.ndarray, orig: np.ndarray, title: str):
    frames = an.animation_frames()
    lo = min(orig.min(), q.min())
    hi = max(orig.max(), q.max())
    pad = 0.05 * (hi - lo if hi > lo else 1.0)

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.fill_between(an.y, orig.min(axis=1), orig.max(axis=1),
                    color="0.9", label="Original: min/max over time")
    (line_orig,) = ax.plot(an.y, orig[:, frames[0]], color="0.45", lw=1.5,
                           label="Original")
    (line_rec,) = ax.plot(an.y, q[:, frames[0]], color="C3", lw=2.0,
                          label=f"Reconstruction ({title})")
    ax.set_xlim(an.y[0], an.y[-1])
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Spanwise position $y$ [m]")
    ax.set_ylabel(an.quantity_label)
    ax.legend(loc="upper left", fontsize=8)
    label = ax.set_title("")

    def update(i):
        line_orig.set_ydata(orig[:, i])
        line_rec.set_ydata(q[:, i])
        label.set_text(f"{title}  |  t = {an.t[i]:.3f} s")
        return line_orig, line_rec, label

    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    return fig, anim


def save_animation(fig, anim, folder: Path, name: str) -> Path:
    fmt = ANIMATION_FORMAT.lower()
    if fmt == "mp4" and not animation.writers.is_available("ffmpeg"):
        logger.warning("ffmpeg not available - writing a gif instead.")
        fmt = "gif"
    if fmt == "mp4":
        writer = animation.FFMpegWriter(fps=ANIMATION_FPS)
    elif fmt == "gif":
        writer = animation.PillowWriter(fps=ANIMATION_FPS)
    else:
        raise ValueError(f"Unknown ANIMATION_FORMAT {ANIMATION_FORMAT!r}.")
    path = folder / f"{name}.{fmt}"
    anim.save(path, writer=writer, dpi=ANIMATION_DPI)
    plt.close(fig)
    return path


# =============================================================================
# Main
# =============================================================================
def process_file(path) -> str:
    """Create all plots for one results file; saved next to the file.

    Runs in a worker process, so it only takes and returns plain values.
    """
    path = Path(path)
    folder = path.parent
    output_dir = folder / "correlation"
    output_dir.mkdir(exist_ok=True)
    tag_log = f"[{path.parent.name}/{path.name}]"

    an = Analysis(load_result(path), INCLUDE_MEAN, COMPONENT)
    print(f"{tag_log} {len(an.y)} sections, {len(an.t)} snapshots, "
          f"{an.n_modes} modes, plotting {an.component} -> {folder}", flush=True)

    specs = [parse_mode_spec(s, an.n_modes) for s in MODES]
    orig = an.original()
    # keep results for different components apart in the same folder
    suffix = "" if an.component == "combined" else f"_{an.component}"

    for indices, tag, title in specs:
        q = an.reconstruction(indices)
        energy = 100 * an.energy_fraction(indices)
        full_title = f"{title} ({energy:.1f} % energy)"

        if MAKE_CORRELATION:
            save_figure(plot_correlation(an, q, full_title), output_dir,
                        f"correlation_{tag}{suffix}")
        if MAKE_CONTOUR:
            save_figure(plot_contour(an, q, orig, full_title), output_dir,
                        f"contour_{tag}{suffix}")
        if MAKE_ANIMATION:
            fig, anim = make_animation(an, q, orig, title)
            save_animation(fig, anim, output_dir, f"animation_{tag}{suffix}")
        print(f"{tag_log} {title}: {energy:.2f} % energy - done", flush=True)
    return f"{tag_log} finished"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = [Path(p) for p in RESULT_FILES]
    if not files:
        raise ValueError("RESULT_FILES is empty.")

    n_workers = N_WORKERS or min(len(files), os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, len(files)))
    logger.info("Processing %d results file(s) with %d worker(s)",
                len(files), n_workers)

    failures = []
    if n_workers == 1:  # serial: simpler tracebacks, easier to debug
        for path in files:
            try:
                logger.info(process_file(path))
            except Exception:
                logger.exception("Failed: %s", path)
                failures.append(path)
    else:
        ctx = multiprocessing.get_context("spawn")  # same on every OS
        with ProcessPoolExecutor(n_workers, mp_context=ctx) as pool:
            futures = {pool.submit(process_file, p): p for p in files}
            for future in as_completed(futures):
                path = futures[future]
                try:
                    logger.info(future.result())
                except Exception:
                    logger.exception("Failed: %s", path)
                    failures.append(path)

    if failures:
        logger.error("%d file(s) failed: %s", len(failures),
                     ", ".join(map(str, failures)))
    else:
        logger.info("Done.")


if __name__ == "__main__":
    main()
