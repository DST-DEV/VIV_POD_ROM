"""Spanwise analysis of the plateau of the unresolved motion shape.

``gpod_error_curves.py`` shows that ``|w_perp(r)| / |w|`` (``w``: work
weights, ``w_perp(r) = (I - P_r) w``) stalls at a plateau over a range of
ranks and only drops in the last few modes.

Everything lives in the normalised space in which the POD modes are
orthonormal; ``w`` is ``case.work_weights()``, i.e. the vector whose
projection is the one that enters the energy error (see the derivation of the
injection error). With a uniform normalisation (``dynamic_pressure``) ``w`` is
the motion shape times the trapezoid weights (half weights at the two end
stations).

With the coefficients ``c_k = <psi_k, w>`` of ``w`` along the modes,

    |w_perp(r)|^2 = sum_(k > r) c_k^2  (+ the part of w outside the basis),

so the plateau means: the modes ``r+1 .. n - few`` carry (almost) nothing of
``w``, and the last few carry the rest. The figures show

* ``curves_<analysis>``: ``|w_perp(r)|/|w|`` of all simulations next to the
  singular values ``sigma_k/sigma_1`` (are the modes that close the plateau
  at the noise floor?).
* ``spanwise_<analysis>_<value>``: ``w`` and ``w_perp(r)`` along the span for
  the ranks in ``RANKS`` (one panel per force component).
* ``heatmap_<analysis>_<value>``: ``w_perp,i(r)^2/|w|^2`` over the rank and
  the span (where the unresolved part sits while ``r`` grows).

The simulations, normalisation, frame, centering and weighting are taken from
the user configuration of ``gpod_error_curves.py`` (imported), so both
scripts analyse the same bases. The local POD is the SVD of the case-centred
normalised field (like ``compute_pod``); the global and leave-one-out bases
are refitted with :func:`viv_rom.gpod.core.fit_global_basis`.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# Same settings (sweep, normalisation, frame, centering, weighting) as the
# error curves
sys.path.insert(0, str(Path(__file__).parent))
import gpod_error_curves as gec  # noqa: E402

from viv_rom.gpod.core import fit_global_basis  # noqa: E402
from viv_rom.gpod.snapshots import load_snapshots  # noqa: E402
from viv_rom.loading import load_case  # noqa: E402

# =============================================================================
# User configuration
# =============================================================================
ANALYSES = ("local", "gpod", "loo")
# Sweep values with detailed figures (None: smallest, middle and largest)
CASES_TO_PLOT: list[int] | None = None
# Ranks of the spanwise plots; negative values count from the end of the
# basis (-1: n_modes - 1)
RANKS = (50, 100, 150, 170, 180, 190, -3, -2, -1)


FIG_SIZE = (10, 4.5)
DPI = 150


# =============================================================================
# Bases
# =============================================================================
@dataclass(frozen=True, eq=False)
class CaseBasis:
    """Basis one simulation is reconstructed with, and its fluctuation."""
    modes: np.ndarray        # (n_points, n_modes), orthonormal
    sigma: np.ndarray        # (n_modes,) singular values of these modes
    fluctuation: np.ndarray  # (n_points, n_t) projected onto the modes


def local_basis(case) -> CaseBasis:
    """Own single-simulation POD (case-centred, direct SVD)."""
    fluctuation = case.scaled - case.scaled.mean(axis=1, keepdims=True)
    modes, sigma, _ = np.linalg.svd(fluctuation, full_matrices=False)
    return CaseBasis(modes, sigma, fluctuation)


def global_basis(training, case, config) -> CaseBasis:
    """Basis fitted to ``training``, used for ``case``."""
    basis = fit_global_basis(training, config.centering, config.weighting,
                             config.n_modes_keep)
    return CaseBasis(basis.modes, basis.sigma, basis.fluctuation(case)[0])


def iter_bases(analysis: str, cases, config):
    """Yield ``(case, CaseBasis)`` for every simulation of an analysis."""
    if analysis == "local":
        for case in cases:
            yield case, local_basis(case)
    elif analysis == "gpod":
        basis = fit_global_basis(cases, config.centering, config.weighting,
                                 config.n_modes_keep)
        for case in cases:
            yield case, CaseBasis(basis.modes, basis.sigma,
                                  basis.fluctuation(case)[0])
    elif analysis == "loo":
        for i, case in enumerate(cases):
            others = [c for j, c in enumerate(cases) if j != i]
            yield case, global_basis(others, case, config)
    else:
        raise ValueError(f"Unknown analysis {analysis!r}.")


# =============================================================================
# Quantities of one simulation
# =============================================================================
@dataclass(frozen=True, eq=False)
class PlateauData:
    """Everything the figures and the report need for one simulation."""
    value: int
    y: np.ndarray            # (n_sections,)
    w: np.ndarray            # (n_points,) work weights
    w_perp: np.ndarray       # (n_points, n_modes + 1): w_perp(r), r = 0..n
    coefficients: np.ndarray  # (n_modes,) c_k = <psi_k, w>
    remaining: np.ndarray    # (n_modes + 1,) |w_perp(r)|^2 / |w|^2
    outside: float           # |part of w outside the basis|^2 / |w|^2
    sigma: np.ndarray        # (n_modes,)
    modes: np.ndarray        # (n_points, n_modes)

    @property
    def n_modes(self) -> int:
        return self.modes.shape[1]

    @property
    def norm_w(self) -> float:
        return float(np.linalg.norm(self.w))

    def rank(self, r: int) -> int:
        """Rank ``r``, negative values counted from the end, clipped."""
        r = self.n_modes + r if r < 0 else r
        return int(np.clip(r, 0, self.n_modes))


def plateau_data(case, basis: CaseBasis) -> PlateauData:
    w = np.asarray(case.work_weights(), dtype=float)
    squared_norm = float(w @ w)
    modes = basis.modes
    coefficients = modes.T @ w

    # |w_perp(r)|^2 from the reversed cumulative sum (no "total - captured"
    # cancellation) plus the part outside the basis
    squared = coefficients ** 2
    outside = max(squared_norm - float(squared.sum()), 0.0)
    if outside <= 1e-12 * squared_norm:
        outside = 0.0
    remaining = (np.append(np.cumsum(squared[::-1])[::-1], 0.0)
                 + outside) / squared_norm

    # w_perp(r) for every rank: w minus the first r terms of its expansion
    w_perp = np.hstack([w[:, None],
                        w[:, None] - np.cumsum(modes * coefficients, axis=1)])

    return PlateauData(
        value=case.value, y=np.asarray(case.y, dtype=float), w=w,
        w_perp=w_perp, coefficients=coefficients, remaining=remaining,
        outside=outside / squared_norm, sigma=np.asarray(basis.sigma),
        modes=modes)


# =============================================================================
# Layout of the points (components x stations)
# =============================================================================
def components(field_info, vector: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """``[(label, per-station part), ...]`` of a per-point vector."""
    if field_info.kind == "combined":
        first, second = field_info.split(vector)
        return [(field_info.labels[0], first), (field_info.labels[1], second)]
    label = field_info.labels[field_info.index]
    return [(label, vector)]


# =============================================================================
# Figures
# =============================================================================
def _component_axes(field_info, title: str, height: float = 1.0):
    n = 2 if field_info.kind == "combined" else 1
    fig, axes = plt.subplots(1, n, figsize=(FIG_SIZE[0], FIG_SIZE[1] * height),
                             squeeze=False, sharex=True)
    fig.suptitle(title)
    return fig, axes[0]


def plot_curves(all_data: list[PlateauData], analysis: str, label: str):
    fig, (ax_w, ax_s) = plt.subplots(1, 2, figsize=FIG_SIZE)
    cmap = plt.get_cmap("magma", len(all_data))
    for i, data in enumerate(all_data):
        ax_w.plot(100 * np.sqrt(data.remaining), color=cmap(i), lw=1,
                  label=f"{data.value}")
        sigma = data.sigma / data.sigma[0]
        ax_s.semilogy(np.arange(1, len(sigma) + 1), sigma, color=cmap(i),
                      lw=1)
        if analysis == "gpod":   # one basis for all simulations
            break
    for ax in (ax_w, ax_s):
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xlabel("Number of modes r" if ax is ax_w else "Mode k")
    ax_w.set_yscale("log")
    ax_w.set_ylabel(r"$\|w_\perp(r)\|/\|w\|$ [%]")
    ax_s.set_ylabel(r"$\sigma_k/\sigma_1$")
    ax_w.legend(title=label, fontsize=7, ncol=2)
    fig.suptitle(f"{analysis}: unresolved work weights and singular values")
    fig.tight_layout()
    return fig


def plot_spanwise(data: PlateauData, field_info, analysis: str):
    fig, axes = _component_axes(
        field_info, f"{analysis}, value {data.value}: "
        r"$w_\perp(r)/\|w\|$ along the span")
    ranks = sorted({data.rank(r) for r in RANKS})
    cmap = plt.get_cmap("magma", len(ranks) + 1)
    for ax, (label, w_part) in zip(axes, components(field_info, data.w)):
        ax.plot(data.y, w_part / data.norm_w, "k--", lw=1.2, label="w")
        ax.set_title(label)
    for i, r in enumerate(ranks):
        share = 100 * np.sqrt(data.remaining[r])
        parts = components(field_info, data.w_perp[:, r] / data.norm_w)
        for ax, (_, part) in zip(axes, parts):
            ax.plot(data.y, part, color=cmap(i), lw=1,
                    label=f"r = {r} ({share:.1f} %)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("y [m]")
    axes[0].set_ylabel(r"$w_\perp / \|w\|$")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    return fig


def plot_heatmap(data: PlateauData, field_info, analysis: str):
    fig, axes = _component_axes(
        field_info, f"{analysis}, value {data.value}: "
        r"$w_{\perp,i}(r)^2/\|w\|^2$")
    squared = data.w_perp ** 2 / data.norm_w ** 2
    positive = squared[squared > 0]
    vmax = positive.max() if positive.size else 1.0
    norm = LogNorm(vmin=vmax * 1e-6, vmax=vmax)
    ranks = np.arange(data.n_modes + 1)
    mesh = None
    for ax, (label, part) in zip(axes, components(field_info, squared)):
        mesh = ax.pcolormesh(ranks, data.y, np.maximum(part, vmax * 1e-6),
                             norm=norm, shading="nearest", cmap="magma")
        ax.set_title(label)
        ax.set_xlabel("Number of modes r")
    axes[0].set_ylabel("y [m]")
    fig.colorbar(mesh, ax=list(axes), shrink=0.9)
    return fig


# =============================================================================
# Run
# =============================================================================
def cases_to_plot(values: list[int]) -> set[int]:
    if CASES_TO_PLOT is not None:
        return set(CASES_TO_PLOT)
    values = sorted(values)
    return {values[0], values[len(values) // 2], values[-1]}


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    logging.info("Saved %s", path)


def run(config, output_dir: Path) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    cases, missing = load_snapshots(config, load_case)
    field_info = cases[0].field_info
    selected = cases_to_plot([c.value for c in cases])
    label = gec.SWEEP.label

    base = config.base
    text = ["Plateau of the unresolved work weights |w_perp(r)|/|w|",
            "=" * 54,
            f"Case: {config.case_label}, sweep: {config.parameter} = "
            f"{[c.value for c in cases]}",
            f"Field: {base.field}, frame: {base.frame_name}, normalisation: "
            f"{', '.join(map(str, base.normalization)) or 'none'}",
            f"Centering: {config.centering}, weighting: {config.weighting}",
            ""]
    if missing:
        text += [f"Missing values (no file): {list(missing)}", ""]

    for analysis in ANALYSES:
        logging.info("%s ...", analysis)
        all_data = []
        for case, basis in iter_bases(analysis, cases, config):
            data = plateau_data(case, basis)
            all_data.append(data)
            if case.value not in selected:
                continue
            tag = f"{analysis}_{case.value}"
            save(plot_spanwise(data, field_info, analysis),
                 output_dir / f"spanwise_{tag}.png")
            save(plot_heatmap(data, field_info, analysis),
                 output_dir / f"heatmap_{tag}.png")
        save(plot_curves(all_data, analysis, label),
             output_dir / f"curves_{analysis}.png")

    summary = "\n".join(text).rstrip() + "\n"
    print("\n" + summary)
    path = output_dir / "phi_perp_plateau_report.txt"
    path.write_text(summary, encoding="utf-8")
    logging.info("Saved %s", path)
    return summary


def main() -> None:
    import matplotlib
    matplotlib.use("Agg", force=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = gec.build_config()
    output_dir = gec.output_root(gec.SWEEP, config.base) / "phi_perp_plateau"
    run(config, output_dir)


if __name__ == "__main__":
    main()
