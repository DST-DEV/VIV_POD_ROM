"""Plain-text summary of a global POD.

The summary is a list of independent sections; each one is a function from
the results to lines of text, so a section can be changed or added without
touching the others.
"""
from __future__ import annotations

from viv_rom.gpod.config import GlobalPODConfig
from viv_rom.gpod.results import GlobalPODResult, LeaveOneOutResult


def summary_text(result: GlobalPODResult, config: GlobalPODConfig,
                 loo: LeaveOneOutResult | None = None) -> str:
    """The summary printed by ``viv gpod`` and saved as ``gpod_summary.txt``.
    """
    metric = _energy_metric(result)
    lines = _basis_section(result, config)
    lines += _case_section(result, config, metric)
    if result.angles is not None:
        lines += _angle_section(result)
    if loo is not None:
        lines += _loo_section(loo, config, metric)
    return "\n".join(lines)


def _fmt_modes(n: int) -> str:
    return "-" if n < 0 else str(n)


def _energy_metric(result: GlobalPODResult) -> str | None:
    """The energy-error aggregator the tables report (the first one)."""
    for c in result.cases:
        if c.energy is not None:
            return next(iter(c.energy.n_required))
    return None


def _basis_section(result: GlobalPODResult, config: GlobalPODConfig
                   ) -> list[str]:
    b = result.basis
    names = ", ".join(result.normalization_names) or "none"
    lines = [
        f"--- Global POD summary ({config.parameter} sweep, frame = "
        f"'{config.base.frame_name}', field = '{config.base.field}', "
        f"normalization = {names}) ---",
        f"{len(result.cases)} simulations, {int(b.n_snapshots.sum())} "
        f"snapshots pooled; centering = {b.centering}, case weighting = "
        f"{b.weighting}, whole periods = {config.whole_periods}",
    ]
    if result.missing:
        lines.append(f"no data file for {list(result.missing)}")

    lines += ["", f"{'mode':>4} {'pooled energy %':>16} {'cum %':>8}"]
    for k in range(min(config.base.n_modes_show + 4, b.n_modes)):
        lines.append(f"{k + 1:4d} {100 * b.energy_frac[k]:16.2f} "
                     f"{100 * b.cum_energy[k]:8.2f}")
    lines.append(f"Modes for 99% of the pooled fluctuation energy: "
                 f"{result.n99 if result.n99 is not None else 'not reached'}")
    return lines


def _case_section(result: GlobalPODResult, config: GlobalPODConfig,
                  metric: str | None) -> list[str]:
    lines = ["", "--- Per simulation (errors relative to the fluctuation "
             "energy, normalised space) ---"]
    head = (f"{config.parameter[:10]:>10} {'snaps':>6} {'periods':>8} "
            f"{'err r=1':>9} {'err r=2':>9} {'err r=4':>9} "
            f"{'n99 glob':>9}")
    if result.has_local:
        head += f" {'n99 loc':>8}"
    if metric:
        head += f" {'E glob':>7}"
        if result.has_local:
            head += f" {'E loc':>6}"
    lines.append(head)
    err = result.relative_error
    n99, e_g = result.n99_cases, result.energy_modes_required(metric)
    n99_l = result.local_n99 if result.has_local else None
    e_l = result.local_energy_modes_required(metric) \
        if result.has_local else None

    def e(i, r):
        return f"{err[i, r - 1]:9.2e}" if err.shape[1] >= r else f"{'-':>9}"

    for i, c in enumerate(result.cases):
        row = (f"{c.value:10d} {c.pod.time_coeff.shape[1]:6d} "
               f"{c.n_periods:8.1f} {e(i, 1)} {e(i, 2)} {e(i, 4)} "
               f"{_fmt_modes(n99[i]):>9}")
        if n99_l is not None:
            row += f" {n99_l[i]:8d}"
        if metric:
            row += f" {_fmt_modes(e_g[i]):>7}"
            if e_l is not None:
                row += f" {_fmt_modes(e_l[i]):>6}"
        lines.append(row)
    if metric:
        lines.append(f"(E = modes for the energy-injection error "
                     f"({metric}) below {100 * config.base.energy_tolerance:g}"
                     " %; '-' = not reached)")
    return lines


def _angle_section(result: GlobalPODResult) -> list[str]:
    a = result.angles
    return ["", f"--- Principal angles of the leading {a.k}-D local "
            "subspaces [deg] ---",
            f"neighbouring simulations: largest angle "
            f"{a.neighbour.max():.1f}, mean of the first mode per pair "
            f"{a.neighbour[:, 0].mean():.1f}",
            f"local vs global: largest angle {a.to_global.max():.1f}, "
            f"mean of the first mode per simulation "
            f"{a.to_global[:, 0].mean():.1f}"]


def _loo_section(loo: LeaveOneOutResult, config: GlobalPODConfig,
                 metric: str | None) -> list[str]:
    le = loo.relative_error
    lines = ["", "--- Leave-one-out (basis fitted without the "
             "simulation) ---",
             f"{config.parameter[:10]:>10} {'err r=1':>9} {'err r=2':>9} "
             f"{'err r=4':>9} {'err r=8':>9}"]
    for i, v in enumerate(loo.values):
        cells = "".join(f"{le[i, r - 1]:9.2e}" if le.shape[1] >= r
                        else f"{'-':>9}" for r in (1, 2, 4, 8))
        lines.append(f"{v:10d} {cells}")
    if any(c.energy is not None for c in loo.cases):
        ne = loo.energy_modes_required(metric)
        lines.append("energy-injection modes: " + ", ".join(
            f"{v}: {_fmt_modes(n)}" for v, n in zip(loo.values, ne)))
    return lines
