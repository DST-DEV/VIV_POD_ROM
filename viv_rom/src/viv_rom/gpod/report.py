"""Plain-text summary of a global POD.

The summary is a list of independent sections; each one is a function from
the results to lines of text, so a section can be changed or added without
touching the others.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from viv_rom.gpod.comparison import (ModeCountCriterion, force_metric_label,
                                     mode_count_criteria, ownership_summary,
                                     space_label)
from viv_rom.gpod.config import GlobalPODConfig
from viv_rom.gpod.results import GlobalPODResult, LeaveOneOutResult

#: Numbers of modes the error tables are evaluated at.
_ERROR_RANKS = (1, 2, 4)
_LOO_ERROR_RANKS = (1, 2, 4, 8)


def summary_text(result: GlobalPODResult, config: GlobalPODConfig,
                 loo: LeaveOneOutResult | None = None) -> str:
    """The summary printed by ``viv gpod`` and saved as ``gpod_summary.txt``.
    """
    lines = _basis_section(result, config)
    lines += _case_section(result, config)
    lines += _mode_count_section(
        mode_count_criteria(result, loo, config.energy_comparison_metrics),
        result, config)
    lines += _ownership_section(result, config)
    if result.angles is not None:
        lines += _angle_section(result)
    if loo is not None:
        lines += _loo_section(loo, config)
    return "\n".join(lines)


def _fmt_modes(n: int | None) -> str:
    return "-" if n is None or n < 0 else str(n)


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


def _error_table(lead_head: str, lead_cells: Sequence[str], projections,
                 ranks: Sequence[int]) -> list[str]:
    """Force error of every simulation after ``ranks`` modes, one block of
    columns per error space."""
    spaces = projections.error_spaces
    errors = {s: projections.force_error(s) for s in spaces}
    width = 10 * len(ranks)
    lines = []
    if len(spaces) > 1:
        lines.append(" " * len(lead_head) + "".join(
            f"{space_label(s):>{width}}" for s in spaces))
    lines.append(lead_head + "".join(
        f"{'r=' + str(r):>10}" for _ in spaces for r in ranks))
    for i, lead in enumerate(lead_cells):
        lines.append(lead + "".join(
            f"{errors[s][i, r]:10.2e}" if errors[s].shape[1] > r
            else f"{'-':>10}" for s in spaces for r in ranks))
    return lines


def _case_section(result: GlobalPODResult, config: GlobalPODConfig
                  ) -> list[str]:
    lines = ["", "--- Per simulation: "
             f"{force_metric_label(result.error_metric)} of the force "
             "fluctuation with r global modes ---"]
    head = f"{config.parameter[:10]:>10} {'snaps':>6} {'periods':>8}"
    cells = [f"{c.value:10g} {c.pod.time_coeff.shape[1]:6d} "
             f"{c.n_periods:8.1f}" for c in result.cases]
    return lines + _error_table(head, cells, result, _ERROR_RANKS)


def _mode_count_section(criteria: Sequence[ModeCountCriterion],
                        result: GlobalPODResult, config: GlobalPODConfig
                        ) -> list[str]:
    """Modes each simulation needs with the global basis and with its own
    POD, one column per criterion."""
    if not criteria:
        return []
    has_local = any(c.local is not None for c in criteria)
    has_loo = any(c.leave_one_out is not None for c in criteria)
    what = "global basis" + (" / local POD" if has_local else "") \
        + (" / leave-one-out" if has_loo else "")
    lines = ["", f"--- Modes required: {what} ('-' = not reached) ---"]

    ids, count = [], {"force": 0, "energy": 0}
    for c in criteria:
        count[c.quantity] += 1
        ids.append(f"{c.quantity[0].upper()}{count[c.quantity]}")
        lines.append(f"  {ids[-1]:<3} {c.title}" + (
            "  (no leave-one-out analysis)"
            if has_loo and c.leave_one_out is None else ""))

    def cell(c: ModeCountCriterion, pick) -> str:
        parts = [pick(c.global_basis)]
        if has_local:
            parts.append(pick(c.local))
        if c.leave_one_out is not None:
            parts.append(pick(c.leave_one_out))
        return " / ".join(_fmt_modes(p) for p in parts)

    def row(label: str, pick) -> str:
        return f"{label:>10}" + "".join(f"{cell(c, pick):>{width}}"
                                        for c in criteria)

    n_digits = len(str(result.n_modes))
    width = (n_digits + 3) * (1 + has_local + has_loo) + 1
    lines.append(f"{config.parameter[:10]:>10}" + "".join(
        f"{i:>{width}}" for i in ids))
    for i, value in enumerate(result.values):
        lines.append(row(f"{value:g}",
                         lambda a, i=i: None if a is None else a[i]))
    lines.append(row("all cases", _all_cases))
    if has_local:
        lines.append(f"{'sum local':>10}" + "".join(
            f"{_fmt_modes(c.local_sum):>{width}}" for c in criteria))
        lines.append(
            "(all cases: the largest count, i.e. the modes that satisfy "
            "every simulation. If the\n simulations shared one subspace the "
            "global basis would need the largest local count;\n with "
            "mutually orthogonal subspaces the sum of the local counts.)")
    return lines


def _all_cases(counts: np.ndarray | None) -> int | None:
    """Largest count of a column (``None`` if a case does not reach it)."""
    if counts is None or np.any(counts < 0):
        return None
    return int(counts.max())


def _ownership_section(result: GlobalPODResult, config: GlobalPODConfig
                       ) -> list[str]:
    """Which simulations the leading global modes belong to."""
    n = min(config.base.n_modes_show, result.n_modes)
    own = ownership_summary(result, n)
    n_cases = len(result.cases)
    lines = ["", "--- Mode ownership (share of each simulation in the energy "
             "of a global mode) ---",
             f"{'mode':>4} {'largest share %':>16} "
             f"{'at ' + config.parameter[:10]:>14} "
             f"{'effective cases':>16}"]
    for k in range(n):
        lines.append(f"{k + 1:4d} {100 * own.owner_share[k]:16.1f} "
                     f"{own.owner[k]:14g} {own.effective_cases[k]:16.2f}")
    lines.append(f"(equal shares: {100 / n_cases:.1f} % each, {n_cases} "
                 "effective cases; one owner: 100 %, 1 effective case)")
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


def _loo_section(loo: LeaveOneOutResult, config: GlobalPODConfig
                 ) -> list[str]:
    lines = ["", "--- Leave-one-out (basis fitted without the simulation): "
             f"{force_metric_label(loo.error_metric)} of the force "
             "fluctuation ---"]
    head = f"{config.parameter[:10]:>10}"
    cells = [f"{v:10g}" for v in loo.values]
    return lines + _error_table(head, cells, loo, _LOO_ERROR_RANKS)
