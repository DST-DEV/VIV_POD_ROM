"""Plain-text summary of the convergence analysis.

Like :mod:`viv_rom.gpod.report`, the summary is a list of independent
sections, each a function from the results to lines of text.
"""
from __future__ import annotations

import numpy as np

from viv_rom.gpod.convergence import (ConvergenceConfig, ConvergenceResult,
                                      CriterionInfo)
from viv_rom.parameters import canonical_value, sweep_parameter


def summary_text(result: ConvergenceResult, config: ConvergenceConfig) -> str:
    """The summary printed by the convergence script and saved as
    ``gpod_convergence_summary.txt``."""
    lines = _header_section(result, config)
    lines += _order_section(result)
    lines += _overview_section(result)
    for criterion in result.criteria:
        lines += _criterion_section(result, criterion)
    lines += _reading_hint(result)
    return "\n".join(lines)


def _modes(n: int) -> str:
    return "-" if n < 0 else str(int(n))


def _pct(error: float) -> str:
    return "-" if not np.isfinite(error) else f"{100 * error:.3g}"


def _index(value: float) -> str:
    return "-" if not np.isfinite(value) else f"{value:.2f}"


def _header_section(result: ConvergenceResult, config: ConvergenceConfig
                    ) -> list[str]:
    spec = sweep_parameter(result.parameter)
    pod = config.pod
    names = ", ".join(pod.base.normalization) or "none"
    first = result.steps[0]
    selection = result.criterion(result.selection)
    if config.n_modes_select is None:
        rank = ("the modes the basis needs for the simulations it contains")
    else:
        rank = f"{config.n_modes_select} modes"
    lines = [
        f"--- Convergence of the global basis ({spec.title} sweep, frame = "
        f"'{pod.base.frame_name}', field = '{pod.base.field}', "
        f"normalization = {names}) ---",
        f"Pool: {result.n_pool} simulations, {spec.symbol} = "
        f"{result.values.tolist()} {spec.unit}",
    ]
    if result.missing:
        lines.append(f"no data file for {list(result.missing)}")
    lines += [
        f"Centering = {pod.centering}, case weighting = {pod.weighting}; "
        f"at most {config.n_modes_kept or 'all'} modes analysed",
        f"Start: {config.start}"
        + (f" ({spec.symbol} = {first.added:g})"
           if config.start != "value" else "")
        + f". Next simulation: the one with the largest error of "
          f"'{selection.label}', evaluated with {rank}.",
        "Tolerances: "
        + ", ".join(f"{c.key} {100 * c.tolerance:g} %"
                    for c in result.criteria),
        "",
    ]
    return lines


def _order_section(result: ConvergenceResult) -> list[str]:
    """Which simulation entered the basis when, and why."""
    spec = sweep_parameter(result.parameter)
    key = result.selection
    lines = ["Order in which the simulations enter the basis (worst "
             "projection first):",
             f"{'step':>4} {spec.symbol + ' added':>12} {'cases':>6} "
             f"{'modes':>6} {'error when chosen %':>20} "
             f"{'pooled modes for force tolerance':>17}"]
    index = {canonical_value(v): i for i, v in enumerate(result.values)}
    for i, step in enumerate(result.steps):
        if i == 0:
            chosen, modes = float("nan"), None
        else:
            prev = result.steps[i - 1]
            chosen = prev.selection_error[index[step.added]]
            modes = prev.n_select
        lines.append(
            f"{i + 1:4d} {step.added:12g} {step.n_cases:6d} "
            f"{'' if modes is None else modes:>6} {_pct(chosen):>20} "
            f"{'-' if step.pooled_tolerance is None
               else step.pooled_tolerance:>17}")
    lines.append(f"(error when chosen: '{result.criterion(key).label}' of "
                 "the simulation with the basis before it was added, at "
                 "'modes' modes)")
    lines.append("")
    return lines


def _overview_section(result: ConvergenceResult) -> list[str]:
    """One line per criterion: the end result and the two bounds."""
    spec = sweep_parameter(result.parameter)
    lines = ["Modes required, all criteria:",
             f"{'criterion':<58} {'local r_i':>11} {'max r_i':>8} "
             f"{'sum r_i':>8} {'ranked':>7} {'basis':>6} {'sharing':>8} "
             f"{'pool complete from':>19}"]
    for c in result.criteria:
        local = result.local_required[c.key]
        reached = local[local >= 0]
        span = (f"{reached.min()}-{reached.max()}" if reached.size else "-")
        last = len(result.steps) - 1
        complete = result.first_complete_step(c.key)
        when = ("never" if complete is None else
                f"{result.steps[complete].n_cases} cases "
                f"({_modes(result.pool_required(c.key)[complete])})")
        lines.append(
            f"{c.title:<58.58} {span:>11} "
            f"{_modes(result.local_max(c.key)[last]):>8} "
            f"{_modes(result.local_sum(c.key)[last]):>8} "
            f"{_modes(result.local_ranked(c.key)[last]):>7} "
            f"{_modes(result.pool_required(c.key)[last]):>6} "
            f"{_index(result.sharing_index(c.key)[last]):>8} "
            f"{when:>19}")
    lines += [f"(local r_i: modes each simulation needs with its own POD, "
              f"min-max; max / sum r_i / ranked: bounds for all {spec.symbol} "
              "of the last step (shared subspace, orthogonal subspaces, "
              "orthogonal subspaces with the local spectra merged and ranked; "
              "the last two capped at the modes of the basis); basis: modes "
              "the final basis needs for all "
              "simulations; sharing: 1 = shared subspace, 0 = orthogonal "
              "subspaces; pool complete from: number of simulations (modes) "
              "after which the basis reaches the tolerance for the whole "
              "pool)", ""]
    return lines


def _criterion_section(result: ConvergenceResult, criterion: CriterionInfo
                       ) -> list[str]:
    key = criterion.key
    ranks = result.report_ranks
    basis = result.basis_required(key)
    pool = result.pool_required(key)
    top, total = result.local_max(key), result.local_sum(key)
    ranked = result.local_ranked(key)
    sharing = result.sharing_index(key)
    unseen = {r: result.unseen_error(key, r) for r in ranks}

    head = (f"{'step':>4} {'cases':>6} {'members':>8} {'pool':>6} "
            f"{'max r_i':>8} {'sum r_i':>8} {'ranked':>7} {'sharing':>8}")
    head += "".join(f"  unseen max % @{r:<3d}" for r in ranks)
    lines = [f"[{criterion.key}] {criterion.title}"
             + ("   <- selection criterion"
                if key == result.selection else ""),
             head]
    for i, step in enumerate(result.steps):
        row = (f"{i + 1:4d} {step.n_cases:6d} {_modes(basis[i]):>8} "
               f"{_modes(pool[i]):>6} {_modes(top[i]):>8} "
               f"{_modes(total[i]):>8} {_modes(ranked[i]):>7} "
               f"{_index(sharing[i]):>8}")
        for r in ranks:
            worst = (np.nanmax(unseen[r][i])
                     if not np.all(np.isnan(unseen[r][i])) else np.nan)
            row += f"  {_pct(worst):>16}"
        lines.append(row)
    lines += ["(members: modes the basis needs for the simulations in it; "
              "pool: for all simulations, seen or not; max / sum r_i / "
              "ranked: "
              "bounds for the simulations in the basis; unseen max: largest "
              "error of the simulations not in the basis)", ""]
    return lines


def _reading_hint(result: ConvergenceResult) -> list[str]:
    return ["Reading the tables: if the simulations share a subspace, "
            "'members' stays near 'max r_i' as simulations are added "
            "(sharing near 1); if every simulation brings structures of its "
            "own, it grows like 'sum r_i' (sharing near 0), or beyond it up "
            "to 'ranked': the pooled POD sorts the modes of all simulations "
            "by their singular values, so unneeded modes of one simulation "
            "can precede needed ones of another (sum r_i is therefore not a "
            "strict bound, 'ranked' is the bound for orthogonal subspaces)."]
