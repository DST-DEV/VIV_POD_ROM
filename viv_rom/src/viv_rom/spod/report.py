"""Plain-text summary of an SPOD.

The summary is a list of independent sections; each one is a function from
the results to lines of text, so a section can be changed or added without
touching the others. A section of an optional analysis returns no lines when
the analysis was not run, and is left out.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from viv_rom.spod.config import SPODConfig
from viv_rom.spod.core import SPODResult
from viv_rom.spod.injection import SPODInjection
from viv_rom.spod.locking import PhaseLockedResponse
from viv_rom.spod.results import SPODAnalysisResult

__all__ = ["fundamental_mode_lines", "summary_text"]


def summary_text(result: SPODAnalysisResult, config: SPODConfig) -> str:
    """The summary printed by ``viv spod`` and saved as
    ``spod_summary.txt``."""
    lines = _header_section(result, config) + [""]
    for section in _SECTIONS:
        body = section(result, config)
        if body:
            lines += body + [""]
    return "\n".join(lines).rstrip("\n")


def _header_section(result: SPODAnalysisResult, config: SPODConfig
                    ) -> list[str]:
    spod, spec = result.spod, result.spod.spec
    norm = ", ".join(result.preprocessing.normalization_names) or "none"
    ratio = (spod.variance / result.time_mean_square
             if result.time_mean_square > 0 else float("nan"))
    return [
        f"--- SPOD summary: case {config.case}, u = {config.wind_speed} "
        f"m/s ---",
        f"field = '{config.field}', weighting = '{config.weighting}', "
        f"normalization = {norm}, f_forcing = {config.f_forcing} Hz",
        f"{len(result.t)} snapshots (~{result.n_periods:.1f} forcing "
        f"periods); blocks of {spec.n_fft} samples "
        f"({spec.n_fft * result.dt * config.f_forcing:.2f} periods), "
        f"overlap {spec.n_overlap} ({100 * spec.n_overlap / spec.n_fft:.0f}"
        f"%), window '{spec.window}'",
        f"{spod.n_blocks} blocks -> at most {spod.n_modes} SPOD modes per "
        f"frequency; df = {spod.df:.4g} Hz "
        f"({spod.df / config.f_forcing:.3g} x forcing)",
        f"Parseval check: sum(lambda) df = {spod.variance:.4g} vs "
        f"time-domain weighted mean-square {result.time_mean_square:.4g} "
        f"(ratio {ratio:.3f}; Welch windowing makes this approximate)",
        "Eigenvalues are one-sided PSDs of the weighted fluctuation field "
        "(mean removed" + ("" if norm == "none" else ", normalised")
        + ")."]


def _peaks_section(result: SPODAnalysisResult, config: SPODConfig
                   ) -> list[str]:
    return result.peaks.summary_lines()


def _content_section(result: SPODAnalysisResult, config: SPODConfig
                     ) -> list[str]:
    return result.content.summary_lines()


def _fundamental_section(result: SPODAnalysisResult, config: SPODConfig
                         ) -> list[str]:
    return fundamental_mode_lines(result.spod, config.f_forcing,
                                  result.locked, result.injection,
                                  config.n_modes_show + 2)


def _locking_section(result: SPODAnalysisResult, config: SPODConfig
                     ) -> list[str]:
    return result.locked.summary_lines(config.f_forcing)


def _injection_section(result: SPODAnalysisResult, config: SPODConfig
                       ) -> list[str]:
    return [] if result.injection is None \
        else result.injection.summary_lines()


#: The sections after the header, in order.
_SECTIONS: tuple[Callable[[SPODAnalysisResult, SPODConfig], list[str]], ...] \
    = (_peaks_section, _content_section, _fundamental_section,
       _locking_section, _injection_section)


def fundamental_mode_lines(spod: SPODResult, f_forcing: float,
                           locked: PhaseLockedResponse | None = None,
                           injection: SPODInjection | None = None,
                           n_show: int = 5) -> list[str]:
    """Table of the leading modes at the forcing frequency.

    ``locked`` and ``injection`` are optional; their columns are left out
    when they are ``None``.
    """
    b = spod.bin_of(f_forcing)
    n_show = min(n_show, spod.n_modes)
    frac = spod.mode_fractions()[b]
    header = f"{'mode':>4} {'power %':>9} {'cum %':>8}"
    if locked is not None:
        header += f" {'coherence':>10} {'locked %':>9}"
    if injection is not None:
        header += f" {'P_k [W]':>11} {'share of P':>11}"
    lines = [f"--- SPOD modes at the forcing frequency "
             f"(bin {spod.freqs[b]:.4f} Hz) ---", header]
    for k in range(n_show):
        row = f"{k + 1:4d} {100 * frac[k]:9.2f} " \
              f"{100 * frac[:k + 1].sum():8.2f}"
        if locked is not None:
            own = locked.locked_energy[0, k] / max(spod.eigenvalues[b, k],
                                                   np.finfo(float).tiny)
            row += (f" {locked.mode_locking[0, k]:10.3f} "
                    f"{100 * min(own, 1.0):8.1f}%")
        if injection is not None:
            p = injection.mode_power[k]
            row += (f" {p:11.4g} "
                    f"{100 * p / injection.total_power:10.1f}%"
                    if injection.total_power != 0 else f" {p:11.4g} {'-':>11}")
        lines.append(row)
    lines.append("(coherence: squared correlation of the mode's coefficients "
                 "with the forced displacement; locked %: share of the "
                 "mode's own power that is phase-locked)")
    return lines
