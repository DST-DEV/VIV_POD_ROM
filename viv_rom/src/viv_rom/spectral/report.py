"""Plain-text summary of a spectral analysis.

The summary is a list of independent sections; each one is a function from
the results to lines of text, so a section can be changed or added without
touching the others. Sections of optional analyses are left out when the
analysis was not run.
"""
from __future__ import annotations

from viv_rom.spectral.config import SpectralConfig
from viv_rom.spectral.results import SpectralAnalysisResult


def summary_text(result: SpectralAnalysisResult, config: SpectralConfig
                 ) -> str:
    """The summary printed by ``viv spectral`` and saved as
    ``spectral_summary.txt``."""
    lines = _header_section(result, config)
    lines += ["", *_peaks_section(result, config)]
    if result.forcing_response is not None:
        lines += ["", *result.forcing_response.summary_lines(
            result.station_idxs, result.frame.labels)]
    if result.cycle_energy is not None:
        lines += ["", *result.cycle_energy.summary_lines(result.station_idxs)]
    if result.shedding is not None:
        lines += ["", *result.shedding.summary_lines(result.station_idxs)]
    if result.sweep is not None:
        lines += ["", *_sweep_section(result, config)]
    return "\n".join(lines)


def _header_section(result: SpectralAnalysisResult, config: SpectralConfig
                    ) -> list[str]:
    return [f"--- Spectral summary: case {config.case}, "
            f"u = {config.wind_speed} m/s ---",
            f"frame = '{result.frame.name}', field = '{config.field}', "
            f"f_forcing = {config.f_forcing} Hz, "
            f"{len(result.t)} snapshots spanning ~{result.n_periods:.1f} "
            f"forcing periods"]


def _peaks_section(result: SpectralAnalysisResult, config: SpectralConfig
                   ) -> list[str]:
    lines = ["--- Dominant frequencies by station ---",
             f"{'component':>9} {'station':>9} {'y [m]':>8} "
             f"{'f_peak [Hz]':>12} {'f/f_forcing':>12}"]
    for key, peaks in result.station_peaks.items():
        for st, f_peak in zip(result.station_idxs, peaks):
            lines.append(f"{key:>9} {st:9d} {result.y[st]:8.1f} "
                         f"{f_peak:12.4f} {f_peak / config.f_forcing:12.3f}")
    return lines


def _sweep_section(result: SpectralAnalysisResult, config: SpectralConfig
                   ) -> list[str]:
    return [f"--- Frequency sweep over U for case '{config.case}' "
            f"(field = '{config.effective_sweep_field}') ---",
            *result.sweep.summary_lines(config.f_forcing)]
