"""Plain-text summary of a POD.

The summary is a list of independent sections; each one is a function from
the results to lines of text, so a section can be changed or added without
touching the others. Sections of optional diagnostics are left out when the
diagnostic was not run.
"""
from __future__ import annotations

from viv_rom.pod.config import PODConfig
from viv_rom.pod.results import PODAnalysisResult


def summary_text(result: PODAnalysisResult, config: PODConfig) -> str:
    """The summary printed by ``viv pod`` and saved as ``pod_summary.txt``."""
    lines = _modes_section(result, config)
    if result.power is not None:
        lines += _power_section(result)
    for section in (result.force, result.energy, result.phases):
        if section is not None:
            lines += ["", *section.summary_lines()]
    return "\n".join(lines)


def _modes_section(result: PODAnalysisResult, config: PODConfig
                   ) -> list[str]:
    pod = result.pod
    lines = [
        f"--- POD summary (frame = '{config.frame_name}', field = "
        f"'{config.field}', normalization = "
        f"{', '.join(result.preprocessing.normalization_names) or 'none'}) "
        "---",
        f"{'mode':>4} {'energy %':>10} {'cum %':>8} "
        f"{'dom. freq [Hz]':>15} {'freq / f_forcing':>17}"]
    for k, f_dom in enumerate(result.dominant_freqs):
        lines.append(
            f"{k+1:4d}"
            f"{100*pod.energy_frac[k]:10.2f}"
            f"{100*pod.cum_energy[k]:8.2f}"
            f"{f_dom:15.4f}"
            f"{f_dom/config.f_forcing:17.3f}")

    lines += ["", f"Modes needed to capture "
                  f"{100 * (1 - result.tolerance):g}% of the fluctuation "
                  f"energy: {result.n_required}"]
    if not result.preprocessing.scaling.is_identity:
        lines.append("(energy is that of the normalized fluctuation field)")
    return lines


def _power_section(result: PODAnalysisResult) -> list[str]:
    p = result.power
    lines = ["", "--- Physical power cross-check ---",
             f"Mean input power (from Fx and prescribed velocity): "
             f"{p.mean_power:.4g} W "
             f"({'exciting' if p.mean_power > 0 else 'damping'} the motion)"]
    if p.mean_power_work is not None:
        lines.append(f"Mean power from *.1work file (cross-check): "
                     f"{p.mean_power_work:.4g} W")
    lines.append("Correlation of each leading POD mode's a_k(t) with "
                 "instantaneous power:")
    for k, c in enumerate(p.correlations, start=1):
        lines.append(f"  mode {k}: r = {c:+.3f}")
    return lines
