"""End-to-end POD analysis of one CFD case.

Typical interactive use::

    from viv_rom.pod import PODConfig, analyse
    result = analyse(PODConfig.from_case("a01_p85_i50", wind_speed=12,
                                         data_dir="data/archive_1D"))
    result.reconstruct(4)          # rank-4 field in physical units, N/m

:func:`analyse` never plots or writes files; :func:`log_summary`,
:func:`write_figures`, :func:`write_results` and :func:`run` do. This module
only sequences the steps: loading and preparing is in
:mod:`viv_rom.pod.snapshots`, the numerics in :mod:`viv_rom.pod.analysis`, the
text in :mod:`viv_rom.pod.report` and the figures in
:mod:`viv_rom.pod.figures`.
"""
from __future__ import annotations

import logging
from pathlib import Path

from viv_rom.io.results.export import save_result
from viv_rom.loading import load_case
from viv_rom.pod.analysis import analyse_snapshots
from viv_rom.pod.config import PODConfig
from viv_rom.pod.figures import FigureContext, save_figures
from viv_rom.pod.report import summary_text
from viv_rom.pod.results import PODAnalysisResult
from viv_rom.pod.snapshots import CaseLoader, build_snapshots
from viv_rom.reporting import save_summary

logger = logging.getLogger(__name__)
EXPORT_FILENAME = "pod_results.npz"
SUMMARY_FILENAME = "pod_summary.txt"

#: The text of a run (kept under its former name).
pod_summary_text = summary_text


# =============================================================================
# Analysis
# =============================================================================
def analyse(config: PODConfig, loader: CaseLoader = load_case
            ) -> PODAnalysisResult:
    """Load a case and run the POD (and the optional diagnostics).

    ``loader`` supplies the force field of the case (default: read the
    ``.1HY`` file).
    """
    logger.info("Loading case %s, u = %s m/s from %s ...", config.case,
                config.wind_speed, config.data_dir)
    snapshots = build_snapshots(loader(config), config)
    return analyse_snapshots(snapshots)


# =============================================================================
# Output
# =============================================================================
def log_summary(result: PODAnalysisResult, config: PODConfig,
                output_dir: Path | None = None) -> str:
    """Log the summary and save it as ``pod_summary.txt``."""
    summary = summary_text(result, config)
    save_summary(summary, output_dir or config.default_output_dir,
                 SUMMARY_FILENAME)
    return summary


def write_figures(result: PODAnalysisResult, config: PODConfig,
                  output_dir: Path, dpi: int = 150) -> list[Path]:
    """Create all figures and save them (PNG and SVG) to ``output_dir``.

    The figures are those registered in :mod:`viv_rom.pod.figures`. Returns
    the PNG paths.
    """
    return save_figures(FigureContext.from_config(result, config),
                        output_dir, dpi)


def write_results(result: PODAnalysisResult, config: PODConfig,
                  output_dir: Path, include_raw: bool = True) -> Path:
    """Save result and config to ``output_dir / pod_results.npz``.

    Reload with :func:`viv_rom.io.results.export.load_result`.
    ``include_raw=False`` leaves out the raw force field (``Fx``, ``Fz`` and
    ``field``).
    """
    return save_result(result, config, Path(output_dir) / EXPORT_FILENAME,
                       include_raw=include_raw)


def run(config: PODConfig, output_dir: Path | None = None,
        export: bool = True, export_raw: bool = True,
        loader: CaseLoader = load_case) -> PODAnalysisResult:
    """Analyse a case, log a summary, write the figures and the export.

    ``export`` saves result and config to ``pod_results.npz``
    (:func:`write_results`); ``export_raw=False`` omits the raw force field
    from it. ``loader`` supplies the force field (default: read the ``.1HY``
    file).
    """
    output_dir = Path(output_dir or config.default_output_dir)
    result = analyse(config, loader)
    log_summary(result, config, output_dir)
    write_figures(result, config, output_dir)
    logger.info("\nFigures written to: %s", output_dir.resolve())
    if export:
        path = write_results(result, config, output_dir, export_raw)
        logger.info("Results exported to: %s", path.resolve())
    return result


__all__ = ["EXPORT_FILENAME", "SUMMARY_FILENAME", "PODAnalysisResult",
           "analyse", "log_summary", "pod_summary_text", "run",
           "write_figures", "write_results"]
