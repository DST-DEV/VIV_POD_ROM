"""End-to-end SPOD analysis of one CFD case.

Typical interactive use::

    from viv_rom.spod import SPODConfig, analyse
    result = analyse(SPODConfig.from_case("a01_p85_i50", wind_speed=12,
                                          data_dir="data/archive_1D"))
    result.spod.mode_fractions()[result.content.bins]

:func:`analyse` never plots or writes files; :func:`log_summary`,
:func:`write_figures`, :func:`write_results` and :func:`run` do. This module
only sequences the steps: loading and preparing is in
:mod:`viv_rom.spod.snapshots`, the numerics in :mod:`viv_rom.spod.analysis`,
the text in :mod:`viv_rom.spod.report` and the figures in
:mod:`viv_rom.spod.figures`.
"""
from __future__ import annotations

import logging
from pathlib import Path

from viv_rom.io.results.export import save_result
from viv_rom.loading import CaseLoader, load_case
from viv_rom.reporting import save_summary
from viv_rom.spod.analysis import analyse_snapshots
from viv_rom.spod.config import SPODConfig
from viv_rom.spod.figures import FigureContext, save_figures
from viv_rom.spod.report import summary_text
from viv_rom.spod.results import SPODAnalysisResult
from viv_rom.spod.snapshots import build_snapshots

logger = logging.getLogger(__name__)
EXPORT_FILENAME = "spod_results.npz"
SUMMARY_FILENAME = "spod_summary.txt"

#: The text of a run (kept under its former name).
spod_summary_text = summary_text


# =============================================================================
# Analysis
# =============================================================================
def analyse(config: SPODConfig, loader: CaseLoader = load_case
            ) -> SPODAnalysisResult:
    """Load a case and run the SPOD with its lock-in diagnostics.

    ``loader`` supplies the force field of the case (default: read the
    ``.1HY`` file).
    """
    logger.info("Loading case %s, u = %s m/s from %s ...", config.case,
                config.wind_speed, config.data_dir)
    return analyse_snapshots(build_snapshots(loader(config), config))


# =============================================================================
# Output
# =============================================================================
def log_summary(result: SPODAnalysisResult, config: SPODConfig,
                output_dir: Path | None = None) -> str:
    """Log the summary and save it as ``spod_summary.txt``."""
    summary = summary_text(result, config)
    save_summary(summary, output_dir or config.default_output_dir,
                 SUMMARY_FILENAME)
    return summary


def write_figures(result: SPODAnalysisResult, config: SPODConfig,
                  output_dir: Path, dpi: int = 150) -> list[Path]:
    """Create all figures and save them (PNG and SVG) to ``output_dir``.

    The figures are those registered in :mod:`viv_rom.spod.figures`. Returns
    the PNG paths.
    """
    return save_figures(FigureContext.from_config(result, config),
                        output_dir, dpi)


def write_results(result: SPODAnalysisResult, config: SPODConfig,
                  output_dir: Path, include_raw: bool = True) -> Path:
    """Save result and config to ``output_dir / spod_results.npz``.

    Reload with :func:`viv_rom.io.results.export.load_result`.
    ``include_raw=False`` leaves out the raw force field (``Fx`` and ``Fz``).
    """
    return save_result(result, config, Path(output_dir) / EXPORT_FILENAME,
                       include_raw=include_raw)


def run(config: SPODConfig, output_dir: Path | None = None,
        export: bool = True, export_raw: bool = True,
        loader: CaseLoader = load_case) -> SPODAnalysisResult:
    """Analyse a case, log a summary, write the figures and the export.

    ``export`` saves result and config to ``spod_results.npz``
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


__all__ = ["EXPORT_FILENAME", "SUMMARY_FILENAME", "SPODAnalysisResult",
           "analyse", "log_summary", "run", "spod_summary_text",
           "write_figures", "write_results"]
