"""End-to-end spectral analysis of one CFD case (plus optional lock-in sweep).

Typical interactive use::

    from viv_rom.spectral import SpectralConfig, analyse
    cfg = SpectralConfig.from_case("a01_p85_i50", wind_speed=12,
                                   data_dir="data/archive_1D")
    result = analyse(cfg)
    result.station_peaks["fpar"]      # dominant frequency per station [Hz]
    result.sweep.f_dom                # lock-in diagram data

:func:`analyse` never plots or writes files; :func:`log_summary`,
:func:`write_figures`, :func:`write_results` and :func:`run` do. This module
only sequences the steps: loading and preparing is in
:mod:`viv_rom.spectral.snapshots`, the numerics in
:mod:`viv_rom.spectral.analysis`, the text in :mod:`viv_rom.spectral.report`
and the figures in :mod:`viv_rom.spectral.figures`.
"""
from __future__ import annotations

import logging
from pathlib import Path

from viv_rom.io.results.export import save_result
from viv_rom.loading import CaseLoader, load_case
from viv_rom.reporting import save_summary
from viv_rom.spectral.analysis import analyse_snapshots
from viv_rom.spectral.config import SpectralConfig
from viv_rom.spectral.figures import FigureContext, save_figures
from viv_rom.spectral.report import summary_text
from viv_rom.spectral.results import SpectralAnalysisResult
from viv_rom.spectral.snapshots import build_snapshots

logger = logging.getLogger(__name__)
EXPORT_FILENAME = "spectral_results.npz"
SUMMARY_FILENAME = "spectral_summary.txt"

#: The text of a run (kept under its former name).
spectral_summary_text = summary_text


# =============================================================================
# Analysis
# =============================================================================
def analyse(config: SpectralConfig, loader: CaseLoader = load_case
            ) -> SpectralAnalysisResult:
    """Load a case, find the dominant frequency per station, run the sweep.

    ``loader`` supplies the force field of the case and, for the sweep, of
    the other values of the swept parameter (default: read the ``.1HY``
    files).
    """
    logger.info("Loading case %s, u = %s m/s from %s ...", config.case,
                config.wind_speed, config.data_dir)
    snapshots = build_snapshots(loader(config), config)
    return analyse_snapshots(snapshots, loader=loader)


# =============================================================================
# Output
# =============================================================================
def log_summary(result: SpectralAnalysisResult, config: SpectralConfig,
                output_dir: Path | None = None) -> str:
    """Log the summary and save it as ``spectral_summary.txt``."""
    summary = summary_text(result, config)
    save_summary(summary, output_dir or config.default_output_dir,
                 SUMMARY_FILENAME)
    return summary


def write_figures(result: SpectralAnalysisResult, config: SpectralConfig,
                  output_dir: Path, dpi: int = 150) -> list[Path]:
    """Create the requested figures and save them (PNG and SVG) to
    ``output_dir``.

    The figures are those registered in :mod:`viv_rom.spectral.figures`.
    Returns the PNG paths.
    """
    return save_figures(FigureContext.from_config(result, config),
                        output_dir, dpi)


def write_results(result: SpectralAnalysisResult, config: SpectralConfig,
                  output_dir: Path, include_raw: bool = True) -> Path:
    """Save result and config to ``output_dir / spectral_results.npz``.

    Reload with :func:`viv_rom.io.results.export.load_result`.
    ``include_raw=False`` leaves out the raw force field (``Fx`` and ``Fz``).
    """
    return save_result(result, config, Path(output_dir) / EXPORT_FILENAME,
                       include_raw=include_raw)


def run(config: SpectralConfig, output_dir: Path | None = None,
        export: bool = True, export_raw: bool = True,
        loader: CaseLoader = load_case) -> SpectralAnalysisResult:
    """Analyse a case, log a summary, write the figures and the export.

    ``export`` saves result and config to ``spectral_results.npz``
    (:func:`write_results`); ``export_raw=False`` omits the raw force field
    from it. ``loader`` supplies the force fields (default: read the
    ``.1HY`` files).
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


__all__ = ["EXPORT_FILENAME", "SUMMARY_FILENAME", "SpectralAnalysisResult",
           "analyse", "log_summary", "run", "spectral_summary_text",
           "write_figures", "write_results"]
