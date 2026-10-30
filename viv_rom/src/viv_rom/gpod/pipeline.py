"""End-to-end global POD of a parameter sweep.

Typical interactive use::

    from viv_rom.gpod import GlobalPODConfig, analyse
    from viv_rom.pod import PODConfig

    base = PODConfig.from_case("a01_p85_i50", data_dir="data/archive_1D",
                               normalization=("dynamic_pressure", "work"))
    config = GlobalPODConfig(base=base, parameter="wind_speed",
                             values=range(6, 23))
    result = analyse(config)
    result.relative_error            # (n_cases, n_modes)
    result.case(12).reconstruct(4)   # rank-4 field of the 12 m/s case, N/m

:func:`analyse` never plots or writes files. :func:`write_figures`,
:func:`write_results` and :func:`run` do. This module only sequences the
steps: loading is in :mod:`viv_rom.gpod.snapshots`, the numerics in
:mod:`viv_rom.gpod.analysis`, the text in :mod:`viv_rom.gpod.report` and the
figures in :mod:`viv_rom.gpod.figures`.
"""
from __future__ import annotations

import logging
from pathlib import Path

from viv_rom.gpod.analysis import (analyse_snapshots,
                                   leave_one_out_snapshots)
from viv_rom.gpod.config import GlobalPODConfig
from viv_rom.gpod.figures import FigureContext, save_figures
from viv_rom.gpod.report import summary_text
from viv_rom.gpod.results import GlobalPODResult, LeaveOneOutResult
from viv_rom.gpod.snapshots import CaseLoader, load_snapshots
from viv_rom.io.results.export import save_result
from viv_rom.loading import load_case

logger = logging.getLogger(__name__)
EXPORT_FILENAME = "gpod_results.npz"
LOO_EXPORT_FILENAME = "gpod_loo_results.npz"
SUMMARY_FILENAME = "gpod_summary.txt"


# =============================================================================
# Analysis
# =============================================================================
def analyse(config: GlobalPODConfig, loader: CaseLoader = load_case
            ) -> GlobalPODResult:
    """Load the simulations of ``config`` and compute the global POD.

    ``loader`` supplies the force field of each simulation (default: read
    the ``.1HY`` files); see :func:`viv_rom.gpod.snapshots.load_snapshots`.
    """
    logger.info("Global POD over %s = %s (case %s, field '%s')",
                config.parameter, list(config.values), config.case_label,
                config.base.field)
    cases, missing = load_snapshots(config, loader)
    return analyse_snapshots(cases, config, missing=missing)


def leave_one_out(config: GlobalPODConfig, with_energy: bool = False,
                  loader: CaseLoader = load_case) -> LeaveOneOutResult:
    """Leave-one-out projection of every simulation (reloads the data)."""
    cases, _ = load_snapshots(config, loader)
    return leave_one_out_snapshots(cases, config, with_energy=with_energy)


# =============================================================================
# Output
# =============================================================================
def log_summary(result: GlobalPODResult, config: GlobalPODConfig,
                output_dir: Path | None = None,
                loo: LeaveOneOutResult | None = None) -> str:
    """Log the summary and save it as ``gpod_summary.txt``."""
    summary = summary_text(result, config, loo)
    logger.info("\n%s", summary)
    output_dir = Path(output_dir or config.default_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / SUMMARY_FILENAME).write_text(summary, encoding="utf-8")
    return summary


def write_figures(result: GlobalPODResult, config: GlobalPODConfig,
                  output_dir: Path, loo: LeaveOneOutResult | None = None,
                  dpi: int = 150) -> list[Path]:
    """Create all figures and save them (PNG and SVG) to ``output_dir``.

    The figures are those registered in :mod:`viv_rom.gpod.figures`.
    """
    return save_figures(FigureContext.from_config(result, config, loo),
                        output_dir, dpi)


def write_results(result: GlobalPODResult, config: GlobalPODConfig,
                  output_dir: Path, include_raw: bool = True,
                  loo: LeaveOneOutResult | None = None) -> list[Path]:
    """Save result (and leave-one-out result) with the config as ``.npz``.

    Reload with :func:`viv_rom.io.results.export.load_result`.
    ``include_raw=False`` leaves out the raw force fields of ``result``; the
    leave-one-out file never contains them (they are in the main file).
    """
    output_dir = Path(output_dir)
    written = [save_result(result.without_raw() if not include_raw else result,
                           config, output_dir / EXPORT_FILENAME)]
    if loo is not None:
        written.append(save_result(loo.without_raw(), config,
                                   output_dir / LOO_EXPORT_FILENAME))
    return written


def run(config: GlobalPODConfig, output_dir: Path | None = None,
        export: bool = True, export_raw: bool = True, loo: bool = False,
        loo_energy: bool = False, loader: CaseLoader = load_case
        ) -> GlobalPODResult:
    """Analyse a sweep, log a summary, write figures and the export.

    Parameters
    ----------
    loo : bool
        Also run the leave-one-out projection (a basis per held-out
        simulation); reported and plotted next to the in-sample results.
    loo_energy : bool
        With ``loo``: also the energy-injection analysis of the held-out
        simulations (slower).
    loader : callable, optional
        Supplies the force fields (default: read the ``.1HY`` files).
    """
    output_dir = Path(output_dir or config.default_output_dir)
    cases, missing = load_snapshots(config, loader)
    result = analyse_snapshots(cases, config, missing=missing)
    loo_result = None
    if loo:
        logger.info("Leave-one-out projection ...")
        loo_result = leave_one_out_snapshots(cases, config,
                                             with_energy=loo_energy)
    del cases
    log_summary(result, config, output_dir, loo_result)
    write_figures(result, config, output_dir, loo_result)
    logger.info("\nFigures written to: %s", output_dir.resolve())
    if export:
        for path in write_results(result, config, output_dir, export_raw,
                                  loo_result):
            logger.info("Results exported to: %s", path.resolve())
    return result
