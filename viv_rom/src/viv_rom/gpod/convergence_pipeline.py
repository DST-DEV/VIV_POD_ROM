"""End-to-end convergence analysis of a parameter sweep.

Typical interactive use::

    from viv_rom.gpod import GlobalPODConfig
    from viv_rom.gpod.convergence import ConvergenceConfig
    from viv_rom.gpod.convergence_pipeline import analyse

    pod = GlobalPODConfig(base=base, parameter="wind_speed",
                          values=range(8, 23))
    result = analyse(ConvergenceConfig(pod=pod))
    result.basis_required("force/normalized/rms")   # per step

:func:`analyse` never plots or writes files; :func:`run` does, like
:func:`viv_rom.gpod.pipeline.run`.
"""
from __future__ import annotations

import logging
from pathlib import Path

from viv_rom.gpod.convergence import (ConvergenceConfig, ConvergenceResult,
                                      run_convergence)
from viv_rom.gpod.convergence_figures import (ConvergenceFigureContext,
                                              save_figures)
from viv_rom.gpod.convergence_report import summary_text
from viv_rom.gpod.snapshots import CaseLoader, load_snapshots
from viv_rom.io.results.export import save_result
from viv_rom.loading import load_case
from viv_rom.reporting import save_summary

logger = logging.getLogger(__name__)
EXPORT_FILENAME = "gpod_convergence_results.npz"
SUMMARY_FILENAME = "gpod_convergence_summary.txt"


def analyse(config: ConvergenceConfig, loader: CaseLoader = load_case
            ) -> ConvergenceResult:
    """Load the simulations of ``config.pod`` and build the basis worst
    first (``loader`` as in :func:`viv_rom.gpod.snapshots.load_snapshots`).
    """
    pod = config.pod
    logger.info("Convergence of the global basis over %s = %s (case %s, "
                "frame '%s', field '%s')", pod.parameter, list(pod.values),
                pod.case_label, pod.base.frame_name, pod.base.field)
    cases, missing = load_snapshots(pod, loader)
    return run_convergence(cases, config, missing=missing)


def run(config: ConvergenceConfig, output_dir: Path | None = None,
        export: bool = True, loader: CaseLoader = load_case
        ) -> ConvergenceResult:
    """Analyse, log and save the summary, write the figures and the export.

    Parameters
    ----------
    output_dir : Path, optional
        Default: ``gpod_convergence`` next to the folder of the global POD
        (``config.pod.default_output_dir``).
    export : bool
        Also save the result with the config as ``.npz`` (reload with
        :func:`viv_rom.io.results.export.load_result`).
    """
    output_dir = Path(output_dir or config.pod.default_output_dir.with_name(
        "gpod_convergence"))
    result = analyse(config, loader)
    save_summary(summary_text(result, config), output_dir, SUMMARY_FILENAME)
    save_figures(ConvergenceFigureContext(result), output_dir)
    logger.info("\nFigures written to: %s", output_dir.resolve())
    if export:
        path = save_result(result, config, output_dir / EXPORT_FILENAME)
        logger.info("Results exported to: %s", path.resolve())
    return result
