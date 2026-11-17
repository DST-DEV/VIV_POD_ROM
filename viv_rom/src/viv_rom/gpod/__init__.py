"""Global proper orthogonal decomposition over a parameter sweep.

The snapshot matrices of several simulations (one per value of a wind speed,
pitch or inclination sweep) are concatenated in time and decomposed together,
giving one spatial basis for all of them.

Layers, from the inside out (each depends only on the ones before it)::

    pooling                strategies: how simulations are centred / weighted
    config                 what to pool
    snapshots              loading and preparing the simulations
    core                   the numerics (pooled SVD, GlobalBasis)
    results, diagnostics   result containers; per-simulation analyses
    analysis               fit + project + diagnose
    comparison             global basis vs local PODs, from the results
    report, plotting       text and figures drawn from the results
    figures, pipeline      figure catalogue; end-to-end run

The pipeline and the figure catalogue (and with them matplotlib) are loaded
lazily on first access of ``analyse``, ``run``, ``leave_one_out``,
``write_figures``, ``register_figure``, ``available_figures`` or
``FigureContext``.
"""
from viv_rom.gpod.analysis import (analyse_snapshots, leave_one_out_snapshots,
                                   project, project_case, project_onto_basis)
from viv_rom.gpod.config import GlobalPODConfig, parameter_label
from viv_rom.gpod.comparison import (ModeCountCriterion, OwnershipSummary,
                                     mode_count_criteria, ownership_summary)
from viv_rom.gpod.core import (GlobalBasis, PoolableCase, PooledSolver,
                               fit_global_basis, mode_ownership, pooled_svd,
                               principal_angles)
from viv_rom.gpod.diagnostics import (DiagnosticsOptions, EnergyOptions,
                                      ForceErrorOptions, PhaseOptions)
from viv_rom.gpod.pooling import (Centering, Weighting, available_centerings,
                                  available_weightings, make_centering,
                                  make_weighting, register_centering,
                                  register_weighting)
from viv_rom.gpod.results import (CaseProjection, GlobalPODResult,
                                  LeaveOneOutResult, LocalReference,
                                  SubspaceAngles)
from viv_rom.gpod.snapshots import (CaseLoader, CaseSnapshots,
                                    load_snapshots,
                                    snapshots_from_force_file)

__all__ = ["GlobalPODConfig", "parameter_label", "GlobalBasis",
           "PoolableCase", "PooledSolver", "fit_global_basis", "pooled_svd",
           "principal_angles", "Centering", "Weighting",
           "register_centering", "register_weighting", "available_centerings",
           "available_weightings", "make_centering", "make_weighting",
           "CaseLoader", "CaseSnapshots", "load_snapshots",
           "snapshots_from_force_file", "CaseProjection", "GlobalPODResult",
           "LeaveOneOutResult", "LocalReference", "SubspaceAngles",
           "DiagnosticsOptions", "EnergyOptions", "ForceErrorOptions",
           "PhaseOptions", "ModeCountCriterion", "OwnershipSummary",
           "mode_count_criteria", "mode_ownership", "ownership_summary",
           "analyse_snapshots", "leave_one_out_snapshots", "project",
           "project_case", "project_onto_basis",
           "analyse", "leave_one_out", "run", "write_figures",
           "FigureContext", "register_figure", "available_figures"]

_LAZY = {"analyse": "pipeline", "leave_one_out": "pipeline",
         "run": "pipeline", "write_figures": "pipeline",
         "FigureContext": "figures", "register_figure": "figures",
         "available_figures": "figures"}


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module
        return getattr(import_module(f"viv_rom.gpod.{_LAZY[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
