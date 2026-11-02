"""Proper orthogonal decomposition (POD) of the sectional-force field.

Layers, from the inside out (each depends only on the ones before it)::

    core, normalization, preprocessing    snapshot matrix, SVD, scaling
    energy_injection, phase, power        analyses of a decomposition
    config                                what to analyse
    snapshots                             preparing a simulation
    results, diagnostics                  result container; per-case analyses
    analysis                              decompose + diagnose
    report, plotting                      text and figures drawn from results
    figures, pipeline                     figure catalogue; end-to-end run

Only light, numpy-only names are imported eagerly; the pipeline and the
figure catalogue (and with them matplotlib) are loaded on first access of
``analyse``, ``run``, ``write_figures``, ``register_figure``,
``available_figures`` or ``FigureContext``.
"""
from viv_rom.pod.analysis import (AnalysisOptions, analyse_snapshots,
                                  decompose)
from viv_rom.pod.config import PODConfig
from viv_rom.pod.core import (FieldInfo, PODResult, build_field_matrix,
                              compute_pod)
from viv_rom.pod.diagnostics import (DiagnosticsOptions, EnergyOptions,
                                     PhaseOptions, PowerOptions)
from viv_rom.pod.energy_injection import (AGGREGATORS, REFERENCES,
                                          EnergyInjection, FieldModel,
                                          available_aggregators,
                                          available_references,
                                          energy_injection_analysis,
                                          register_aggregator,
                                          register_reference,
                                          work_alignment_weights)
from viv_rom.pod.normalization import (ComponentScales,
                                       DynamicPressureNormalizer,
                                       FieldScaling, NormalizationContext,
                                       Normalizer, WorkWeightNormalizer,
                                       available_normalizers, make_normalizer,
                                       register_normalizer)
from viv_rom.pod.phase import (HarmonicPhases, canonical_signs,
                               harmonic_phase_analysis)
from viv_rom.pod.power import (PowerCheck, power_correlation_check,
                               sectional_power)
from viv_rom.pod.preprocessing import (PhysicalReconstructor, Preprocessing,
                                       Preprocessor, preprocess,
                                       remove_mean)
from viv_rom.pod.results import DecomposedCase, PODAnalysisResult
from viv_rom.pod.snapshots import CaseLoader, Snapshots, build_snapshots

__all__ = ["PODConfig", "FieldInfo", "PODResult", "build_field_matrix",
           "compute_pod", "PowerCheck", "power_correlation_check",
           "ComponentScales", "DynamicPressureNormalizer", "FieldScaling",
           "NormalizationContext", "Normalizer", "WorkWeightNormalizer",
           "available_normalizers", "make_normalizer", "register_normalizer",
           "AGGREGATORS", "REFERENCES", "available_aggregators",
           "available_references", "register_aggregator",
           "register_reference", "EnergyInjection", "FieldModel",
           "energy_injection_analysis", "work_alignment_weights",
           "HarmonicPhases", "canonical_signs",
           "harmonic_phase_analysis", "sectional_power",
           "PhysicalReconstructor", "Preprocessing", "Preprocessor",
           "preprocess", "remove_mean", "CaseLoader", "Snapshots",
           "build_snapshots", "DecomposedCase", "PODAnalysisResult",
           "DiagnosticsOptions", "EnergyOptions", "PhaseOptions",
           "PowerOptions", "AnalysisOptions", "analyse_snapshots",
           "decompose", "analyse", "run", "write_figures", "FigureContext",
           "register_figure", "available_figures"]

_LAZY = {"analyse": "pipeline", "run": "pipeline",
         "write_figures": "pipeline", "FigureContext": "figures",
         "register_figure": "figures", "available_figures": "figures"}


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module
        return getattr(import_module(f"viv_rom.pod.{_LAZY[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
