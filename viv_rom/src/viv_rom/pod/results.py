"""Result containers of the single-case POD.

Plain, immutable data plus the read-only views the reports and figures need.
Nothing here computes a decomposition (see :mod:`viv_rom.pod.analysis`), so
figures, reports and the export depend on this module alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from viv_rom.domain.data import ForceFieldFile, ForceFileView
from viv_rom.pod.core import FieldInfo, PODResult
from viv_rom.pod.energy_injection import EnergyInjection
from viv_rom.pod.force_error import ForceError
from viv_rom.pod.phase import HarmonicPhases
from viv_rom.pod.power import PowerCheck
from viv_rom.pod.preprocessing import PhysicalReconstructor, Preprocessing


class DecomposedCase(ForceFileView):
    """Views shared by every result that decomposes one simulation.

    A mixin for dataclasses with the attributes ``force_file``, ``pod`` and
    ``preprocessing`` (the single-case result here and the projection of a
    simulation onto a global basis in :mod:`viv_rom.gpod.results`).
    """
    # force_file: ForceFieldFile
    # pod: PODResult
    # preprocessing: Preprocessing

    @property
    def reconstruct(self) -> PhysicalReconstructor:
        """``reconstruct(r)``: rank-``r`` field in physical units (N/m)."""
        return PhysicalReconstructor(self.pod, self.preprocessing)


@dataclass(frozen=True, eq=False)
class PODAnalysisResult(DecomposedCase):
    """Everything computed by :func:`viv_rom.pod.analysis.analyse_snapshots`.

    Attributes
    ----------
    force_file : ForceFieldFile
    field : ndarray, shape (n_points, n_t)
        Raw (physical) snapshot matrix.
    field_info : FieldInfo
    preprocessing : Preprocessing
        Normalisation + mean applied before the POD.
    pod : PODResult
        Decomposition of the preprocessed (fluctuation) field.
    dominant_freqs : ndarray
        Dominant frequency [Hz] of each reported mode.
    n_required : int
        Modes needed to capture ``1 - tolerance`` of the fluctuation energy
        (99 % for the default tolerance of 0.01).
    tolerance : float
        The reconstruction threshold ``n_required`` refers to.
    dt, n_periods : float
    station_index : int
        Section used by the time-series and orbit figures.
    power, energy, phases, force
        The optional diagnostics (``None`` if switched off).
    """
    #: Former names of renamed fields, so older exports still load.
    _legacy_field_names = {"n99": "n_required"}

    force_file: ForceFieldFile
    field: np.ndarray  # Raw (physical) snapshot matrix, shape (n_points, n_t)
    field_info: FieldInfo
    preprocessing: Preprocessing  # normalisation + mean applied before POD
    pod: PODResult  # decomposition of the preprocessed (fluctuation) field
    dominant_freqs: np.ndarray  # per reported mode [Hz]
    n_required: int  # modes needed for 1 - tolerance of the energy
    dt: float
    n_periods: float
    station_index: int
    power: PowerCheck | None = None
    energy: EnergyInjection | None = None
    phases: HarmonicPhases | None = None
    force: ForceError | None = None
    tolerance: float = 0.01  # reconstruction threshold of n_required
