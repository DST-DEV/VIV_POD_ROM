"""Result containers of the single-case POD.

Plain, immutable data plus the read-only views the reports and figures need.
Nothing here computes a decomposition (see :mod:`viv_rom.pod.analysis`), so
figures, reports and the export depend on this module alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from viv_rom.domain.data import ForceFieldFile
from viv_rom.pod.core import FieldInfo, PODResult
from viv_rom.pod.energy_injection import EnergyInjection
from viv_rom.pod.phase import HarmonicPhases
from viv_rom.pod.power import PowerCheck
from viv_rom.pod.preprocessing import PhysicalReconstructor, Preprocessing


class DecomposedCase:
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

    @property
    def y(self) -> np.ndarray:
        return self.force_file.data.y

    @property
    def t(self) -> np.ndarray:
        return self.force_file.data.t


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
    n99 : int
        Modes needed for 99 % of the energy.
    dt, n_periods : float
    station_index : int
        Section used by the time-series and orbit figures.
    power, energy, phases
        The optional diagnostics (``None`` if switched off).
    """
    force_file: ForceFieldFile
    field: np.ndarray  # Raw (physical) snapshot matrix, shape (n_points, n_t)
    field_info: FieldInfo
    preprocessing: Preprocessing  # normalisation + mean applied before POD
    pod: PODResult  # decomposition of the preprocessed (fluctuation) field
    dominant_freqs: np.ndarray  # per reported mode [Hz]
    n99: int  # modes needed for 99 % of the energy
    dt: float
    n_periods: float
    station_index: int
    power: PowerCheck | None = None
    energy: EnergyInjection | None = None
    phases: HarmonicPhases | None = None

    @property
    def Fx(self) -> np.ndarray:
        return self.force_file.data.Fx

    @property
    def Fz(self) -> np.ndarray:
        return self.force_file.data.Fz
