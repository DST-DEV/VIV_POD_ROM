"""Result container of the SPOD analysis.

Plain, immutable data plus the read-only views the report and the figures
need. Nothing here computes a decomposition (see
:mod:`viv_rom.spod.analysis`), so figures, report and the export depend on
this module alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from viv_rom.domain.data import ForceFieldFile, ForceFileView
from viv_rom.pod.core import FieldInfo
from viv_rom.pod.preprocessing import Preprocessing
from viv_rom.spod.blocks import FourierBlocks
from viv_rom.spod.content import HarmonicContent, SpectralPeaks
from viv_rom.spod.core import SPODResult
from viv_rom.spod.injection import SPODInjection
from viv_rom.spod.locking import PhaseLockedResponse


@dataclass(frozen=True, eq=False)
class SPODAnalysisResult(ForceFileView):
    """Everything computed by :func:`viv_rom.spod.analysis.analyse_snapshots`.

    Attributes
    ----------
    force_file : ForceFieldFile
    field_info : FieldInfo
        Layout of the decomposed field (single component or combined).
    preprocessing : Preprocessing
        Normalisation + mean applied before the decomposition.
    blocks : FourierBlocks
        Welch blocks of the preprocessed field.
    spod : SPODResult
        Modes and eigenvalues per frequency.
    content : HarmonicContent
        Power and modal structure at the forcing harmonics.
    peaks : SpectralPeaks
        Strongest lines of the total power spectrum.
    locked : PhaseLockedResponse
        The part of the modes that is phase-locked to the forced motion.
    injection : SPODInjection or None
        Energy injection of the locked fundamental (``None``: skipped).
    dt, n_periods : float
    time_mean_square : float
        Weighted mean-square of the fluctuation (the Parseval reference).
    """
    force_file: ForceFieldFile
    field_info: FieldInfo
    preprocessing: Preprocessing
    blocks: FourierBlocks
    spod: SPODResult
    content: HarmonicContent
    peaks: SpectralPeaks
    locked: PhaseLockedResponse
    injection: SPODInjection | None
    dt: float
    n_periods: float
    time_mean_square: float      # weighted mean-square of the fluctuation

    @property
    def locked_physical(self) -> np.ndarray:
        """Locked fundamental modes ``H_k`` in N/m, shape (n_pts, n_modes)."""
        return self.preprocessing.scaling.invert(self.locked.response[0])
