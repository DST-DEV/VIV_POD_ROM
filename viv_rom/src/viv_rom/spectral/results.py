"""Result container of the spectral analysis.

Plain, immutable data plus the read-only views the report and the figures
need. Nothing here computes an estimate (see
:mod:`viv_rom.spectral.analysis`), so figures, report and the export depend
on this module alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from viv_rom.domain.data import ForceFieldFile, ForceFileView
from viv_rom.domain.frames import ForceFrame, transform_forces
from viv_rom.spectral.core import select_components
from viv_rom.spectral.cycle_energy import CycleEnergy
from viv_rom.spectral.forcing_response import ForcingResponse
from viv_rom.spectral.shedding import SheddingFrequencies
from viv_rom.spectral.sweep import SweepResult


@dataclass(frozen=True, eq=False)
class SpectralAnalysisResult(ForceFileView):
    """Everything computed by
    :func:`viv_rom.spectral.analysis.analyse_snapshots`.

    Attributes
    ----------
    station_peaks : dict of {"fx"/"fz": ndarray}
        Dominant frequency [Hz] at each of ``station_idxs``.
    station_idxs : list[int]
        Indices of the selected stations for the analysis
    frame : ForceFrame
        Frame the forces were rotated into before analysis.
    sweep : SweepResult or None
        Wind-speed sweep, if requested.
    forcing_response : ForcingResponse or None
        Amplitude/phase of the force at the forcing frequency.
    cycle_energy : CycleEnergy or None
        Per-cycle energy injection.
    shedding : SheddingFrequencies or None
        Shedding-frequency band per station from the Strouhal range, and
        where it overlaps the lock-in band.
    """
    force_file: ForceFieldFile
    dt: float
    n_periods: float
    station_idxs: list[int]
    station_peaks: dict[str, np.ndarray]
    frame: ForceFrame
    sweep: SweepResult | None = None
    forcing_response: ForcingResponse | None = None
    cycle_energy: CycleEnergy | None = None
    shedding: SheddingFrequencies | None = None

    def components(self, field: str = "both") -> dict[str, np.ndarray]:
        """Forces in the analysis frame, ``{key: (n_stations, n_steps)}``.

        Needs the raw force field, which a result saved with
        ``include_raw=False`` no longer has.
        """
        if self.Fx is None or self.Fz is None:
            raise ValueError("The raw force field is not part of this "
                             "result (it was saved with include_raw=False).")
        all_components = transform_forces(self.frame, self.y, self.Fx,
                                          self.Fz, self.t)
        return select_components(field, all_components)
