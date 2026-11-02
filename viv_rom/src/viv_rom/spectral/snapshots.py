"""A simulation prepared for spectral analysis.

:class:`Snapshots` is the force field of one simulation expressed in the
configured force frame, together with the stations that are reported one by
one. Nothing is estimated here, so the same snapshots can feed every
analysis (:mod:`viv_rom.spectral.analysis`) and the figures.

Where the force field comes from is a parameter: loading functions take a
``loader`` (``SpectralConfig -> ForceFieldFile``, default
:func:`viv_rom.loading.load_case`, which reads the ``.1HY`` files);
:func:`build_snapshots` prepares an already loaded one without any I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from viv_rom.domain.data import ForceFieldFile, ForceFileView
from viv_rom.domain.frames import ForceFrame, transform_forces
from viv_rom.loading import CaseLoader
from viv_rom.spectral.config import SpectralConfig
from viv_rom.spectral.core import select_components

__all__ = ["CaseLoader", "Snapshots", "build_snapshots", "station_indices"]


@dataclass(frozen=True, eq=False)
class Snapshots(ForceFileView):
    """One simulation prepared for spectral analysis.

    Attributes
    ----------
    config : SpectralConfig
        Config of this simulation.
    force_file : ForceFieldFile
        The loaded force field.
    frame : ForceFrame
        Frame the forces were rotated into.
    components : dict of {str: ndarray, shape (n_stations, n_steps)}
        The forces in ``frame``: ``config.field`` selects one component or
        all of them.
    station_idxs : ndarray of int
        Indices of the stations that are reported one by one.
    """
    config: SpectralConfig
    force_file: ForceFieldFile
    frame: ForceFrame
    components: dict[str, np.ndarray]
    station_idxs: np.ndarray


def station_indices(n_sections: int, stations: Sequence[float]
                    ) -> np.ndarray:
    """Section indices of stations given as percentages of the span.

    ``0`` is the root and ``100`` the tip; the result is sorted. An empty
    ``stations`` gives no index.
    """
    if len(stations) == 0:
        return np.array([], dtype=int)
    if min(stations) < 0 or max(stations) > 100:
        raise ValueError("Station indices out of range: All station "
                         "indices must be within [0, 100].")
    return np.array(
        np.floor([(n_sections - 1) * station / 100
                  for station in sorted(stations)]), dtype=int)


def build_snapshots(force_file: ForceFieldFile, config: SpectralConfig
                    ) -> Snapshots:
    """Prepare a loaded force field for analysis (no I/O).

    Rotates the forces into the frame of ``config`` and selects the
    components of ``config.field``.
    """
    data = force_file.data
    frame = config.frame_instance()
    components = select_components(
        config.field, transform_forces(frame, data.y, data.Fx, data.Fz,
                                       data.t))
    return Snapshots(config=config, force_file=force_file, frame=frame,
                     components=components,
                     station_idxs=station_indices(len(data.y),
                                                  config.stations))
