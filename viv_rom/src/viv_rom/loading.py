"""Loading of CFD force fields for a configured case."""
from __future__ import annotations

from typing import Callable

from viv_rom.config import CaseConfig
from viv_rom.domain.data import ForceFieldFile
from viv_rom.io.cfd.cfd_reader import HyReader, FILE_PATTERNS

#: Reads the force field selected by the config of a method (any
#: :class:`CaseConfig`). Raises ``FileNotFoundError`` if there is none.
#: Every ``analyse`` / ``run`` takes one (default :func:`load_case`).
CaseLoader = Callable[[CaseConfig], ForceFieldFile]


def load_case(config: CaseConfig, wind_speed: int | None = None
              ) -> ForceFieldFile:
    """Read the force field selected by ``config``.

    Parameters
    ----------
    config : CaseConfig
        Case selection and trimming (``n_skip``, ``n_last``).
    wind_speed : int, optional
        Override ``config.wind_speed`` (used by wind-speed sweeps).

    Raises
    ------
    FileNotFoundError
        If the file for the requested parameters does not exist.
    """
    reader = HyReader(data_dir=config.data_dir,
                      file_pattern=FILE_PATTERNS[config.file_pattern])
    return reader.retrieve_force_field(
        amplitude=config.amplitude, pitch=config.pitch,
        inclination=config.inclination,
        wind_speed=config.wind_speed if wind_speed is None else wind_speed,
        n_skip=config.n_skip, n_last=config.n_last, y_root=config.y_root)
