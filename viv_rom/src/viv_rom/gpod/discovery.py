"""Finding out which simulations of a sweep exist.

The data folder holds one ``.1HY`` file per simulation, named after its
parameters (see :mod:`viv_rom.io.cfd.cfd_reader`). A sweep over "all
simulations that match the fixed parameters" is the set of values of the
swept parameter for which that file exists.
"""
from __future__ import annotations

import dataclasses
from typing import Iterable

from viv_rom.loading import case_file_path
from viv_rom.parameters import sweep_parameter
from viv_rom.pod.config import PODConfig

#: Values that are tried for each swept parameter (whole numbers; pass
#: ``candidates`` to look for fractional ones such as 77.5).
DEFAULT_CANDIDATES = {"wind_speed": range(1, 61),
                      "pitch": range(0, 181),
                      "inclination": range(0, 181)}


def discover_values(base: PODConfig, parameter: str,
                    candidates: Iterable[int | float] | None = None
                    ) -> tuple[int | float, ...]:
    """Values of ``parameter`` for which a data file exists.

    Parameters
    ----------
    base : PODConfig
        Data folder, file naming and the fixed parameters; its own value of
        ``parameter`` is ignored.
    parameter : {"wind_speed", "pitch", "inclination"}
        The swept parameter.
    candidates : iterable of int or float, optional
        Values to try (default: :data:`DEFAULT_CANDIDATES`).

    Returns
    -------
    tuple of int or float
        The values that were found, ascending.

    Raises
    ------
    FileNotFoundError
        If the data folder does not exist.
    """
    sweep_parameter(parameter)
    if not base.data_dir.is_dir():
        raise FileNotFoundError(f"Data directory {base.data_dir} does not "
                                "exist.")
    if candidates is None:
        candidates = DEFAULT_CANDIDATES[parameter]
    return tuple(sorted(
        v for v in candidates
        if case_file_path(dataclasses.replace(base, **{parameter: v})
                          ).is_file()))
