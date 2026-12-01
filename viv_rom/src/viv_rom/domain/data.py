from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(slots=True, frozen=True)
class ForceFieldData:
    """Container for data from a force field (.HY) file."""
    t: np.ndarray = field(doc="Time [s]")
    y: np.ndarray = field(doc="Spanwise blade section position [m] "
                          "(Measured in the blade root coordinate system).")
    Fx: np.ndarray = field(doc="Edgewise sectional force [N/m] "
                           "(Measured in the blade root coordinate system)."
                           "Shape (n_sections, n_steps)")
    Fz: np.ndarray = field(doc="Flapwise sectional force [N/m] "
                           "(Measured in the blade root coordinate system)."
                           "Shape (n_sections, n_steps)")


@dataclass(slots=True, frozen=True)
class ForceFieldFile:
    """Container for data and metadata of a force field (.HY) file."""
    source_file: Path
    amplitude: float = field(doc="Forced motion oscillation [m]")
    pitch: float = field(doc="Pitch angle of the blade [deg]")
    inclination: float = field(doc="Inclination angle of the blade [deg]")
    wind_speed: float = field(doc="Mean wind speed [m/s]")
    data: ForceFieldData = field(repr=False, compare=True)
    n_skipped: int | None = field(
        default=None, doc="Index in the file of the first row kept, i.e. "
        "the rows dropped from its start (initial transient, and any "
        "rows trimmed by ``n_last`` or the whole-cycle crop). The kept rows "
        "are ``n_skipped`` ... ``n_skipped + len(t) - 1`` of the file, which "
        "is how the solver ``*.1work`` file is aligned with them. ``None``: "
        "not known (data that did not come from a file).")
    n_cropped: int = field(
        default=0, doc="Rows dropped to get whole motion cycles (the "
        "incomplete cycle at the end, and, with ``n_last``, at the start).")


class ForceFileView:
    """Read-only views of the force field of ``self.force_file``.

    A mixin for every object that is built from one simulation (prepared
    snapshots and the results computed from them), so that all of them offer
    the same ``y``, ``t``, ``Fx`` and ``Fz`` without repeating them.
    """
    force_file: ForceFieldFile

    @property
    def y(self) -> np.ndarray:
        """Spanwise section positions [m]."""
        return self.force_file.data.y

    @property
    def t(self) -> np.ndarray:
        """Time [s]."""
        return self.force_file.data.t

    @property
    def Fx(self) -> np.ndarray:
        """Edgewise sectional force, shape ``(n_sections, n_steps)``."""
        return self.force_file.data.Fx

    @property
    def Fz(self) -> np.ndarray:
        """Flapwise sectional force, shape ``(n_sections, n_steps)``."""
        return self.force_file.data.Fz
