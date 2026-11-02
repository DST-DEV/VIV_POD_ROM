"""A simulation prepared for decomposition.

:class:`Snapshots` is the raw (physical) snapshot matrix of one simulation
together with the per-point scaling of the configured normalisation. Nothing
is centred or decomposed here, so the same snapshots can feed the POD of the
single simulation (:mod:`viv_rom.pod.analysis`) or a basis fitted over many
(:mod:`viv_rom.gpod`).

Where the force field comes from is a parameter: loading functions take a
``loader`` (``PODConfig -> ForceFieldFile``, default
:func:`viv_rom.loading.load_case`, which reads the ``.1HY`` files);
:func:`build_snapshots` prepares an already loaded one without any I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from viv_rom.domain.data import ForceFieldFile
from viv_rom.pod.config import PODConfig
from viv_rom.pod.core import FieldInfo, build_field_matrix
from viv_rom.pod.energy_injection import work_alignment_weights
from viv_rom.pod.normalization import FieldScaling, NormalizationContext

#: Reads the force field selected by a case config. Raises
#: ``FileNotFoundError`` if there is none.
CaseLoader = Callable[[PODConfig], ForceFieldFile]


@dataclass(frozen=True, eq=False)
class Snapshots:
    """One simulation prepared for decomposition.

    Attributes
    ----------
    config : PODConfig
        Config of this simulation.
    force_file : ForceFieldFile
        The loaded force field (cropped like ``field``).
    field : ndarray, shape (n_points, n_t)
        Raw snapshot matrix in physical units (N/m).
    field_info : FieldInfo
        Layout of ``field`` (single component or combined Fx/Fz).
    scaling : FieldScaling
        Per-point normalisation of this case (identity if none).
    """
    config: PODConfig
    force_file: ForceFieldFile
    field: np.ndarray
    field_info: FieldInfo
    scaling: FieldScaling

    @property
    def y(self) -> np.ndarray:
        return self.force_file.data.y

    @property
    def t(self) -> np.ndarray:
        return self.force_file.data.t

    @property
    def n_points(self) -> int:
        return self.field.shape[0]

    @property
    def n_t(self) -> int:
        return self.field.shape[1]

    @property
    def scaled(self) -> np.ndarray:
        """Normalised (not yet centred) snapshot matrix."""
        return self.scaling.apply(self.field)

    def work_weights(self) -> np.ndarray:
        """Weights ``w`` with ``w @ mode`` = work factor of a normalised-space
        mode (see :func:`viv_rom.pod.energy_injection.work_alignment_weights`
        ). Used to orient the modes."""
        return work_alignment_weights(self.y, self.config.motion,
                                      self.field_info, self.scaling.factors)


def build_snapshots(force_file: ForceFieldFile, config: PODConfig
                    ) -> Snapshots:
    """Prepare a loaded force field for decomposition (no I/O).

    Builds the snapshot matrix of ``config.field`` and the per-point scaling
    of ``config``'s normalisation (with the wind speed of ``force_file``).
    """
    data = force_file.data
    field, field_info = build_field_matrix(Fx=data.Fx, Fz=data.Fz,
                                           mode=config.field)
    context = NormalizationContext.from_config(config, data.y,
                                               force_file.wind_speed)
    scaling = FieldScaling.from_normalizers(config.normalizers(), context,
                                            field_info)
    return Snapshots(config=config, force_file=force_file, field=field,
                     field_info=field_info, scaling=scaling)
