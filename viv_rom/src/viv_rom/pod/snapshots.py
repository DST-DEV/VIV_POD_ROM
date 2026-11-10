"""A simulation prepared for decomposition.

:class:`Snapshots` is the raw (physical) snapshot matrix of one simulation
together with the per-point scaling of the configured normalisation. Nothing
is centred or decomposed here, so the same snapshots can feed the POD of the
single simulation (:mod:`viv_rom.pod.analysis`) or a basis fitted over many
(:mod:`viv_rom.gpod`).

The snapshot matrix is expressed in the force frame of the config
(``config.frame``: the blade-root frame of the CFD by default, or the motion-
or inflow-aligned frames of :mod:`viv_rom.domain.frames`), so the POD finds
the structures of those components. Everything that relates the field to the
motion (the work weights, the prescribed velocity) is given in the same frame.

Where the force field comes from is a parameter: loading functions take a
``loader`` (``PODConfig -> ForceFieldFile``, default
:func:`viv_rom.loading.load_case`, which reads the ``.1HY`` files);
:func:`build_snapshots` prepares an already loaded one without any I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from viv_rom.domain.data import ForceFieldFile, ForceFileView
from viv_rom.domain.frames import (ForceFrame, frame_modeshapes,
                                   frame_velocity, transform_forces)
from viv_rom.loading import CaseLoader
from viv_rom.pod.core import FieldInfo, build_field_matrix
from viv_rom.pod.energy_injection import work_alignment_weights
from viv_rom.pod.normalization import (ContextSettings, FieldScaling,
                                       NormalizationContext, Normalizer)

__all__ = ["CaseLoader", "SnapshotSettings", "Snapshots", "build_snapshots"]


class SnapshotSettings(ContextSettings, Protocol):
    """What preparing snapshots reads from a run configuration: the frame,
    the field selection and the normalisation (``PODConfig``, ``SPODConfig``,
    ...)."""
    field: str

    def normalizers(self) -> tuple[Normalizer, ...]: ...


@dataclass(frozen=True, eq=False)
class Snapshots(ForceFileView):
    """One simulation prepared for decomposition.

    Attributes
    ----------
    config : SnapshotSettings
        Config of this simulation (any method whose config has the field
        selection and normalisation of :class:`SnapshotSettings`).
    force_file : ForceFieldFile
        The loaded force field (cropped like ``field``).
    field : ndarray, shape (n_points, n_t)
        Raw snapshot matrix in physical units (N/m), in the components of
        ``frame``.
    field_info : FieldInfo
        Layout of ``field`` (single component or both components combined).
    scaling : FieldScaling
        Per-point normalisation of this case (identity if none).
    frame : ForceFrame
        Frame the forces were rotated into (``config.frame`` built for this
        case).
    """
    config: SnapshotSettings
    force_file: ForceFieldFile
    field: np.ndarray
    field_info: FieldInfo
    scaling: FieldScaling
    frame: ForceFrame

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

    def section_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        """Prescribed section velocity in the components of the frame of
        ``field``, each of shape ``(n_sections, n_t)``.

        Pairs with ``field`` in the sectional power ``p = F_1 v_1 + F_2 v_2``
        (see :func:`viv_rom.domain.frames.frame_velocity`).
        """
        cfg = self.config
        return frame_velocity(self.frame, cfg.motion, self.y, self.t,
                              cfg.effective_motion_amplitude,
                              2 * np.pi * cfg.f_forcing)

    def work_weights(self) -> np.ndarray:
        """Weights ``w`` with ``w @ mode`` = work factor of a normalised-space
        mode (see :func:`viv_rom.pod.energy_injection.work_alignment_weights`
        ). Used to orient the modes."""
        cfg = self.config
        shapes = frame_modeshapes(self.frame, cfg.motion, self.y,
                                  cfg.f_forcing)
        return work_alignment_weights(self.y, cfg.motion, self.field_info,
                                      self.scaling.factors, shapes=shapes)


def build_snapshots(force_file: ForceFieldFile, config: SnapshotSettings
                    ) -> Snapshots:
    """Prepare a loaded force field for decomposition (no I/O).

    Rotates the forces into the frame of ``config`` and builds the snapshot
    matrix of ``config.field`` and the per-point scaling of ``config``'s
    normalisation (with the wind speed of ``force_file``).
    """
    data = force_file.data
    frame = config.frame_instance()
    components = transform_forces(frame, data.y, data.Fx, data.Fz, data.t)
    keys = tuple(frame.labels)
    field, field_info = build_field_matrix(
        components[keys[0]], components[keys[1]], config.field, keys=keys,
        labels=tuple(frame.labels.values()))
    context = NormalizationContext.from_config(config, data.y,
                                               force_file.wind_speed, frame)
    scaling = FieldScaling.from_normalizers(config.normalizers(), context,
                                            field_info)
    return Snapshots(config=config, force_file=force_file, field=field,
                     field_info=field_info, scaling=scaling, frame=frame)
