"""A simulation prepared for SPOD.

The SPOD decomposes the same prepared snapshots as the POD: the raw
(physical) snapshot matrix of one simulation, the layout of its field and the
per-point scaling of the configured normalisation. They are therefore the
:class:`~viv_rom.pod.snapshots.Snapshots` of the POD, built by the same
function from any config that selects a field and a normalisation
(``SPODConfig`` does). Nothing is centred or estimated here.

Where the force field comes from is a parameter: loading functions take a
``loader`` (``SPODConfig -> ForceFieldFile``, default
:func:`viv_rom.loading.load_case`, which reads the ``.1HY`` files);
:func:`build_snapshots` prepares an already loaded one without any I/O.
"""
from __future__ import annotations

from viv_rom.pod.snapshots import (CaseLoader, SnapshotSettings, Snapshots,
                                   build_snapshots)

__all__ = ["CaseLoader", "SnapshotSettings", "Snapshots", "build_snapshots"]
