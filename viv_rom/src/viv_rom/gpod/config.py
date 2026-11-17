"""Configuration of a global POD run (one varying simulation parameter)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

from viv_rom.gpod.pooling import available_centerings, available_weightings
from viv_rom.parameters import (PARAMETER_LABELS, SWEEP_PARAMETERS,  # noqa: F401
                                parameter_label)
from viv_rom.pod.config import PODConfig
from viv_rom.pod.energy_injection import resolve_metrics
from viv_rom.pod.force_error import available_force_metrics


@dataclass
class GlobalPODConfig:
    """Which simulations to pool and how.

    The global snapshot matrix is the time-concatenation of the (scaled and
    centred) snapshot matrices of one simulation per value of ``parameter``,
    with every other parameter taken from ``base``.

    Attributes
    ----------
    base : PODConfig
        Template for every simulation: case code (amplitude, pitch,
        inclination), data folder, trimming, force frame and field
        selection, normalisation (applied *per case*, with that case's wind
        speed), energy and phase options. ``base.<parameter>`` is replaced by
        each of ``values``. A frame given by name (``base.frame``) is built
        for every simulation, so a frame that depends on the case (inflow,
        relative inflow) follows the swept parameter.
    parameter : {"wind_speed", "pitch", "inclination"}
        The varying parameter.
    values : sequence of int
        Values of ``parameter`` to pool (the files must exist; see
        ``skip_missing``).
    centering : str
        What is removed before the SVD. A name registered with
        :func:`~viv_rom.gpod.pooling.register_centering`; built in:

        ``"case"`` (default): every simulation's own temporal mean. The modes
        describe fluctuations only. The mean field has to be modelled
        separately.
        ``"global"``: one common mean (average of the case means). The
        case-to-case differences of the mean stay in the snapshots and
        occupy modes.
        ``"none"``: nothing is removed.
    weighting : str
        How much each simulation counts in the pooled covariance
        ``sum_c w_c D_c D_c^T``. A name registered with
        :func:`~viv_rom.gpod.pooling.register_weighting`; built in:

        ``"time_average"`` (default): ``w_c = 1/n_c``, so every simulation
        contributes its time-averaged covariance regardless of record
        length.
        ``"snapshots"``: ``w_c = 1``. Plain concatenation. Longer records
        weigh more.
        ``"unit_energy"``: ``w_c = 1/||D_c||^2``: Every simulation has the
        same total fluctuation energy (removes amplitude differences between
        cases that normalisation did not).

        The weights only select the basis. Projections and reconstructions
        of each case use its unweighted data.
    whole_periods : bool
        Crop every simulation to an integer number of forcing periods (the
        oldest samples of the retained window are dropped), so the mean and
        the energy integrals are not biased by a partial cycle.
    n_periods : int or None
        If given, keep exactly the last ``n_periods`` forcing periods of every
        simulation (all cases then have the same length). A case with fewer
        periods raises an error.
    n_skip_overrides : dict of {int: int}
        Per-value replacement of ``base.n_skip`` (initial transient rows),
        e.g. a longer transient at low wind speed.
    skip_missing : bool
        Skip values without a data file (reported in the result). If False,
        a missing file raises ``FileNotFoundError``.
    n_modes_keep : int or None
        Keep only this many leading modes of the basis. If None all modes are
        kept. Defaults to all.
    compute_local : bool
        Also decompose every simulation on its own (local POD) as the
        reference for the global basis: modes needed, energy-injection
        accuracy and the angles between the local subspaces.
    angle_modes : int
        Subspace dimension ``k`` for the principal angles between the local
        bases of neighbouring simulations and to the global basis.
    energy_max_modes : int or None
        Limit the number of modes used in the per-case energy-injection
        analysis. If None all modes are kept. Defaults to all.
    force_tolerance : float
        Accepted reconstruction error of the force fluctuation for the
        "modes required" comparison of the global basis with the local PODs;
        0.01 means 99 %.
    force_error_metrics : sequence of str
        The force errors that are compared with ``force_tolerance`` (see
        :mod:`viv_rom.pod.force_error`): ``"rms"``, the rms error of the
        field relative to the rms of the fluctuation, and ``"energy"``, the
        share of the fluctuation energy that is not captured. Every metric is
        evaluated in the normalised space and, if a normalisation is applied,
        in physical units as well. Empty: no force-error analysis.
    energy_comparison_metrics : sequence of str
        The energy-injection errors of that comparison (tolerance:
        ``base.energy_tolerance``): by default ``"rms"``, the rms over the
        span of the station errors of ``E(y)``, and ``"total"``, the error of
        the span-integrated energy injection. They are analysed in addition
        to ``base.energy_error_metrics``.
    """
    base: PODConfig = field(default_factory=PODConfig)
    parameter: str = "wind_speed"
    values: tuple[int, ...] = ()
    centering: str = "case"
    weighting: str = "time_average"
    whole_periods: bool = True
    n_periods: int | None = None
    n_skip_overrides: dict[int, int] = field(default_factory=dict)
    skip_missing: bool = True
    n_modes_keep: int | None = None
    compute_local: bool = True
    angle_modes: int = 4
    energy_max_modes: int | None = None
    force_tolerance: float = 0.01
    force_error_metrics: tuple[str, ...] = ("rms", "energy")
    energy_comparison_metrics: tuple[str, ...] = ("rms", "total")

    def __post_init__(self):
        if self.parameter not in SWEEP_PARAMETERS:
            raise ValueError(f"Unknown sweep parameter {self.parameter!r} "
                             f"(use one of {SWEEP_PARAMETERS}).")
        if self.centering not in available_centerings():
            raise ValueError(f"Unknown centering {self.centering!r} "
                             f"(use one of {available_centerings()}).")
        if self.weighting not in available_weightings():
            raise ValueError(f"Unknown weighting {self.weighting!r} "
                             f"(use one of {available_weightings()}).")
        values = []
        for v in self.values:
            if int(v) != v:
                raise ValueError(f"{self.parameter} values must be integers "
                                 "(they are part of the file name), "
                                 f"got {v!r}.")
            values.append(int(v))
        self.values = tuple(sorted(set(values)))
        if len(self.values) < 2:
            raise ValueError("A global POD needs at least two distinct "
                             f"{self.parameter} values, got {self.values}.")
        if self.n_periods is not None and self.n_periods < 1:
            raise ValueError("n_periods must be >= 1.")
        if self.n_modes_keep is not None and self.n_modes_keep < 1:
            raise ValueError("n_modes_keep must be >= 1.")
        if self.angle_modes < 1:
            raise ValueError("angle_modes must be >= 1.")
        if self.energy_max_modes is not None and self.energy_max_modes < 1:
            raise ValueError("energy_max_modes must be >= 1.")
        self.n_skip_overrides = {int(k): int(v)
                                 for k, v in self.n_skip_overrides.items()}
        if self.force_tolerance < 0:
            raise ValueError("force_tolerance must be non-negative.")
        self.force_error_metrics = tuple(self.force_error_metrics)
        for name in self.force_error_metrics:
            if name not in available_force_metrics():
                raise ValueError(f"Unknown force-error metric {name!r} "
                                 f"(use one of {available_force_metrics()}).")
        self.energy_comparison_metrics = tuple(self.energy_comparison_metrics)
        if self.energy_comparison_metrics:   # fail early on unknown names
            resolve_metrics(self.energy_comparison_metrics,
                            self.base.energy_error_reference)

    def case_config(self, value: int) -> PODConfig:
        """Config of the single simulation at ``parameter = value``."""
        changes = {self.parameter: int(value)}
        if int(value) in self.n_skip_overrides:
            changes["n_skip"] = self.n_skip_overrides[int(value)]
        return dataclasses.replace(self.base, **changes)

    @property
    def parameter_label(self) -> str:
        """Axis label of the varying parameter."""
        return parameter_label(self.parameter)

    @property
    def case_label(self) -> str:
        """Case code with the varying parameter masked, e.g. ``a01_p85_iXX``.

        The wind speed is not part of the case code, so a wind-speed sweep
        has the plain case code.
        """
        return self.base.masked_case(self.parameter)

    @property
    def default_output_dir(self) -> Path:
        """``results/<case_label>/gpod_<parameter>``; for a pitch or
        inclination sweep the (fixed) wind speed is part of the path
        (``results/a01_pXX_i50/u10/gpod_pitch``), like the other methods."""
        if self.parameter == "wind_speed":
            ws = "_uXX"
        else:
            ws = f"_u{self.base.wind_speed:02g}"
        path = Path("results") / f"{self.base.data_dir.stem}" \
            / (self.parameter + "_sweep") \
            / (self.case_label + ws)
        return path / f"gpod"
