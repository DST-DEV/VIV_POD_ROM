"""Configuration shared by all analysis methods."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from viv_rom.domain.blade import DEFAULT_BLADE_FILE
from viv_rom.domain.frames import ForceFrame, make_frame
from viv_rom.domain.motion import FIRST_EDGEWISE_MODE, ForcedMotion

_CASE_RE = re.compile(r"^a(?P<amplitude>\d+|\d+.\d+)_p(?P<pitch>\d+|\d+.\d+)"
                      r"_i(?P<incl>\d+|\d+.\d+)$")


def parse_case(case: str) -> dict[str, float]:
    """Parse a case code such as ``"a01_p85_i50"`` into its parameters."""
    m = _CASE_RE.match(case)
    if m is None:
        raise ValueError(f"Invalid case code {case!r}; expected the form "
                         "'a01_p85_i50'.")
    return {"amplitude": float(m["amplitude"]), "pitch": float(m["pitch"]),
            "inclination": float(m["incl"])}


@dataclass
class CaseConfig:
    """Which CFD case to load and how to trim it.

    Method-specific configs (``PODConfig``, ``SpectralConfig``, ...) extend
    this.

    Attributes
    ----------
    data_dir : Path
        Folder containing the ``.1HY`` (and optionally ``.1work``) files.
    amplitude, pitch, inclination : int or float
        Case parameters, as encoded in the file name (``a01_p85_i50`` ->
        1, 85, 50; fractional values such as 77.5 are fine).
    wind_speed : int | float
        Free-stream wind speed [m/s] to analyse.
    file_pattern : str
        File pattern (naming scheme). See file_patterns of
        :attr:`viv_rom.io.cfd.cfd_reader.FILE_PATTERNS`.
    n_skip : int
        Rows dropped as initial transient (200 rows is one full period).
        Mutually exclusive with ``n_skip_cycles``.
    n_last : int or None
        Rows kept after ``n_skip``. ``None`` keeps everything (recommended:
        several periods, so lock-in / beating behaviour is visible).
    n_skip_cycles : int or None
        Full motion cycles dropped as initial transient, counted from the
        start of the file (which is assumed to start at the beginning of a
        cycle). One cycle is ``1 / (f_forcing * dt)`` rows. ``None`` (the
        default) skips no cycles. Giving both this and a non-zero ``n_skip``
        raises a ``ValueError``.
    whole_cycles : bool
        Crop the loaded data to a whole number of motion cycles (default),
        so that an incomplete cycle cannot bias the mean or the energy
        integrals: after ``n_skip`` / ``n_skip_cycles``, the incomplete
        cycle at the end is dropped; with ``n_last``, the last ``n_last``
        rows are taken from that and the incomplete cycle at their start is
        dropped. One cycle is ``1 / (f_forcing * dt)`` rows, so ``f_forcing``
        has to match the simulation (a period that is not a whole number of
        rows is reported). Fails if less than one whole cycle is left;
        ``False`` keeps the rows as they are.
    y_root : float or None
        Blade root diameter [m]. Only spanwise stations with y larger or equal
        than this value are considered. If None, consider all spanwise
        positions.
    y_root : float or None
        Blade tip diameter [m]. Only spanwise stations with y smaller or equal
        than this value are considered. If None, consider all spanwise
        positions.
    f_forcing : float
        Prescribed excitation frequency [Hz].
    motion : ForcedMotion
        Prescribed motion shapes (direction/velocity along the span).
    motion_amplitude : float or None
        Motion amplitude factor ``A`` used wherever the prescribed velocity
        enters (power, energy injection, work weighting). ``None`` uses
        ``float(amplitude)`` (case a01 -> A = 1.0).
    blade_file : Path
        windIO ``.yaml`` description of the blade (chord, twist), used by
        the ``inflow`` frame. Default ``data/IEA_10MW/IEA-10-198-RWT.yaml``.
    frame : str or ForceFrame
        Coordinate frame the sectional forces are rotated into before they
        are analysed (see :mod:`viv_rom.domain.frames`):

        ``"blade"`` (default): the blade-root frame of the CFD, ``Fx``
        (edgewise) / ``Fz`` (flapwise).
        ``"motion"``: along / normal to the local direction of the forced
        motion, ``F_par`` / ``F_perp``.
        ``"inflow"``: along / normal to the free stream, ``F_D`` / ``F_L``
        (uses the case's pitch and inclination).
        ``"rel_inflow"``: along / normal to the inflow relative to the moving
        section, ``F_D,rel`` / ``F_L,rel`` (depends on span and time; also
        uses the wind speed, the motion amplitude and the forcing frequency).
        Or a :class:`~viv_rom.domain.frames.ForceFrame` instance (then fixed:
        it does not follow a sweep of the pitch, ...).

        A method that does not support every frame says so; its config
        refuses the others.
    """
    data_dir: Path = Path("./data/p85i50_a1p00_usweep")
    amplitude: int | float = 1
    pitch: int | float = 85
    inclination: int | float = 50
    wind_speed: int | float = 10.0
    file_pattern: str = "piau"
    n_skip: int = 0
    n_last: int | None = None
    n_skip_cycles: int | None = None
    whole_cycles: bool = True
    y_root: float | None = 2.8
    y_tip: float | None = 98.9
    f_forcing: float = 0.67
    motion: ForcedMotion = field(default=FIRST_EDGEWISE_MODE, repr=False)
    motion_amplitude: float | None = None
    blade_file: Path = DEFAULT_BLADE_FILE
    frame: str | ForceFrame = "blade"

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        self.blade_file = Path(self.blade_file)
        if self.n_skip_cycles is not None:
            if self.n_skip:
                raise ValueError(
                    "n_skip and n_skip_cycles cannot both be given: skip "
                    "either rows or whole motion cycles.")
            if self.n_skip_cycles < 0:
                raise ValueError("n_skip_cycles must be >= 0, got "
                                 f"{self.n_skip_cycles}.")
        self.frame_instance()       # fail early on an unknown frame name

    @classmethod
    def from_case(cls, case: str, **kwargs):
        """Build a config from a case code, e.g. ``"a01_p85_i50"``."""
        return cls(**parse_case(case), **kwargs)

    @property
    def effective_motion_amplitude(self) -> float:
        return (float(self.amplitude) if self.motion_amplitude is None
                else self.motion_amplitude)

    def frame_instance(self) -> ForceFrame:
        """The configured force frame as an object.

        A frame given by name is built for this case (its pitch,
        inclination, wind speed, ...), so it follows a parameter sweep.
        """
        if isinstance(self.frame, str):
            return make_frame(self.frame, self.motion, pitch=self.pitch,
                              inclination=self.inclination,
                              blade_file=self.blade_file,
                              wind_speed=self.wind_speed,
                              amplitude=self.effective_motion_amplitude,
                              f_forcing=self.f_forcing)
        return self.frame

    @property
    def frame_name(self) -> str:
        """Name of the configured frame."""
        return self.frame if isinstance(self.frame, str) else self.frame.name

    @property
    def case(self) -> str:
        return (f"a{self.amplitude:.1f}_p{self.pitch:.2f}"
                f"_i{self.inclination:.2f}")

    def masked_case(self, parameter: str | None) -> str:
        """Case code with the swept ``parameter`` replaced by ``XX``.

        ``"pitch"`` -> ``a01_pXX_i50``, ``"inclination"`` -> ``a01_p85_iXX``.
        Wind speed is not part of the code, so ``"wind_speed"`` (or ``None``)
        gives :attr:`case`.
        """
        pitch = "XX" if parameter == "pitch" else f"{self.pitch:02g}"
        incl = ("XX" if parameter == "inclination"
                else f"{self.inclination:02g}")
        return f"a{self.amplitude:02g}_p{pitch}_i{incl}"

    def output_dir_for(self, method: str) -> Path:
        """Default output folder: ``results/<case>_u<speed>/<method>``."""
        return Path("results") / f"{self.data_dir.stem}" \
            / f"{self.case}_u{self.wind_speed:02.2f}" / method
