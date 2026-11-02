"""Wind-speed sweep: dominant response frequency vs. U (lock-in diagram).

Only the numerics are here. Where the force field of a wind speed comes from
and which force frame applies at that speed are handed in as functions, so
this module knows neither the run configuration nor the files (see
:func:`viv_rom.spectral.analysis.sweep_of` for the wiring used by a run).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from viv_rom.domain.data import ForceFieldFile
from viv_rom.domain.frames import ForceFrame, transform_forces
from viv_rom.spectral.core import integrate_over_span, peak_frequency

logger = logging.getLogger(__name__)

#: A response counts as locked to the forcing if its dominant frequency is
#: within this fraction of the forcing frequency.
LOCKED_RTOL = 0.05


@dataclass(frozen=True, eq=False)
class SweepResult:
    """Dominant frequency of the span-integrated force per wind speed.

    Attributes
    ----------
    wind_speeds : ndarray, shape (n_found,)
        Wind speeds [m/s] for which a file was loaded.
    f_dom : ndarray, shape (n_found,)
        Dominant frequency [Hz] of the total force at each wind speed.
    """
    wind_speeds: np.ndarray
    f_dom: np.ndarray

    def locked(self, f_forcing: float, rtol: float = LOCKED_RTOL
               ) -> np.ndarray:
        """Wind speeds whose dominant frequency is within ``rtol * f_forcing``
        of the forcing frequency."""
        return np.abs(self.f_dom - f_forcing) < rtol * f_forcing

    def summary_lines(self, f_forcing: float) -> list[str]:
        """One line per wind speed (the report adds the heading)."""
        if len(self.wind_speeds) == 0:
            return ["  No files found for the requested sweep. "
                    "Skipping sweep plot."]
        return [f"  U = {U:5.1f} m/s : f_dom = {f:.4f} Hz "
                f"({f / f_forcing:.2f} x forcing)"
                + ("  <-- locked to forcing" if locked else "")
                for U, f, locked in zip(self.wind_speeds, self.f_dom,
                                        self.locked(f_forcing))]


def frequency_sweep(wind_speeds: Iterable[int],
                    load: Callable[[int], ForceFieldFile],
                    frame_at: Callable[[int], ForceFrame], component: str,
                    nperseg: int | None = None, noverlap: int | None = None
                    ) -> SweepResult:
    """Dominant frequency of the span-integrated force for each wind speed.

    Parameters
    ----------
    wind_speeds : iterable of int
        Wind speeds [m/s] to include; those without a file are skipped.
    load : callable(wind_speed) -> ForceFieldFile
        Supplies the force field of one wind speed; raises
        ``FileNotFoundError`` if there is none.
    frame_at : callable(wind_speed) -> ForceFrame
        The force frame for one wind speed (frames may depend on it, e.g.
        the relative-inflow frame).
    component : str
        Key of the frame component that is integrated and analysed.
    nperseg, noverlap : int, optional
        Welch settings, see :func:`~viv_rom.spectral.core.compute_psd`.
    """
    found: list[int] = []
    f_dom: list[float] = []

    for wind_speed in wind_speeds:
        try:
            ff = load(wind_speed)
        except FileNotFoundError as err:
            # np.loadtxt raises FileNotFoundError without .filename set; the
            # path is then only available from the message.
            name = Path(err.filename or str(err).removesuffix(" not found.")
                        ).name
            logger.info("  [sweep] skipping U = %s m/s. file not found (%s)",
                        wind_speed, name)
            continue

        data = ff.data
        component_field = transform_forces(frame_at(wind_speed), data.y,
                                           data.Fx, data.Fz,
                                           data.t)[component]
        total = integrate_over_span(data.y, component_field)
        found.append(wind_speed)
        f_dom.append(peak_frequency(total, data.t[1] - data.t[0], nperseg,
                                    noverlap))

    return SweepResult(np.array(found, dtype=float), np.array(f_dom))
