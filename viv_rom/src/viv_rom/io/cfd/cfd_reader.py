"""Utilities for reading ``.1HY`` force field files.

This module provides the :class:`HyReader` class for loading sectional force
data from ``.1HY`` files corresponding to a given set of simulation parameters.

The reader gets passed a naming convention upon instantiation containing
``amp``, ``pitch``, ``incl``, and ``speed`` which denote the forced motion
oscillation amplitude, pitch angle, inclination angle, and wind speed,
respectively.

The loaded data are returned as :class:`ForceFieldData` and
:class:`ForceFieldFile` dataclasses defined in ``viv_rom.domain.data``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from viv_rom.domain.data import ForceFieldFile, ForceFieldData


FILE_PATTERN_APIU = "a{amp:02g}_p{pitch:02g}_i{incl:02g}_u{speed:g}"
FILE_PATTERN_PIAU = "p{pitch:.2f}i{incl:02.2f}a{amp:1.2f}u{speed:.2f}"

FILE_PATTERNS = {"apiu": FILE_PATTERN_APIU,
                 "piau": FILE_PATTERN_PIAU}

logger = logging.getLogger(__name__)

#: Relative tolerance within which a forcing period counts as a whole number
#: of samples (absorbs the round-off of the time column of the files).
_SAMPLES_PER_CYCLE_RTOL = 1e-3


def rows_per_cycle(t: np.ndarray, f_forcing: float) -> float:
    """Number of rows of one motion cycle, ``1 / (f_forcing * dt)``.

    Parameters
    ----------
    t : ndarray
        Time column of the whole file [s]; its mean step gives the sampling
        interval (robust against the round-off of the file).
    f_forcing : float
        Motion (forcing) frequency [Hz].

    Notes
    -----
    A forcing period that is not a whole number of rows (within
    ``_SAMPLES_PER_CYCLE_RTOL``) is reported: counts of cycles are then
    approximate (rounded to the nearest row). Check ``f_forcing``.
    """
    if len(t) < 2:
        raise ValueError("At least two rows are needed to convert motion "
                         "cycles into rows.")
    dt = float((t[-1] - t[0]) / (len(t) - 1))
    per_cycle = 1.0 / (f_forcing * dt)
    if abs(per_cycle - round(per_cycle)) <= _SAMPLES_PER_CYCLE_RTOL * \
            per_cycle:
        return float(round(per_cycle))
    logger.warning("  forcing period is %.3f rows (not an integer); skipping "
                   "or cropping to whole motion cycles is approximate "
                   "(f_forcing = %g Hz, dt = %.6g s).", per_cycle,
                   f_forcing, dt)
    return per_cycle


def rows_for_cycles(t: np.ndarray, n_cycles: int, f_forcing: float) -> int:
    """Number of rows that make up ``n_cycles`` motion cycles (see
    :func:`rows_per_cycle`)."""
    return int(round(n_cycles * rows_per_cycle(t, f_forcing)))


def whole_cycle_rows(n_rows: int, per_cycle: float) -> int:
    """Rows of the whole motion cycles that fit in ``n_rows`` rows."""
    n_cycles = int(np.floor(n_rows / per_cycle + 1e-9))
    return int(np.floor(n_cycles * per_cycle + 1e-9))


def available_file_patterns():
    return list(FILE_PATTERNS.keys())


class HyReader:
    def __init__(self, data_dir: Path, file_pattern: str = FILE_PATTERN_PIAU):
        """Initialize a ``.1HY`` file reader.

        Parameters
        ----------
        data_dir : pathlib.Path or str
            Directory containing the force field (``.1HY``) files. A string
            is converted to a :class:`pathlib.Path`.

        Raises
        ------
        TypeError
            If ``data_dir`` is not a :class:`pathlib.Path` or ``str``.
        OSError
            If ``data_dir`` does not exist or is not a directory.
        """
        if isinstance(data_dir, str):
            data_dir = Path(data_dir)
        elif not isinstance(data_dir, Path):
            raise TypeError("Expected a pathlib.Path object for parameter "
                            f"'data_dir', got '{type(data_dir).name}'.")

        if not data_dir.is_dir():
            raise OSError("Data directory does not exist.")

        self._data_dir = Path(data_dir)
        self._file_pattern = file_pattern

    @property
    def data_dir(self):
        return self._data_dir

    @property
    def file_pattern(self):
        return self._file_pattern

    def path_for(self, amplitude: float, pitch: float, inclination: float,
                 wind_speed: float) -> Path:
        """Path of the ``.1HY`` file of a simulation (it need not exist)."""
        file_name = self.file_pattern.format(amp=amplitude, pitch=pitch,
                                             incl=inclination,
                                             speed=wind_speed)
        return self.data_dir / (file_name + ".1HY")

    def retrieve_force_field(self, amplitude: float, pitch: float,
                             inclination: float, wind_speed: float,
                             n_skip: int = 0, n_last: None | int = None,
                             y_root: None | float = None,
                             y_tip: None | float = None,
                             n_skip_cycles: None | int = None,
                             f_forcing: None | float = None,
                             whole_cycles: bool = False
                             ) -> ForceFieldFile:
        """Retrieve a force field file given a simulation parameter set.

        amplitude : float
            Amplitude of the forced motion oscillation used in the
            simulation [m].
        pitch : float
            Pitch angle used in the simulation [deg].
        inclination : float
            Inclination angle used in the simulation [deg].
        wind_speed : float
            Wind speed used in the simulation [m/s].
        n_skip : int, optional
            Number of rows to skip at the beginning of the file. Default is 0.
        n_last : None | int, optional
            Number of rows to retain after ``n_skip``. If ``None``, all
            remaining rows are retained. Default is ``None``.
        y_root : None | float, optional
            Blade root diameter [m]. Only spanwise stations with y larger or
            equal than this value are kept. If None, keep all values.
            Default is None.
        y_root : None | float, optional
            Blade tip diameter [m]. Only spanwise stations with y smaller or
            equal than this value are kept. If None, keep all values.
            Default is None.
        n_skip_cycles : None | int, optional
            Number of full motion cycles to skip at the beginning of the
            file (the file is assumed to start at the beginning of a cycle).
            Needs ``f_forcing``. Cannot be combined with ``n_skip``.
            Default is None.
        f_forcing : None | float, optional
            Motion (forcing) frequency [Hz], to convert ``n_skip_cycles``
            and to crop to whole cycles into rows.
        whole_cycles : bool, optional
            Crop the data to a whole number of motion cycles (see
            :meth:`read_hy`). Needs ``f_forcing``. Default is False.

        Returns
        -------
        ForceFieldFile
            Force field corresponding to the requested simulation parameters.
            The returned dataclass contains the source file path, simulation
            metadata (amplitude, pitch, inclination, and wind speed), and the
            associated :class:`ForceFieldData`.
        """
        file_path = self.path_for(amplitude, pitch, inclination, wind_speed)
        data, n_skipped, n_cropped = self._read_hy(
            path=file_path, n_skip=n_skip, n_last=n_last, y_root=y_root,
            y_tip=y_tip, n_skip_cycles=n_skip_cycles, f_forcing=f_forcing,
            whole_cycles=whole_cycles)

        return ForceFieldFile(
            source_file=file_path,
            amplitude=amplitude,
            pitch=pitch,
            inclination=inclination,
            wind_speed=wind_speed,
            data=data,
            n_skipped=n_skipped,
            n_cropped=n_cropped
        )

    @staticmethod
    def read_hy(path: Path, n_skip: int = 0, n_last: None | int = None,
                y_root: None | float = None,
                y_tip: None | float = None,
                n_skip_cycles: None | int = None,
                f_forcing: None | float = None,
                whole_cycles: bool = False
                ) -> ForceFieldData:
        """Load a ``.1HY`` sectional-force file.

        Expected file layout:
        n_time rows x (2 + 4*n_sections) columns, whitespace separated,
        3 leading '#' comment lines.
            col 0         nstep
            col 1         time      [s]
            col 2 + 4*j   x[j]      [m]  spanwise station (constant in time)
            col 3 + 4*j   fx[j]     [N/m] sectional force, edgewise
            col 4 + 4*j   fy[j]     [N/m] unused
            col 5 + 4*j   fz[j]     [N/m] sectional force, flapwise

        Parameters
        ----------
        path : PurePath
            Path to the .1HY file
        n_skip : int, optional
            Number of rows to skip at the beginning of the file. Default is 0.
        n_last : None | int, optional
            Number or rows to keep after n_skip. If None, keep all rows.
            Default is None.
        y_root : None | float, optional
            Blade root diameter [m]. Only spanwise stations with y larger or
            equal than this value are kept. If None, keep all values.
            Default is None.
        y_root : None | float, optional
            Blade tip diameter [m]. Only spanwise stations with y smaller or
            equal than this value are kept. If None, keep all values.
            Default is None.
        n_skip_cycles : None | int, optional
            Number of full motion cycles to skip at the beginning of the
            file; the file is assumed to start at the beginning of a cycle.
            One cycle is ``1 / (f_forcing * dt)`` rows. Cannot be combined
            with ``n_skip``. Default is None.
        f_forcing : None | float, optional
            Motion (forcing) frequency [Hz]; required with ``n_skip_cycles``
            and ``whole_cycles``.
        whole_cycles : bool, optional
            Crop the data to a whole number of motion cycles, so that no
            incomplete cycle biases the mean or the energy integrals. After
            the rows skipped, the incomplete cycle at the end is dropped
            (the retained data then start at the beginning of a cycle if the
            skipped rows end on one). With ``n_last``, the last ``n_last``
            rows are taken from that and the incomplete cycle at their start
            is dropped, so the data still end at the end of a cycle. Default
            is False.

        Returns
        -------
        ForceFieldData:
            Force field data read from the provided ``.1HY`` file.
            The returned dataclass contains the time steps, spanwise section
            positions, edgewise sectional forces (Fx), and flapwise sectional
            forces (Fz).

        Raises
        ------
        ValueError
            If both ``n_skip`` and ``n_skip_cycles`` are given, if
            ``n_skip_cycles`` is negative or comes without ``f_forcing``, or
            if it skips the whole file; if ``whole_cycles`` comes without
            ``f_forcing`` or fewer than one whole cycle is left.
        """
        return HyReader._read_hy(
            path, n_skip=n_skip, n_last=n_last, y_root=y_root, y_tip=y_tip,
            n_skip_cycles=n_skip_cycles, f_forcing=f_forcing,
            whole_cycles=whole_cycles)[0]

    @staticmethod
    def _read_hy(path: Path, n_skip: int = 0, n_last: None | int = None,
                 y_root: None | float = None, y_tip: None | float = None,
                 n_skip_cycles: None | int = None,
                 f_forcing: None | float = None,
                 whole_cycles: bool = False
                 ) -> tuple[ForceFieldData, int, int]:
        """:meth:`read_hy`, also returning the index of the first row kept
        and the number of rows cropped to get whole cycles."""
        if not path.suffix == ".1HY":
            raise ValueError("Invalid file type. Expected a .HY file, not "
                             f"'{path.suffix}'.")
        if n_skip_cycles is not None:
            if n_skip:
                raise ValueError("n_skip and n_skip_cycles cannot both be "
                                 "given: skip either rows or whole motion "
                                 "cycles.")
            if n_skip_cycles < 0:
                raise ValueError("n_skip_cycles must be >= 0, got "
                                 f"{n_skip_cycles}.")
        if n_skip_cycles is not None or whole_cycles:
            what = "n_skip_cycles" if n_skip_cycles is not None \
                else "whole_cycles"
            if f_forcing is None or f_forcing <= 0:
                raise ValueError(f"{what} needs the forcing frequency "
                                 "f_forcing [Hz] (> 0).")

        data = np.loadtxt(path, comments="#")
        n_total = len(data)
        per_cycle = rows_per_cycle(data[:, 1], f_forcing) \
            if n_skip_cycles is not None or whole_cycles else None
        if n_skip_cycles is not None:
            n_skip = int(round(n_skip_cycles * per_cycle))
            if n_skip >= n_total:
                raise ValueError(
                    f"Skipping {n_skip_cycles} motion cycle(s) ({n_skip} "
                    f"rows) leaves nothing of {path.name} "
                    f"({n_total} rows).")

        # The retained rows are rows[start:stop] of the file: first the
        # rows skipped, then the last n_last of them, as without cropping;
        # ``n_uncropped`` is what that would keep.
        start, stop = int(n_skip), n_total
        if n_last:
            start = max(start, stop - n_last)
        n_uncropped = stop - start
        if whole_cycles:
            start, stop = int(n_skip), n_total
            stop = start + whole_cycle_rows(stop - start, per_cycle)
            if stop == start:
                raise ValueError(
                    f"{path.name} has less than one whole motion cycle "
                    f"({per_cycle:.1f} rows) after skipping {start} of its "
                    f"{n_total} rows; cannot crop to whole cycles (use "
                    "whole_cycles=False to keep the data as they are).")
            if n_last:
                start = max(start, stop - n_last)
                kept = whole_cycle_rows(stop - start, per_cycle)
                if kept == 0:
                    raise ValueError(
                        f"n_last = {n_last} rows is less than one motion "
                        f"cycle ({per_cycle:.1f} rows); cannot crop to whole "
                        "cycles (use whole_cycles=False).")
                start = stop - kept
        n_cropped = n_uncropped - (stop - start)
        data = data[start:stop]

        n_sections = (data.shape[1] - 2) // 4
        j = np.arange(n_sections)

        y = data[0, 2 + 4 * j]
        t = data[:, 1]
        Fx = data[:, 3 + 4 * j]
        Fz = data[:, 5 + 4 * j]

        if y_root:
            y_mask = y >= y_root
            y = y[y_mask]
            Fx = Fx[:, y_mask]
            Fz = Fz[:, y_mask]

        if y_tip:
            y_mask = y <= y_tip
            y = y[y_mask]
            Fx = Fx[:, y_mask]
            Fz = Fz[:, y_mask]

        return (ForceFieldData(y=y, t=t, Fx=Fx.T, Fz=Fz.T), int(start),
                int(n_cropped))
