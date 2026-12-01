"""The simulation parameters that can be swept, and how they are named.

A sweep varies exactly one of wind speed, pitch angle or inclination angle
and keeps the other two fixed. This module is the one place that knows what a
sweep needs to say about a parameter: which attribute of
:class:`~viv_rom.config.CaseConfig` it is, how it is labelled on an axis and in
text, the prefix of the folder of one value (``u10``, ``p85``, ``i50``) and the
prefix of the command-line options that select a range of it
(``--u-start``, ``--pitch-start``, ``--incl-start``).

It depends on nothing else of the package, so every layer may import it.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class SweepParameter:
    """A parameter that can be swept.

    Attributes
    ----------
    name : str
        Attribute of :class:`~viv_rom.config.CaseConfig` (``"wind_speed"``,
        ``"pitch"``, ``"inclination"``).
    title : str
        The parameter in words, for texts.
    symbol : str
        Short name for table rows and log lines.
    unit : str
        Unit of the values.
    tag : str
        Prefix of the folder of one value (``"u"`` -> ``u10``).
    option : str
        Prefix of the range options of the command line
        (``"pitch"`` -> ``--pitch-start/--pitch-stop/--pitch-step``).
    """
    name: str
    title: str
    symbol: str
    unit: str
    tag: str
    option: str

    @property
    def label(self) -> str:
        """Axis label, e.g. ``"Wind speed [m/s]"``."""
        return f"{self.title.capitalize()} [{self.unit}]"

    def tag_of(self, value: float) -> str:
        """Folder name of one value, e.g. ``"u10"`` or ``"p85"``."""
        return f"{self.tag}{value:02g}"

    def describe(self, value: float) -> str:
        """One value in words, e.g. ``"U = 10 m/s"``."""
        return f"{self.symbol} = {value:g} {self.unit}"


_PARAMETERS = {p.name: p for p in (
    SweepParameter("wind_speed", "wind speed", "U", "m/s", "u", "u"),
    SweepParameter("pitch", "pitch angle", "pitch", "deg", "p", "pitch"),
    SweepParameter("inclination", "inclination angle", "inclination", "deg",
                   "i", "incl"),
)}

#: Names of the parameters that can be swept.
SWEEP_PARAMETERS = tuple(_PARAMETERS)

#: Axis label of each sweep parameter.
PARAMETER_LABELS = {name: p.label for name, p in _PARAMETERS.items()}


def sweep_parameter(name: str) -> SweepParameter:
    """The :class:`SweepParameter` called ``name``.

    Raises
    ------
    ValueError
        If ``name`` is not one of :data:`SWEEP_PARAMETERS`.
    """
    try:
        return _PARAMETERS[name]
    except KeyError:
        raise ValueError(f"Unknown sweep parameter {name!r} "
                         f"(use one of {SWEEP_PARAMETERS}).") from None


def parameter_label(parameter: str) -> str:
    """Axis label of a sweep parameter (the name itself if unknown)."""
    return PARAMETER_LABELS.get(parameter, parameter)


#: Decimals kept when a parameter value is canonicalised (absorbs the
#: round-off of ``start + i * step``).
_VALUE_DECIMALS = 9


def canonical_value(value: float) -> int | float:
    """A sweep value as ``int`` if it is a whole number, else as ``float``.

    Whole numbers stay integers (``85.0`` -> ``85``), fractional ones
    (``77.5``) are rounded to ``_VALUE_DECIMALS`` decimals, which removes the
    round-off of arithmetic such as ``75 + 5 * 0.5``.

    Raises
    ------
    ValueError
        If ``value`` is not a finite number.
    """
    if isinstance(value, (int, np.integer)):
        return int(value)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Parameter values must be finite, got {value!r}.")
    number = round(number, _VALUE_DECIMALS)
    return int(number) if number.is_integer() else number


def values_array(values: Iterable[float]) -> np.ndarray:
    """Array of sweep values: integer dtype if all are whole numbers (as
    before), float otherwise."""
    canonical = [canonical_value(v) for v in values]
    if all(isinstance(v, int) for v in canonical):
        return np.array(canonical, dtype=int)
    return np.array(canonical, dtype=float)


def number(text: str) -> int | float:
    """Command-line type of a parameter value: ``"10"`` -> 10, ``"77.5"`` ->
    77.5."""
    try:
        return canonical_value(float(text))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid number: {text!r}") from None


def value_range(parameter: str, start: float, stop: float, step: float = 1
                ) -> list[int | float]:
    """Inclusive range ``start, start+step, ... <= stop`` (``step > 0``).

    The values may be fractional (``75, 77.5, 80`` for step 2.5); whole
    numbers are returned as ``int`` (see :func:`canonical_value`).
    """
    title = sweep_parameter(parameter).title
    if step <= 0:
        raise ValueError(f"The {title} step must be positive, got {step}.")
    if stop < start:
        raise ValueError(f"The {title} stop ({stop}) is below the start "
                         f"({start}).")
    n = int(math.floor((stop - start) / step + 1e-9)) + 1
    return [canonical_value(start + i * step) for i in range(n)]


@dataclass(frozen=True)
class Sweep:
    """One varying parameter and the values it takes.

    All other parameters stay at the value of the case they are applied to.
    """
    parameter: str
    values: tuple[int | float, ...]

    def __post_init__(self):
        sweep_parameter(self.parameter)
        object.__setattr__(self, "values",
                           tuple(canonical_value(v) for v in self.values))
        if not self.values:
            raise ValueError(f"No {self.spec.title} values to sweep over.")

    @property
    def spec(self) -> SweepParameter:
        return sweep_parameter(self.parameter)
