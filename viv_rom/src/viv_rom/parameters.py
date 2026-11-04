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

from dataclasses import dataclass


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


def value_range(parameter: str, start: int, stop: int, step: int = 1
                ) -> list[int]:
    """Inclusive range ``start, start+step, ... <= stop`` (``step > 0``)."""
    title = sweep_parameter(parameter).title
    if step <= 0:
        raise ValueError(f"The {title} step must be positive, got {step}.")
    if stop < start:
        raise ValueError(f"The {title} stop ({stop}) is below the start "
                         f"({start}).")
    return list(range(start, stop + 1, step))


@dataclass(frozen=True)
class Sweep:
    """One varying parameter and the values it takes.

    All other parameters stay at the value of the case they are applied to.
    """
    parameter: str
    values: tuple[int, ...]

    def __post_init__(self):
        sweep_parameter(self.parameter)
        object.__setattr__(self, "values", tuple(self.values))
        if not self.values:
            raise ValueError(f"No {self.spec.title} values to sweep over.")

    @property
    def spec(self) -> SweepParameter:
        return sweep_parameter(self.parameter)
