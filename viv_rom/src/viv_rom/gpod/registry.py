"""A minimal named registry for pluggable strategies.

The same pattern as :func:`viv_rom.pod.normalization.register_normalizer`,
written once for the several places of the global POD that need it
(centering, case weighting, figures). A new variant is added by registering
it; the code that looks variants up by name does not change.
"""
from __future__ import annotations

from typing import Callable, Generic, Iterator, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """``name -> entry`` mapping filled with a decorator.

    Parameters
    ----------
    kind : str
        What the entries are (used in error messages), e.g. ``"centering"``.
    """

    def __init__(self, kind: str):
        self.kind = kind
        self._entries: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        """Decorator storing the decorated object under ``name``."""
        def decorator(entry: T) -> T:
            self.add(name, entry)
            return entry
        return decorator

    def add(self, name: str, entry: T) -> None:
        if name in self._entries:
            raise ValueError(f"{self.kind.capitalize()} {name!r} is already "
                             "registered.")
        self._entries[name] = entry

    def get(self, name: str) -> T:
        try:
            return self._entries[name]
        except KeyError:
            raise ValueError(f"Unknown {self.kind} {name!r} "
                             f"(use one of {self.names()}).") from None

    def names(self) -> tuple[str, ...]:
        """Registered names in registration order."""
        return tuple(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)
