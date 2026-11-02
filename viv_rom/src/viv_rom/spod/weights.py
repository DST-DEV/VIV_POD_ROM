"""Inner products ("weights") that define the energy SPOD optimises.

SPOD maximises the energy ``x^H W x`` captured by each mode, so ``W`` decides
what "energy" means. It is a strategy: a small object returning the diagonal
of ``W`` for a given field layout. The default integrates over the span
(``sum_j w_j |x_j|^2 ~ integral |F|^2 dy``), which makes the result
independent of how the 100 sections happen to be distributed.

Adding a weighting (Open/Closed; the registry is the shared
:class:`~viv_rom.registry.Registry`)::

    @register_inner_product("root_heavy")
    class RootHeavy:
        name = "root_heavy"
        def weights(self, y, field_info):
            return field_info.layout(w(y), w(y))
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from viv_rom.pod.core import FieldInfo
from viv_rom.pod.energy_injection import trapezoid_weights
from viv_rom.registry import Registry


@runtime_checkable
class InnerProduct(Protocol):
    """Strategy interface: the diagonal weights of the energy norm."""

    name: str

    def weights(self, y: np.ndarray, field_info: FieldInfo) -> np.ndarray:
        """Positive weights, shape ``(n_points,)``."""
        ...


_INNER_PRODUCTS: Registry = Registry("weighting")


def register_inner_product(name: str):
    """Class decorator registering a no-argument factory under ``name``."""
    return _INNER_PRODUCTS.register(name)


def available_inner_products() -> tuple[str, ...]:
    """Names accepted by :func:`make_inner_product` / ``SPODConfig``."""
    return _INNER_PRODUCTS.names()


def make_inner_product(name: str) -> InnerProduct:
    """Instantiate a registered inner product."""
    return _INNER_PRODUCTS.get(name)()


@register_inner_product("span")
@dataclass(frozen=True)
class SpanwiseIntegral:
    """Trapezoid quadrature weights: energy is ``integral |F|^2 dy``."""
    name: str = "span"

    def weights(self, y, field_info):
        q = trapezoid_weights(y)
        return field_info.layout(q, q)


@register_inner_product("identity")
@dataclass(frozen=True)
class Identity:
    """Plain sum over the sections (the weighting of the POD module)."""
    name: str = "identity"

    def weights(self, y, field_info):
        ones = np.ones(len(y))
        return field_info.layout(ones, ones)
