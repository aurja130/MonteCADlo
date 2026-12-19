"""Nuclide/element names (GNDS style: ``U235``, ``Am242_m1``, ``O``) and natural data."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any

_NAME = re.compile(r"^([A-Z][a-z]?)(\d{1,3})?(?:_m(\d))?$")


@dataclass(frozen=True)
class NuclideName:
    symbol: str
    z: int
    a: int | None  # None: natural element
    m: int = 0

    @property
    def is_element(self) -> bool:
        return self.a is None


@cache
def _data() -> dict[str, Any]:
    return json.loads(files("montecadlo").joinpath("data/nuclides.json").read_text("utf-8"))


def parse_name(name: str) -> NuclideName:
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"invalid nuclide/element name {name!r} (use e.g. U235, Am242_m1, O)")
    symbol, a, meta = m.groups()
    z = _data()["atomic_number"].get(symbol)
    if z is None:
        raise ValueError(f"unknown element {symbol!r}")
    if a is None and meta:
        raise ValueError(f"{name!r}: metastable state needs a mass number")
    return NuclideName(symbol, z, int(a) if a else None, int(meta or 0))


def natural_isotopes(element: str) -> dict[str, float]:
    """Natural abundances (atom fractions) of an element's isotopes."""
    iso = _data()["natural_abundance"].get(element)
    if not iso:
        raise ValueError(f"no natural isotopic composition for {element!r}")
    return iso


def atomic_mass(nuclide: str) -> float:
    """Atomic mass in u (metastable states use the ground-state mass)."""
    key = nuclide.split("_m")[0].lower()
    try:
        return _data()["atomic_mass"][key]
    except KeyError:
        raise ValueError(f"no atomic mass for {nuclide!r}") from None


def element_mass(element: str) -> float:
    return sum(f * atomic_mass(n) for n, f in natural_isotopes(element).items())


def expand_element(element: str, fraction: float, fraction_type: str) -> list[tuple[str, float]]:
    """Split a natural element into isotopes, preserving atom ("ao") or weight ("wo") fraction."""
    iso = natural_isotopes(element)
    if fraction_type == "ao":
        return [(n, fraction * a) for n, a in iso.items()]
    total = element_mass(element)
    return [(n, fraction * a * atomic_mass(n) / total) for n, a in iso.items()]
