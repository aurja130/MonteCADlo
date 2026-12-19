"""Built-in material library (PNNL-15870 Rev. 2) and enriched-uranium helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

from montecadlo.core.model import Component, Material
from montecadlo.core.nuclides import atomic_mass, element_mass


@dataclass(frozen=True)
class LibraryMaterial:
    key: str
    name: str
    number: int  # PNNL-15870 material number
    density: float  # g/cm3
    weight_fractions: dict[str, float]  # element (or printed isotope, e.g. U235) -> weight fraction
    thermal: tuple[str, ...] = ()


@cache
def library() -> dict[str, LibraryMaterial]:
    """Library entries keyed by ``key``, in file order."""
    data = json.loads(files("montecadlo").joinpath("data/materials.json").read_text("utf-8"))
    return {
        m["key"]: LibraryMaterial(
            key=m["key"],
            name=m["name"],
            number=m["number"],
            density=m["density"],
            weight_fractions=m["weight_fractions"],
            thermal=tuple(m.get("thermal", ())),
        )
        for m in data["materials"]
    }


def to_material(entry: LibraryMaterial, name: str | None = None) -> Material:
    """A new model material (weight fractions, g/cm3) from a library entry."""
    return Material(
        name=name or entry.name,
        density=entry.density,
        fraction_type="wo",
        components=[Component(name=k, fraction=v) for k, v in entry.weight_fractions.items()],
        thermal=list(entry.thermal),
    )


def uranium_weight_fractions(enrichment_wt_pct: float) -> dict[str, float]:
    """U234/U235/U236/U238 weight fractions of uranium enriched to ``enrichment_wt_pct`` wt% U235.

    Uses the ORNL correlations applied by SCALE's material processor for enriched uranium
    (SCALE manual, Standard Composition Library): w234 = 0.007731·e^1.0837, w236 = 0.0046·e,
    w235 = e, w238 = 100 − the rest (all in wt%).
    """
    e = enrichment_wt_pct
    if not 0 < e <= 100:
        raise ValueError(f"enrichment must be in (0, 100] wt%, got {e}")
    w234 = 0.007731 * e**1.0837
    w236 = 0.0046 * e
    w238 = 100.0 - e - w234 - w236
    if w238 < 0:
        raise ValueError(f"enrichment {e} wt% leaves no room for U238 in the correlation")
    return {"U234": w234 / 100, "U235": e / 100, "U236": w236 / 100, "U238": w238 / 100}


def uo2(enrichment_wt_pct: float, density: float = 10.4, name: str | None = None) -> Material:
    """UO2 fuel (weight fractions) at the given U235 enrichment; O is natural oxygen."""
    wu = uranium_weight_fractions(enrichment_wt_pct)
    m_u = 1.0 / sum(w / atomic_mass(iso) for iso, w in wu.items())
    m_o2 = 2.0 * element_mass("O")
    u_frac = m_u / (m_u + m_o2)
    return Material(
        name=name or f"UO2 {enrichment_wt_pct:g} wt%",
        density=density,
        fraction_type="wo",
        components=[Component(name=iso, fraction=w * u_frac) for iso, w in wu.items()]
        + [Component(name="O", fraction=1.0 - u_frac)],
    )
