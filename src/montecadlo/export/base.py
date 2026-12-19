"""Exporter interface and shared helpers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal, Protocol

from ..core import hexgrid
from ..core.expr import ExprError, Resolver
from ..core.geometry import Geometry, GeometryError
from ..core.model import Entity, HexLattice, Model
from ..core.region import Halfspace, Intersection, Region, Union, without_complements

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Issue:
    severity: Severity
    message: str
    uid: str | None = None

    def __str__(self) -> str:
        return f"{self.severity}: {self.message}"


@dataclass
class ExportResult:
    files: dict[str, str] = field(default_factory=dict)  # file name -> contents
    issues: list[Issue] = field(default_factory=list)
    ids: dict[str, int] = field(default_factory=dict)  # uid -> exported numeric ID
    names: dict[str, str] = field(default_factory=dict)  # uid -> exported name

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)


@dataclass(frozen=True)
class DataProfile:
    """Code-specific nuclear data naming, chosen at export time."""

    name: str
    description: str
    serpent_suffix: str = ".03c"
    # generic S(a,b) name -> (Serpent library, ZA of the bound nuclide in Serpent "moder")
    serpent_thermal: dict[str, tuple[str, str]] = field(default_factory=dict)
    # elements written as natural ZA (Z*1000) instead of being expanded into isotopes
    serpent_natural: frozenset[str] = frozenset()
    serpent_acelib: str | None = None  # None: rely on SERPENT_ACELIB
    openmc_thermal_prefix: str = "c_"
    mcnp_suffix: str = ".80c"
    mcnp_thermal: dict[str, str] = field(default_factory=dict)  # generic S(a,b) -> MT table
    mcnp_natural: frozenset[str] = frozenset()


PROFILES: dict[str, DataProfile] = {
    "endfb71": DataProfile(
        name="endfb71",
        description="ENDF/B-VII.1 (Serpent .03c = 300 K, MCNP .80c = 293.6 K); "
                    "OpenMC uses its cross_sections.xml",
        serpent_thermal={"H_in_H2O": ("lwj3.00t", "1001"), "H_in_D2O": ("hwj3.00t", "1002"),
                         "D_in_D2O": ("hwj3.00t", "1002"), "C_in_graphite": ("grj3.00t", "6000")},
        serpent_natural=frozenset({"C"}),
        mcnp_thermal={"H_in_H2O": "lwtr.20t", "D_in_D2O": "hwtr.20t",
                      "C_in_graphite": "grph.20t"},
        mcnp_natural=frozenset({"C"}),
    ),
}
DEFAULT_PROFILE = PROFILES["endfb71"]


class Exporter(Protocol):
    key: str
    label: str

    def export(self, model: Model, profile: DataProfile = DEFAULT_PROFILE) -> ExportResult: ...


def assign_ids(entities: Iterable[Entity], result: ExportResult) -> dict[str, int]:
    """Pinned IDs are kept; the rest get the lowest free positive integers, in order."""
    entities = list(entities)
    used: set[int] = set()
    ids: dict[str, int] = {}
    for e in entities:
        if e.id is not None:
            if e.id in used:
                result.issues.append(Issue("error", f"duplicate pinned ID {e.id} ({e.name!r})", e.uid))
            used.add(e.id)
            ids[e.uid] = e.id
    nxt = 1
    for e in entities:
        if e.uid not in ids:
            while nxt in used:
                nxt += 1
            ids[e.uid] = nxt
            used.add(nxt)
    result.ids.update(ids)
    return ids


class NameTable:
    """Unique, code-safe identifiers derived from user names."""

    def __init__(self, pattern: str = r"[^A-Za-z0-9_]", reserved: Iterable[str] = ()):
        self._bad = re.compile(pattern)
        self._used: set[str] = set(reserved)
        self.names: dict[str, str] = {}

    def __call__(self, e: Entity) -> str:
        if e.uid not in self.names:
            base = self._bad.sub("_", e.name) or "x"
            name, n = base, 1
            while name in self._used:
                n += 1
                name = f"{base}_{n}"
            self._used.add(name)
            self.names[e.uid] = name
        return self.names[e.uid]


def prepare(model: Model, result: ExportResult) -> Resolver | None:
    """Validate the model and resolve parameters; None (with issues added) if unusable."""
    for err in model.validate():
        result.issues.append(Issue("error", err))
    if not result.ok:
        return None
    try:
        r = model.resolver()
        Geometry(model)  # resolves surfaces, lattices and fill transforms
        for m in model.materials.values():
            for v in (m.density, m.temperature, m.volume, *(c.fraction for c in m.components)):
                if v is not None:
                    r(v)
        for c in model.cells.values():
            if c.temperature is not None:
                r(c.temperature)
        st = model.settings
        for v in (*st.source_point, *(st.source_box or ())):
            r(v)
    except (ExprError, GeometryError, ArithmeticError) as exc:
        result.issues.append(Issue("error", str(exc)))
        return None
    return r


def definition_order(model: Model) -> list[tuple[str, str]]:
    """Universes and lattices reachable from the root, dependencies first."""
    order: list[tuple[str, str]] = []
    seen: set[str] = set()

    def visit_universe(u: str) -> None:
        if u in seen:
            return
        seen.add(u)
        for c in model.universes[u].cells:
            cell = model.cells[c]
            if cell.fill_kind == "universe" and cell.fill:
                visit_universe(cell.fill)
            elif cell.fill_kind == "lattice" and cell.fill:
                visit_lattice(cell.fill)
        order.append(("universe", u))

    def visit_lattice(lat: str) -> None:
        if lat in seen:
            return
        seen.add(lat)
        for u in model.lattices[lat].all_universes():
            visit_universe(u)
        order.append(("lattice", lat))

    visit_universe(model.root)
    return order


def unreachable_issues(model: Model, order: list[tuple[str, str]]) -> list[Issue]:
    reachable = {uid for _, uid in order}
    return [Issue("warning", f"universe {u.name!r} is not used by the geometry; not exported", u.uid)
            for u in model.universes.values() if u.uid not in reachable]


def csg_text(node: Region, name: dict[str, str], nested: bool = False) -> str:
    """MCNP/Serpent region syntax: '-s' inside, 's' outside, space = and, ':' = or.

    Complements must be removed first (:func:`~montecadlo.core.region.without_complements`).
    Intersection binds tighter than union; nested unions are parenthesized.
    """
    match node:
        case Halfspace(surface=s, positive=p):
            return name[s] if p else "-" + name[s]
        case Intersection(nodes=nodes):
            return " ".join(csg_text(c, name, True) for c in nodes)
        case Union(nodes=nodes):
            text = " : ".join(csg_text(c, name, True) for c in nodes)
            return f"({text})" if nested else text
    raise TypeError(node)


def halfspaces(node: Region | None) -> Iterable[Halfspace]:
    """Half-spaces of a complement-free region."""
    match node:
        case Halfspace():
            yield node
        case Intersection(nodes=nodes) | Union(nodes=nodes):
            for c in nodes:
                yield from halfspaces(c)


def boundary_halfspaces(model: Model, code: str, issues: list[Issue]) -> list[Halfspace]:
    """Inside half-space of each boundary-condition surface, from the side root cells use.

    Codes that need an explicit outside region (Serpent ``outside`` cells, MCNP graveyard)
    take the union of the opposite half-spaces as the outside.
    """
    senses: dict[str, set[bool]] = {}
    for c_uid in model.universes[model.root].cells:
        region = model.cells[c_uid].region
        if region is not None:
            for hs in halfspaces(without_complements(region)):
                senses.setdefault(hs.surface, set()).add(hs.positive)
    inner: list[Halfspace] = []
    for s in model.surfaces.values():
        if s.boundary == "transmission":
            continue
        used = senses.get(s.uid, set())
        if not used:
            issues.append(Issue("warning", f"surface {s.name!r} has a boundary condition but "
                                f"no root-universe cell uses it; {code} ignores it", s.uid))
        elif len(used) > 1:
            issues.append(Issue("error", f"surface {s.name!r}: root cells use both sides of it, "
                                "so it cannot be the outer boundary", s.uid))
        else:
            inner.append(Halfspace(s.uid, next(iter(used))))
    return inner


def hex_layout(lat: HexLattice) -> dict[tuple[int, int], str]:
    """Axial coordinates (see ``core.hexgrid``) -> universe uid for every ring element."""
    layout: dict[tuple[int, int], str] = {}
    for cells, uids in zip(hexgrid.ring_positions(lat.num_rings), lat.rings):
        layout.update(zip(cells, uids))
    return layout


def num(v: float) -> str:
    """Shortest decimal for ``v`` rounded to 12 significant digits (hides float noise)."""
    return repr(float(f"{v:.12g}") + 0.0)  # + 0.0 turns -0.0 into 0.0
