"""Exporter interface and shared helpers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal, Protocol

from ..core.expr import ExprError, Resolver
from ..core.model import Entity, Model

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


PROFILES: dict[str, DataProfile] = {
    "endfb71": DataProfile(
        name="endfb71",
        description="ENDF/B-VII.1 (Serpent .03c = 300 K); OpenMC uses its cross_sections.xml",
        serpent_thermal={"H_in_H2O": ("lwj3.00t", "1001"), "H_in_D2O": ("hwj3.00t", "1002"),
                         "D_in_D2O": ("hwj3.00t", "1002"), "C_in_graphite": ("grj3.00t", "6000")},
        serpent_natural=frozenset({"C"}),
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
        for s in model.surfaces.values():
            for v in s.coeffs.values():
                r(v)
        for m in model.materials.values():
            r(m.density)
            for c in m.components:
                r(c.fraction)
    except ExprError as exc:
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
        for row in model.lattices[lat].universes:
            for u in row:
                visit_universe(u)
        order.append(("lattice", lat))

    visit_universe(model.root)
    return order


def unreachable_issues(model: Model, order: list[tuple[str, str]]) -> list[Issue]:
    reachable = {uid for _, uid in order}
    return [Issue("warning", f"universe {u.name!r} is not used by the geometry; not exported", u.uid)
            for u in model.universes.values() if u.uid not in reachable]


def num(v: float) -> str:
    """Shortest decimal for ``v`` rounded to 12 significant digits (hides float noise)."""
    return repr(float(f"{v:.12g}"))
