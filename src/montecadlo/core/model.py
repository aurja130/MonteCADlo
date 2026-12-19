"""The model: surfaces, materials, cells, universes, lattices, groups, parameters.

All cross references are by ``uid``. Names are for humans; export IDs are
assigned at export time unless pinned via ``Entity.id``.
"""

from __future__ import annotations

import colorsys
import secrets
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TypeVar

from .expr import Expr, Resolver
from .region import Region, surfaces_in
from .surfaces import BOUNDARY_TYPES, KINDS

FILL_KINDS = ("void", "material", "universe", "lattice")
DENSITY_UNITS = ("g/cm3", "atom/b-cm")
FRACTION_TYPES = ("ao", "wo")

RGB = tuple[int, int, int]
E = TypeVar("E", bound="Entity")


def new_uid() -> str:
    return secrets.token_hex(4)


def default_color(uid: str) -> RGB:
    """Deterministic, well-spread colour per entity (golden-ratio hue walk)."""
    hue = (int(uid, 16) * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.55, 0.92)
    return round(r * 255), round(g * 255), round(b * 255)


@dataclass(eq=False, kw_only=True)
class Entity:
    name: str
    uid: str = field(default_factory=new_uid)
    id: int | None = None  # pinned export ID
    visible: bool = True  # view state only; never affects export
    color: RGB | None = None

    @property
    def display_color(self) -> RGB:
        return self.color or default_color(self.uid)


@dataclass(eq=False, kw_only=True)
class Surface(Entity):
    kind: str
    coeffs: dict[str, Expr] = field(default_factory=dict)
    boundary: str = "transmission"

    def __post_init__(self) -> None:
        spec = KINDS[self.kind]
        unknown = set(self.coeffs) - set(spec.params)
        if unknown:
            raise ValueError(f"{self.kind} has no coefficients {sorted(unknown)}")
        # canonical order = the kind's parameter order (exporters rely on it)
        self.coeffs = {p: self.coeffs.get(p, d) for p, d in zip(spec.params, spec.defaults)}
        if self.boundary not in BOUNDARY_TYPES:
            raise ValueError(f"unknown boundary type {self.boundary!r}")


@dataclass(kw_only=True)
class Component:
    """A nuclide (``U235``, ``Am242_m1``) or natural element (``O``) with its fraction."""

    name: str
    fraction: Expr


@dataclass(eq=False, kw_only=True)
class Material(Entity):
    density: Expr
    density_units: str = "g/cm3"
    fraction_type: str = "ao"
    components: list[Component] = field(default_factory=list)
    temperature: Expr | None = None  # K
    thermal: list[str] = field(default_factory=list)  # generic S(a,b) names, e.g. "H_in_H2O"
    depletable: bool = False
    volume: Expr | None = None  # cm³, total over all cells it fills (Serpent vol, OpenMC volume)


@dataclass(eq=False, kw_only=True)
class Cell(Entity):
    region: Region | None = None  # None: everywhere in its universe
    fill_kind: str = "void"
    fill: str | None = None  # material / universe / lattice uid
    temperature: Expr | None = None
    # Fill transformation (universe/lattice fills only), see core.transform:
    # the filled universe is rotated by ``rotation`` (degrees about x, y, z), then translated.
    translation: tuple[Expr, Expr, Expr] | None = None
    rotation: tuple[Expr, Expr, Expr] | None = None


@dataclass(eq=False, kw_only=True)
class Universe(Entity):
    cells: list[str] = field(default_factory=list)


@dataclass(eq=False, kw_only=True)
class RectLattice(Entity):
    """2D rectangular lattice, infinite in z. ``universes[iy][ix]``, row 0 at the bottom.

    ``outer`` fills every position beyond the array (None: undefined there).
    """

    lower_left: tuple[Expr, Expr] = (0.0, 0.0)
    pitch: tuple[Expr, Expr] = (1.0, 1.0)
    universes: list[list[str]] = field(default_factory=list)
    outer: str | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """(nx, ny)"""
        return (len(self.universes[0]) if self.universes else 0), len(self.universes)

    def all_universes(self) -> Iterator[str]:
        for row in self.universes:
            yield from row
        if self.outer:
            yield self.outer

    def structure_errors(self) -> list[str]:
        nx = self.shape[0]
        if nx == 0 or any(len(row) != nx for row in self.universes):
            return [f"lattice {self.name!r} is empty or ragged"]
        return []


HEX_ORIENTATIONS = ("y", "x")


@dataclass(eq=False, kw_only=True)
class HexLattice(Entity):
    """2D hexagonal lattice, infinite in z, in OpenMC's ring layout (see ``core.hexgrid``).

    ``rings[0]`` is the outermost ring; ring k (from the centre) holds 6k universes, the
    centre ring one. ``outer`` fills everything beyond the rings (None: undefined there).
    """

    center: tuple[Expr, Expr] = (0.0, 0.0)
    pitch: Expr = 1.0  # centre-to-centre (flat-to-flat) distance
    orientation: str = "y"  # "y": two faces perpendicular to y; "x": perpendicular to x
    rings: list[list[str]] = field(default_factory=list)
    outer: str | None = None

    @property
    def num_rings(self) -> int:
        return len(self.rings)

    def all_universes(self) -> Iterator[str]:
        for ring in self.rings:
            yield from ring
        if self.outer:
            yield self.outer

    def structure_errors(self) -> list[str]:
        errors = []
        if self.orientation not in HEX_ORIENTATIONS:
            errors.append(f"lattice {self.name!r}: orientation must be 'x' or 'y'")
        n = len(self.rings)
        if n == 0:
            errors.append(f"lattice {self.name!r} has no rings")
        for i, ring in enumerate(self.rings):
            k = n - 1 - i
            want = 6 * k if k else 1
            if len(ring) != want:
                errors.append(f"lattice {self.name!r}: ring {i} (outermost = 0) needs {want} "
                              f"universes, has {len(ring)}")
        return errors


Lattice = RectLattice | HexLattice


@dataclass(eq=False, kw_only=True)
class Group(Entity):
    """Organizational compound entity; members are uids of any kind, including groups."""

    members: list[str] = field(default_factory=list)


@dataclass(kw_only=True)
class RunSettings:
    particles: int = 10000
    batches: int = 60
    inactive: int = 20
    # Initial source: a point, or a box (x0, y0, z0, x1, y1, z1) restricted to fissionable material.
    source_point: tuple[Expr, Expr, Expr] = (0.0, 0.0, 0.0)
    source_box: tuple[Expr, Expr, Expr, Expr, Expr, Expr] | None = None


@dataclass(eq=False, kw_only=True)
class Model:
    name: str = "Untitled"
    parameters: dict[str, Expr] = field(default_factory=dict)
    surfaces: dict[str, Surface] = field(default_factory=dict)
    materials: dict[str, Material] = field(default_factory=dict)
    cells: dict[str, Cell] = field(default_factory=dict)
    universes: dict[str, Universe] = field(default_factory=dict)
    lattices: dict[str, Lattice] = field(default_factory=dict)
    groups: dict[str, Group] = field(default_factory=dict)
    root: str = ""
    settings: RunSettings = field(default_factory=RunSettings)

    def __post_init__(self) -> None:
        if not self.root:
            root = Universe(name="root")
            self.universes[root.uid] = root
            self.root = root.uid

    # -- lookup -----------------------------------------------------------------

    def collections(self) -> dict[str, dict[str, Entity]]:
        return {
            "surface": self.surfaces, "material": self.materials, "cell": self.cells,  # type: ignore[dict-item]
            "universe": self.universes, "lattice": self.lattices, "group": self.groups,
        }

    def kind_of(self, uid: str) -> str:
        for kind, coll in self.collections().items():
            if uid in coll:
                return kind
        raise KeyError(uid)

    def get(self, uid: str) -> Entity:
        for coll in self.collections().values():
            if uid in coll:
                return coll[uid]
        raise KeyError(uid)

    def find(self, kind: str, name: str) -> Entity:
        """Entity of ``kind`` by name (or uid). Raises KeyError if missing or ambiguous."""
        coll = self.collections()[kind]
        if name in coll:
            return coll[name]
        hits = [e for e in coll.values() if e.name == name]
        if len(hits) != 1:
            raise KeyError(f"{'ambiguous' if hits else 'no'} {kind} named {name!r}")
        return hits[0]

    def surface_uid(self, name: str) -> str:
        return self.find("surface", name).uid

    def resolver(self) -> Resolver:
        return Resolver(self.parameters)

    def universe_of(self, cell_uid: str) -> Universe:
        for u in self.universes.values():
            if cell_uid in u.cells:
                return u
        raise KeyError(f"cell {cell_uid} belongs to no universe")

    def group_of(self, uid: str) -> Group | None:
        return next((g for g in self.groups.values() if uid in g.members), None)

    # -- mutation -----------------------------------------------------------------

    def add(self, entity: E, universe: str | None = None, group: str | None = None) -> E:
        coll = self.collections()[_kind_name(entity)]
        coll[entity.uid] = entity
        if isinstance(entity, Cell):
            self.universes[universe or self.root].cells.append(entity.uid)
        if group:
            self.groups[group].members.append(entity.uid)
        return entity

    def references(self, uid: str) -> list[Entity]:
        """Entities whose definition refers to ``uid`` (group membership excluded)."""
        refs: list[Entity] = []
        for c in self.cells.values():
            if c.fill == uid or uid in set(surfaces_in(c.region)):
                refs.append(c)
        for u in self.universes.values():
            if uid in u.cells:
                refs.append(u)
        for lat in self.lattices.values():
            if uid in set(lat.all_universes()):
                refs.append(lat)
        return refs

    def remove(self, uid: str) -> None:
        """Remove an entity that nothing references (cells leave their universe)."""
        kind = self.kind_of(uid)
        blocking = [r for r in self.references(uid) if not (kind == "cell" and isinstance(r, Universe))]
        if blocking:
            names = ", ".join(r.name for r in blocking[:5])
            raise ValueError(f"{self.get(uid).name!r} is used by {names}")
        if uid == self.root:
            raise ValueError("cannot remove the root universe")
        if kind == "group":
            parent = self.group_of(uid)
            # children move up to the parent group (or become top-level)
            if parent:
                parent.members.extend(self.groups[uid].members)
        for u in self.universes.values():
            if uid in u.cells:
                u.cells.remove(uid)
        for g in self.groups.values():
            if uid in g.members:
                g.members.remove(uid)
        del self.collections()[kind][uid]

    # -- queries ------------------------------------------------------------------

    def hidden_closure(self) -> tuple[set[str], set[str]]:
        """(hidden cell uids, hidden surface uids) after applying every visibility toggle.

        A cell is hidden if it, its material, its universe, any universe/lattice
        on the way down from a hidden filled cell, or any ancestor group is hidden.
        """
        hidden: set[str] = {e.uid for coll in self.collections().values() for e in coll.values()
                            if not e.visible}

        def mark_group(g: Group) -> None:
            for m in g.members:
                hidden.add(m)
                if m in self.groups:
                    mark_group(self.groups[m])

        for g in list(self.groups.values()):
            if g.uid in hidden:
                mark_group(g)

        hidden_cells: set[str] = set()
        seen: set[str] = set()

        def hide_universe(u_uid: str) -> None:
            if u_uid in seen:
                return
            seen.add(u_uid)
            for c in self.universes[u_uid].cells:
                hide_cell(c)

        def hide_cell(c_uid: str) -> None:
            hidden_cells.add(c_uid)
            cell = self.cells[c_uid]
            if cell.fill_kind == "universe" and cell.fill:
                hide_universe(cell.fill)
            elif cell.fill_kind == "lattice" and cell.fill:
                for u in self.lattices[cell.fill].all_universes():
                    hide_universe(u)

        for uid in hidden:
            if uid in self.universes:
                hide_universe(uid)
            elif uid in self.lattices:
                for u in self.lattices[uid].all_universes():
                    hide_universe(u)
            elif uid in self.cells:
                hide_cell(uid)
        for c in self.cells.values():
            if c.fill_kind == "material" and c.fill in hidden:
                hidden_cells.add(c.uid)
        return hidden_cells, {s for s in hidden if s in self.surfaces}

    def universe_children(self, u_uid: str) -> Iterator[str]:
        """Universes directly filled into cells of ``u_uid`` (via fills or lattices)."""
        for c_uid in self.universes[u_uid].cells:
            cell = self.cells[c_uid]
            if cell.fill_kind == "universe" and cell.fill:
                yield cell.fill
            elif cell.fill_kind == "lattice" and cell.fill:
                yield from self.lattices[cell.fill].all_universes()

    def validate(self) -> list[str]:
        """Structural errors that make the model unusable (empty list if fine)."""
        errors: list[str] = []
        owner: dict[str, str] = {}
        for u in self.universes.values():
            for c in u.cells:
                if c not in self.cells:
                    errors.append(f"universe {u.name!r} lists missing cell {c}")
                elif c in owner:
                    errors.append(f"cell {self.cells[c].name!r} is in two universes")
                owner[c] = u.uid
        for c in self.cells.values():
            if c.uid not in owner:
                errors.append(f"cell {c.name!r} belongs to no universe")
            for s in surfaces_in(c.region):
                if s not in self.surfaces:
                    errors.append(f"cell {c.name!r} references missing surface {s}")
            target = {"material": self.materials, "universe": self.universes,
                      "lattice": self.lattices}.get(c.fill_kind)
            if c.fill_kind not in FILL_KINDS:
                errors.append(f"cell {c.name!r}: unknown fill kind {c.fill_kind!r}")
            elif target is not None and c.fill not in target:
                errors.append(f"cell {c.name!r}: fill {c.fill_kind} {c.fill} does not exist")
            if (c.translation or c.rotation) and c.fill_kind not in ("universe", "lattice"):
                errors.append(f"cell {c.name!r}: only universe/lattice fills can be transformed")
        for lat in self.lattices.values():
            errors += lat.structure_errors()
            for u in lat.all_universes():
                if u not in self.universes:
                    errors.append(f"lattice {lat.name!r} references missing universe {u}")
        if self.root not in self.universes:
            errors.append("root universe missing")
        if errors:
            return errors
        # cycles in universe nesting
        state: dict[str, int] = {}

        def dfs(u: str) -> bool:
            state[u] = 1
            for child in self.universe_children(u):
                if state.get(child) == 1 or (child not in state and dfs(child)):
                    errors.append(f"universe {self.universes[child].name!r} contains itself")
                    return True
            state[u] = 2
            return False

        dfs(self.root)
        return errors


def _kind_name(entity: Entity) -> str:
    return {Surface: "surface", Material: "material", Cell: "cell", Universe: "universe",
            RectLattice: "lattice", HexLattice: "lattice", Group: "group"}[type(entity)]
