"""Primitive generators: add the surfaces and cells of common shapes to a model in place.

Primitives are not a separate representation (PLAN decision 1): each function creates
ordinary surfaces and cells and returns what it created. Numeric arguments are ``Expr``
(numbers or parameter expressions); derived coefficients stay expressions when their
inputs are, so editing a parameter later still moves the primitive.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from itertools import pairwise

from .core.expr import Expr, Resolver, validate
from .core.model import FILL_KINDS, Cell, Model, Surface, Universe
from .core.region import Complement, Halfspace, Intersection, Region
from .core.surfaces import BOUNDARY_TYPES

AXES = ("x", "y", "z")
HEX_ORIENTATIONS = ("y", "x")


# -- argument checks --------------------------------------------------------------


def _num(r: Resolver, what: str, value: Expr) -> tuple[Expr, float]:
    """Normalized ``value`` and its current numeric value."""
    try:
        value = validate(value)
        return value, r(value)
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError(f"{what}: {exc}") from None


def _pair(r: Resolver, what: str, bounds: Sequence[Expr]) -> tuple[Expr, Expr]:
    if len(bounds) != 2:
        raise ValueError(f"{what} needs two values (low, high)")
    (lo, a), (hi, b) = _num(r, what, bounds[0]), _num(r, what, bounds[1])
    if not a < b:
        raise ValueError(f"{what}: low ({a:g}) must be below high ({b:g})")
    return lo, hi


def _positive(r: Resolver, what: str, value: Expr) -> Expr:
    value, v = _num(r, what, value)
    if not v > 0:
        raise ValueError(f"{what} must be positive, got {v:g}")
    return value


def _point(r: Resolver, what: str, values: Sequence[Expr], n: int) -> tuple[Expr, ...]:
    if len(values) != n:
        raise ValueError(f"{what} needs {n} values")
    return tuple(_num(r, what, v)[0] for v in values)


def _check_fill(model: Model, fill_kind: str, fill: str | None, universe: str | None) -> None:
    if fill_kind not in FILL_KINDS:
        raise ValueError(f"unknown fill kind {fill_kind!r}")
    if fill_kind == "void":
        return
    pool = {"material": model.materials, "universe": model.universes,
            "lattice": model.lattices}[fill_kind]
    if fill not in pool:
        raise ValueError(f"no {fill_kind} with uid {fill!r}")
    if fill_kind == "universe" and fill == universe:
        raise ValueError("a universe cannot contain itself")


def _begin(model: Model, name: str, boundary: str, fill_kind: str, fill: str | None,
           universe: str | None, carve_from: str | None) -> tuple[Resolver, str]:
    """Validate the common arguments before anything is added; (resolver, universe uid)."""
    if not name.strip():
        raise ValueError("a primitive needs a name")
    if boundary not in BOUNDARY_TYPES:
        raise ValueError(f"unknown boundary type {boundary!r}")
    u = universe or model.root
    if u not in model.universes:
        raise ValueError(f"no universe with uid {u!r}")
    _check_fill(model, fill_kind, fill, u)
    if carve_from is not None:
        if carve_from not in model.cells:
            raise ValueError(f"no cell with uid {carve_from!r} to carve from")
        if carve_from not in model.universes[u].cells:
            raise ValueError(f"cell {model.cells[carve_from].name!r} is not in the "
                             "primitive's universe")
    return model.resolver(), u


# -- model helpers ----------------------------------------------------------------


def _lin(terms: Sequence[tuple[float, Expr]]) -> Expr:
    """``sum(k * v)``: a number if every ``v`` is numeric, else an expression string."""
    const = sum(k * float(v) for k, v in terms if not isinstance(v, str))
    parts = [(k, v) for k, v in terms if isinstance(v, str) and k]
    if not parts:
        return const
    text = ""
    for k, v in parts:
        sign = "-" if k < 0 else "+"
        coef = "" if abs(k) == 1 else f"{abs(k)!r}*"
        text += f" {sign} {coef}({v})" if text else f"{'-' if k < 0 else ''}{coef}({v})"
    if const:
        text += f" {'-' if const < 0 else '+'} {abs(const)!r}"
    return text


def _surface(model: Model, base: str, kind: str, coeffs: dict[str, Expr],
             boundary: str = "transmission") -> Surface:
    """Add a surface named after ``base``, made unique and usable in region text."""
    base = re.sub(r"[^A-Za-z0-9_.]", "_", base)
    names = {s.name for s in model.surfaces.values()}
    name, i = base, 2
    while name in names:
        name, i = f"{base}_{i}", i + 1
    return model.add(Surface(name=name, kind=kind, coeffs=coeffs, boundary=boundary))


def _slab(model: Model, name: str, axis: str, bounds: tuple[Expr, Expr],
          boundary: str) -> list[Region]:
    """Region nodes ``+lo & -hi`` for two planes perpendicular to ``axis``."""
    key = f"{axis}0"
    lo = _surface(model, f"{name}_{axis}min", f"{axis}-plane", {key: bounds[0]}, boundary)
    hi = _surface(model, f"{name}_{axis}max", f"{axis}-plane", {key: bounds[1]}, boundary)
    return [Halfspace(lo.uid, True), Halfspace(hi.uid, False)]


def _add_cell(model: Model, name: str, nodes: list[Region], fill_kind: str, fill: str | None,
              universe: str, carve_from: str | None) -> Cell:
    """Cell ``name`` = intersection of ``nodes``, carved out of ``carve_from`` (arguments
    already checked by ``_begin``)."""
    region = nodes[0] if len(nodes) == 1 else Intersection(tuple(nodes))
    if carve_from is not None:
        host = model.cells[carve_from]
        hole = Complement(region)
        host.region = hole if host.region is None else Intersection((host.region, hole))
    return model.add(Cell(name=name, region=region, fill_kind=fill_kind,
                          fill=None if fill_kind == "void" else fill), universe=universe)


# -- primitives -------------------------------------------------------------------


def add_box(model: Model, name: str, x: Sequence[Expr], y: Sequence[Expr],
            z: Sequence[Expr] | None = None, *, fill_kind: str = "void", fill: str | None = None,
            universe: str | None = None, carve_from: str | None = None,
            boundary: str = "transmission") -> Cell:
    """Axis-aligned box ``x0<x<x1, y0<y<y1`` (and ``z0<z<z1``; infinite in z if ``z`` is None)."""
    r, u = _begin(model, name, boundary, fill_kind, fill, universe, carve_from)
    spans = [("x", _pair(r, "x", x)), ("y", _pair(r, "y", y))]
    if z is not None:
        spans.append(("z", _pair(r, "z", z)))
    nodes = [n for axis, b in spans for n in _slab(model, name, axis, b, boundary)]
    return _add_cell(model, name, nodes, fill_kind, fill, u, carve_from)


def add_cylinder(model: Model, name: str, axis: str = "z", center: Sequence[Expr] = (0.0, 0.0),
                 radius: Expr = 1.0, bounds: Sequence[Expr] | None = None, *,
                 fill_kind: str = "void", fill: str | None = None, universe: str | None = None,
                 carve_from: str | None = None, boundary: str = "transmission") -> Cell:
    """Cylinder along ``axis``; ``center`` is in the other two axes in x, y, z order
    (y, z for an x-cylinder). ``bounds`` caps it along the axis (None: infinite)."""
    r, u = _begin(model, name, boundary, fill_kind, fill, universe, carve_from)
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    u0, v0 = _point(r, "centre", center, 2)
    radius = _positive(r, "radius", radius)
    span = _pair(r, f"{axis} bounds", bounds) if bounds is not None else None
    k0, k1 = (a for a in AXES if a != axis)
    cyl = _surface(model, f"{name}_r", f"{axis}-cylinder",
                   {f"{k0}0": u0, f"{k1}0": v0, "r": radius}, boundary)
    nodes: list[Region] = [Halfspace(cyl.uid, False)]
    if span is not None:
        nodes += _slab(model, name, axis, span, boundary)
    return _add_cell(model, name, nodes, fill_kind, fill, u, carve_from)


def add_sphere(model: Model, name: str, center: Sequence[Expr] = (0.0, 0.0, 0.0),
               radius: Expr = 1.0, *, fill_kind: str = "void", fill: str | None = None,
               universe: str | None = None, carve_from: str | None = None,
               boundary: str = "transmission") -> Cell:
    r, u = _begin(model, name, boundary, fill_kind, fill, universe, carve_from)
    x0, y0, z0 = _point(r, "centre", center, 3)
    radius = _positive(r, "radius", radius)
    s = _surface(model, f"{name}_r", "sphere", {"x0": x0, "y0": y0, "z0": z0, "r": radius},
                 boundary)
    return _add_cell(model, name, [Halfspace(s.uid, False)], fill_kind, fill, u, carve_from)


def add_hex_prism(model: Model, name: str, center: Sequence[Expr] = (0.0, 0.0),
                  flat_to_flat: Expr = 1.0, orientation: str = "y",
                  z: Sequence[Expr] | None = None, *, fill_kind: str = "void",
                  fill: str | None = None, universe: str | None = None,
                  carve_from: str | None = None, boundary: str = "transmission") -> Cell:
    """Hexagonal prism along z. Orientation "y": two faces perpendicular to y (flat top and
    bottom); "x": two faces perpendicular to x — as for hexagonal lattices."""
    r, u = _begin(model, name, boundary, fill_kind, fill, universe, carve_from)
    if orientation not in HEX_ORIENTATIONS:
        raise ValueError(f"orientation must be 'x' or 'y', got {orientation!r}")
    cx, cy = _point(r, "centre", center, 2)
    f = _positive(r, "flat-to-flat", flat_to_flat)
    span = _pair(r, "z", z) if z is not None else None

    axis, c = ("y", cy) if orientation == "y" else ("x", cx)
    nodes = _slab(model, name, axis, (_lin([(1, c), (-0.5, f)]), _lin([(1, c), (0.5, f)])),
                  boundary)
    # the other four faces a*x + b*y = f/2 + (a, b).centre, outward normals at
    # ±30°/±150° (orientation "y") or ±60°/±120° ("x")
    h = math.sqrt(3) / 2
    big, small = (h, 0.5) if orientation == "y" else (0.5, h)
    for i, (a, b) in enumerate(((big, small), (-big, small), (-big, -small), (big, -small)), 1):
        d = _lin([(0.5, f), (a, cx), (b, cy)])
        s = _surface(model, f"{name}_face{i}", "plane", {"a": a, "b": b, "c": 0.0, "d": d},
                     boundary)
        nodes.append(Halfspace(s.uid, False))
    if span is not None:
        nodes += _slab(model, name, "z", span, boundary)
    return _add_cell(model, name, nodes, fill_kind, fill, u, carve_from)


def add_pin(model: Model, name: str, radii: Sequence[Expr],
            fills: Sequence[tuple[str, str | None]], center: Sequence[Expr] = (0.0, 0.0),
            universe: str | None = None) -> Universe:
    """Concentric z-cylinders: ``fills[i]`` fills ring i (inside ``radii[i]``), ``fills[-1]``
    everything outside the last radius. Cells go into a new universe ``name`` unless
    ``universe`` is given; returns that universe."""
    if not name.strip():
        raise ValueError("a primitive needs a name")
    if universe is not None and universe not in model.universes:
        raise ValueError(f"no universe with uid {universe!r}")
    if not radii:
        raise ValueError("a pin needs at least one radius")
    if len(fills) != len(radii) + 1:
        raise ValueError(f"a pin with {len(radii)} radii needs {len(radii) + 1} fills "
                         "(the last one fills the outside)")
    for kind, uid in fills:
        _check_fill(model, kind, uid, universe)
    r = model.resolver()
    x0, y0 = _point(r, "centre", center, 2)
    checked = [_num(r, f"radius {i + 1}", v) for i, v in enumerate(radii)]
    if checked[0][1] <= 0 or any(b[1] <= a[1] for a, b in pairwise(checked)):
        raise ValueError("pin radii must be positive and increase from the inside out")

    u = model.add(Universe(name=name)) if universe is None else model.universes[universe]
    surfaces = [_surface(model, f"{name}_r{i + 1}", "z-cylinder", {"x0": x0, "y0": y0, "r": rad})
                for i, (rad, _) in enumerate(checked)]
    for i, (kind, uid) in enumerate(fills):
        nodes: list[Region] = []
        if i > 0:
            nodes.append(Halfspace(surfaces[i - 1].uid, True))
        if i < len(surfaces):
            nodes.append(Halfspace(surfaces[i].uid, False))
        cell_name = f"{name} ring{i + 1}" if i < len(surfaces) else f"{name} outside"
        _add_cell(model, cell_name, nodes, kind, uid, u.uid, None)
    return u
