"""Test-only models exercising surface kinds and fill transformations."""

from __future__ import annotations

from montecadlo.core.model import (Cell, Component, Material, Model, RectLattice, Surface,
                                   Universe)
from montecadlo.core.region import parse_region


def _materials(m: Model) -> dict[str, Material]:
    specs = {"A": ("Fe", 7.8, (220, 40, 40)), "B": ("Al", 2.7, (40, 200, 40)),
             "C": ("H", 0.1, (40, 60, 220)), "D": ("Pb", 11.3, (230, 210, 30))}
    return {key: m.add(Material(name=key, density=rho, color=color,
                                components=[Component(name=el, fraction=1.0)]))
            for key, (el, rho, color) in specs.items()}


def _box(m: Model, half: float, bc: str) -> str:
    for name, kind, value in (("left", "x-plane", -half), ("right", "x-plane", half),
                              ("bottom", "y-plane", -half), ("top", "y-plane", half)):
        key = "x0" if kind == "x-plane" else "y0"
        m.add(Surface(name=name, kind=kind, coeffs={key: value}, boundary=bc))
    return "+left -right +bottom -top"


def _cell(m: Model, name: str, region: str, **kw) -> Cell:
    universe = kw.pop("universe", None)
    return m.add(Cell(name=name, region=parse_region(region, m.surface_uid), **kw),
                 universe=universe)


def shapes() -> Model:
    """Torus, ellipsoid (general quadric) and double cone inside a vacuum box."""
    m = Model(name="shapes")
    mats = _materials(m)
    box = _box(m, 4.0, "vacuum")
    m.add(Surface(name="T", kind="x-torus",
                  coeffs={"x0": 0.0, "y0": 2.2, "z0": 0.0, "a": 1.2, "b": 0.5, "c": 0.45}))
    # (x + 1.5)²/2.25 + (y + 2)²/0.64 + z² - 1
    m.add(Surface(name="Q", kind="quadric",
                  coeffs={"a": 1 / 2.25, "b": 1 / 0.64, "c": 1.0, "g": 1.5 * 2 / 2.25,
                          "h": 2.0 * 2 / 0.64, "k": 1.5 ** 2 / 2.25 + 4.0 / 0.64 - 1.0}))
    m.add(Surface(name="K", kind="x-cone", coeffs={"x0": 2.0, "y0": -1.5, "r2": 0.3}))
    _cell(m, "torus", f"-T {box}", fill_kind="material", fill=mats["A"].uid)
    _cell(m, "ellipsoid", f"-Q +T {box}", fill_kind="material", fill=mats["B"].uid)
    _cell(m, "cone", f"-K +Q +T {box}", fill_kind="material", fill=mats["D"].uid)
    _cell(m, "rest", f"+K +Q +T {box}", fill_kind="material", fill=mats["C"].uid)
    return m


def transformed_universe() -> Model:
    """An asymmetric 3D universe filled with a general rotation and a translation."""
    m = Model(name="transformed universe")
    mats = _materials(m)
    box = _box(m, 3.0, "vacuum")
    for name, kind, key, value in (("bx0", "x-plane", "x0", 0.3), ("bx1", "x-plane", "x0", 2.0),
                                   ("by0", "y-plane", "y0", -0.35), ("by1", "y-plane", "y0", 0.35),
                                   ("bz0", "z-plane", "z0", -0.5), ("bz1", "z-plane", "z0", 0.5)):
        m.add(Surface(name=name, kind=kind, coeffs={key: value}))
    m.add(Surface(name="ball", kind="sphere", coeffs={"y0": 1.0, "z0": 0.3, "r": 0.5}))
    arrow = m.add(Universe(name="arrow"))
    bar = "+bx0 -bx1 +by0 -by1 +bz0 -bz1"
    _cell(m, "bar", bar, fill_kind="material", fill=mats["A"].uid, universe=arrow.uid)
    _cell(m, "ball", "-ball", fill_kind="material", fill=mats["B"].uid, universe=arrow.uid)
    _cell(m, "background", f"~(({bar}) | -ball)", fill_kind="material", fill=mats["C"].uid,
          universe=arrow.uid)
    _cell(m, "holder", box, fill_kind="universe", fill=arrow.uid,
          translation=(0.4, -0.3, 0.25), rotation=(25.0, 40.0, 60.0))
    return m


def rotated_lattice() -> Model:
    """A 5x5 rectangular lattice rotated 15° about z inside a reflective box."""
    m = Model(name="rotated lattice")
    mats = _materials(m)
    box = _box(m, 1.8, "reflective")
    m.add(Surface(name="pin", kind="z-cylinder", coeffs={"r": 0.4}))
    pin = m.add(Universe(name="pin"))
    _cell(m, "pin fuel", "-pin", fill_kind="material", fill=mats["A"].uid, universe=pin.uid)
    _cell(m, "pin water", "+pin", fill_kind="material", fill=mats["C"].uid, universe=pin.uid)
    hole = m.add(Universe(name="hole"))
    m.add(Cell(name="hole fill", fill_kind="material", fill=mats["B"].uid), universe=hole.uid)
    P, H = pin.uid, hole.uid
    grid = [[P] * 5 for _ in range(5)]
    grid[1][3] = grid[3][1] = grid[4][4] = grid[2][2] = H
    lat = m.add(RectLattice(name="lattice", lower_left=(-3.0, -3.0), pitch=(1.2, 1.2),
                            universes=grid))
    _cell(m, "core", box, fill_kind="lattice", fill=lat.uid, translation=(0.1, 0.05, 0.0),
          rotation=(0.0, 0.0, 15.0))
    return m


MODELS = {"shapes": (shapes, 3.99), "transformed": (transformed_universe, 2.99),
          "rotated-lattice": (rotated_lattice, 1.79)}
