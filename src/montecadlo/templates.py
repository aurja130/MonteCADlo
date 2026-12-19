"""Built-in example models."""

from __future__ import annotations

from collections.abc import Callable

from .core.model import (
    Cell,
    Component,
    Group,
    HexLattice,
    Material,
    Model,
    RectLattice,
    Surface,
    Universe,
)
from .core.region import parse_region


def _region(model: Model, text: str):
    return parse_region(text, model.surface_uid)


def _pin_materials(model: Model) -> tuple[Material, Material, Material]:
    fuel = model.add(Material(name="UO2", density=10.3, color=(220, 60, 50), depletable=True,
                              components=[Component(name="U235", fraction=0.031),
                                          Component(name="U238", fraction=0.969),
                                          Component(name="O", fraction=2.0)]))
    zirc = model.add(Material(name="Zircaloy", density=6.55, color=(150, 150, 160),
                              components=[Component(name="Zr", fraction=1.0)]))
    water = model.add(Material(name="Water", density=0.74, color=(70, 130, 220),
                               thermal=["H_in_H2O"],
                               components=[Component(name="H", fraction=2.0),
                                           Component(name="O", fraction=1.0)]))
    return fuel, zirc, water


def _box(model: Model, half: str, bc: str) -> str:
    """Four axis planes at +-half (an expression); returns the region text of the inside."""
    for name, kind, sign in (("left", "x-plane", "-"), ("right", "x-plane", ""),
                             ("bottom", "y-plane", "-"), ("top", "y-plane", "")):
        key = "x0" if kind == "x-plane" else "y0"
        model.add(Surface(name=name, kind=kind, coeffs={key: f"{sign}{half}"}, boundary=bc))
    return "+left & -right & +bottom & -top"


def pin_cell() -> Model:
    """PWR pin cell, reflective on all sides (2D, infinite in z)."""
    m = Model(name="PWR pin cell",
              parameters={"pitch": 1.26, "r_fuel": 0.4096, "r_gap": 0.418, "r_clad": 0.475})
    fuel, zirc, water = _pin_materials(m)
    m.add(Surface(name="fuel_or", kind="z-cylinder", coeffs={"r": "r_fuel"}))
    m.add(Surface(name="clad_ir", kind="z-cylinder", coeffs={"r": "r_gap"}))
    m.add(Surface(name="clad_or", kind="z-cylinder", coeffs={"r": "r_clad"}))
    inside = _box(m, "pitch/2", "reflective")
    rod = m.add(Group(name="Fuel rod"))
    pin = m.add(Group(name="Pin", members=[rod.uid]))
    m.add(Cell(name="fuel", region=_region(m, "-fuel_or"), fill_kind="material", fill=fuel.uid),
          group=rod.uid)
    m.add(Cell(name="gap", region=_region(m, "+fuel_or -clad_ir")), group=rod.uid)
    m.add(Cell(name="clad", region=_region(m, "+clad_ir -clad_or"), fill_kind="material",
               fill=zirc.uid), group=rod.uid)
    m.add(Cell(name="moderator", region=_region(m, f"+clad_or & {inside}"),
               fill_kind="material", fill=water.uid), group=pin.uid)
    m.settings.source_box = ("-r_fuel", "-r_fuel", -1.0, "r_fuel", "r_fuel", 1.0)
    return m


def godiva() -> Model:
    """Godiva bare HEU sphere (ICSBEP HEU-MET-FAST-001); k-eff = 1.000."""
    m = Model(name="Godiva", parameters={"radius": 8.7407})
    heu = m.add(Material(name="HEU", density=0.04798464, density_units="atom/b-cm",
                         color=(230, 120, 40),
                         components=[Component(name="U234", fraction=4.9184e-4),
                                     Component(name="U235", fraction=4.4994e-2),
                                     Component(name="U238", fraction=2.4984e-3)]))
    m.add(Surface(name="sphere", kind="sphere", coeffs={"r": "radius"}, boundary="vacuum"))
    m.add(Cell(name="core", region=_region(m, "-sphere"), fill_kind="material", fill=heu.uid))
    return m


_PIN_PARAMS = {"r_fuel": 0.4096, "r_clad": 0.475, "r_gt_in": 0.561, "r_gt_out": 0.602}


def _pin_universes(m: Model) -> tuple[Universe, Universe, Universe]:
    """Fuel pin, guide tube and water-hole universes (needs the _PIN_PARAMS parameters)."""
    fuel, zirc, water = _pin_materials(m)
    m.add(Surface(name="fuel_or", kind="z-cylinder", coeffs={"r": "r_fuel"}))
    m.add(Surface(name="clad_or", kind="z-cylinder", coeffs={"r": "r_clad"}))
    m.add(Surface(name="gt_ir", kind="z-cylinder", coeffs={"r": "r_gt_in"}))
    m.add(Surface(name="gt_or", kind="z-cylinder", coeffs={"r": "r_gt_out"}))

    pin = m.add(Universe(name="fuel pin"))
    m.add(Cell(name="pin fuel", region=_region(m, "-fuel_or"), fill_kind="material",
               fill=fuel.uid), universe=pin.uid)
    m.add(Cell(name="pin clad", region=_region(m, "+fuel_or -clad_or"), fill_kind="material",
               fill=zirc.uid), universe=pin.uid)
    m.add(Cell(name="pin water", region=_region(m, "+clad_or"), fill_kind="material",
               fill=water.uid), universe=pin.uid)

    gt = m.add(Universe(name="guide tube"))
    m.add(Cell(name="gt inner water", region=_region(m, "-gt_ir"), fill_kind="material",
               fill=water.uid), universe=gt.uid)
    m.add(Cell(name="gt wall", region=_region(m, "+gt_ir -gt_or"), fill_kind="material",
               fill=zirc.uid), universe=gt.uid)
    m.add(Cell(name="gt outer water", region=_region(m, "+gt_or"), fill_kind="material",
               fill=water.uid), universe=gt.uid)

    hole = m.add(Universe(name="water hole"))
    m.add(Cell(name="hole water", fill_kind="material", fill=water.uid), universe=hole.uid)
    return pin, gt, hole


def assembly_3x3() -> Model:
    """3x3 lattice of fuel pins with one guide tube (top-right) and one water hole (bottom-middle)."""
    m = Model(name="3x3 assembly", parameters={"pitch": 1.26, **_PIN_PARAMS})
    pin, gt, hole = _pin_universes(m)
    P, G, W = pin.uid, gt.uid, hole.uid
    lat = m.add(RectLattice(name="assembly lattice", lower_left=("-1.5*pitch", "-1.5*pitch"),
                            pitch=("pitch", "pitch"),
                            universes=[[P, W, P],   # bottom row
                                       [P, P, P],
                                       [P, P, G]]))  # top row
    inside = _box(m, "1.5*pitch", "reflective")
    m.add(Cell(name="assembly", region=_region(m, inside), fill_kind="lattice", fill=lat.uid))
    m.settings.source_box = ("-1.5*pitch", "-1.5*pitch", -1.0, "1.5*pitch", "1.5*pitch", 1.0)
    return m


def hex_core(orientation: str = "y") -> Model:
    """Four-ring hexagonal lattice of pins in a water-filled vessel with a vacuum boundary.

    Guide tubes and a water hole sit at asymmetric positions so that any mix-up of the
    ring order or orientation changes the geometry.
    """
    m = Model(name=f"Hexagonal core ({orientation}-orientation)",
              parameters={"pitch": 1.4, **_PIN_PARAMS, "r_vessel": "2.9*pitch"})
    pin, gt, hole = _pin_universes(m)
    P, G, W = pin.uid, gt.uid, hole.uid
    rings = [[P] * 18, [P] * 12, [P] * 6, [P]]  # outermost first
    rings[0][4] = G
    rings[1][0] = G
    rings[2][1] = W
    lat = m.add(HexLattice(name="core lattice", pitch="pitch", orientation=orientation,
                           rings=rings, outer=W))
    m.add(Surface(name="vessel", kind="z-cylinder", coeffs={"r": "r_vessel"}, boundary="vacuum"))
    m.add(Cell(name="core", region=_region(m, "-vessel"), fill_kind="lattice", fill=lat.uid))
    m.settings.source_box = ("-2.5*pitch", "-2.5*pitch", -1.0, "2.5*pitch", "2.5*pitch", 1.0)
    return m


TEMPLATES: dict[str, tuple[str, Callable[[], Model]]] = {
    "pincell": ("PWR pin cell", pin_cell),
    "godiva": ("Godiva (bare HEU sphere)", godiva),
    "assembly3x3": ("3x3 lattice assembly", assembly_3x3),
    "hexcore": ("Small hexagonal core", hex_core),
}
