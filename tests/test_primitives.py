import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from montecadlo.core import io
from montecadlo.core.geometry import Geometry, check_geometry
from montecadlo.core.model import Cell, Material, Model, Universe
from montecadlo.primitives import (add_box, add_cylinder, add_hex_prism, add_pin,
                                   add_sphere)
from montecadlo.templates import pin_cell


def cells_at(model: Model, points) -> list[str | None]:
    """Name of the leaf cell containing each point (None: undefined)."""
    g = Geometry(model)
    cls = g.classify(np.array(points, dtype=float))
    return [model.cells[g.cell_uids[i]].name if i >= 0 else None for i in cls.cell]


def materials_at(model: Model, points) -> list[str | None]:
    g = Geometry(model)
    cls = g.classify(np.array(points, dtype=float))
    return [model.materials[g.material_uids[i]].name if i >= 0 else None for i in cls.material]


def test_box_3d_and_2d():
    m = Model(parameters={"lo": 0.0})
    add_box(m, "b3", x=(0, 2), y=(-1, 1), z=(0, 3))
    add_box(m, "b2", x=(5, 6), y=("lo", "lo + 1"))
    assert cells_at(m, [(1, 0, 1), (3, 0, 1), (1, 0, 4), (1, 1.5, 1),
                        (5.5, 0.5, 1e4), (5.5, 1.5, 0)]) == ["b3", None, None, None, "b2", None]


@pytest.mark.parametrize("axis, inside, outside", [
    ("x", (2, 1, 2), [(2, 1.6, 2), (-1, 1, 2), (6, 1, 2)]),
    ("y", (1, 2, 2), [(1.6, 2, 2), (1, -1, 2), (1, 6, 2)]),
    ("z", (1, 2, 2), [(1.6, 2, 2), (1, 2, -1), (1, 2, 6)]),
])
def test_cylinder_axes_and_bounds(axis, inside, outside):
    m = Model()
    add_cylinder(m, "c", axis=axis, center=(1, 2), radius=0.5, bounds=(0, 5))
    assert cells_at(m, [inside, *outside]) == ["c", None, None, None]


def test_sphere_radius_follows_parameter():
    m = Model(parameters={"R": 2.0})
    add_sphere(m, "s", center=(1, 0, 0), radius="R")
    assert cells_at(m, [(1, 0, 1.9), (1, 0, 2.1), (1, 0, 2.5)]) == ["s", None, None]
    m.parameters["R"] = 3.0
    assert cells_at(m, [(1, 0, 2.5)]) == ["s"]


@pytest.mark.parametrize("orientation", ["y", "x"])
def test_hex_prism_orientation(orientation):
    """f = 2: faces at distance 1, vertices at 2/sqrt(3) ~ 1.155 from the centre."""
    cx, cy = 5.0, -3.0
    m = Model(parameters={"f": 2.0})
    add_hex_prism(m, "h", center=(cx, cy), flat_to_flat="f", orientation=orientation, z=(0, 1))
    pts = [(cx + 1.1, cy, 0.5), (cx, cy + 1.1, 0.5),  # along x / along y, between face and vertex
           (cx + 0.95 * np.cos(np.pi / 6), cy + 0.95 * np.sin(np.pi / 6), 0.5),
           (cx + 0.95 * np.cos(np.pi / 3), cy + 0.95 * np.sin(np.pi / 3), 0.5),
           (cx, cy, 1.5)]
    got = cells_at(m, pts)
    if orientation == "y":  # vertices along x, faces perpendicular to y and at ±30°
        assert got == ["h", None, "h", "h", None]
    else:  # vertices along y, faces perpendicular to x and at ±60°
        assert got == [None, "h", "h", "h", None]
    # just beyond the slanted faces in their normal directions
    beyond = 1.05
    ang = np.pi / 6 if orientation == "y" else np.pi / 3
    assert cells_at(m, [(cx + beyond * np.cos(a), cy + beyond * np.sin(a), 0.5)
                        for a in (ang, np.pi - ang, np.pi + ang, -ang)]) == [None] * 4


def test_pin_rings_get_their_fills():
    m = Model()
    fuel = m.add(Material(name="fuel", density=10.0))
    water = m.add(Material(name="water", density=1.0))
    pin = add_pin(m, "pin", radii=[0.4, "0.4 + 0.1"], center=(0.1, 0),
                  fills=[("material", fuel.uid), ("void", None), ("material", water.uid)])
    assert pin.name == "pin" and len(pin.cells) == 3
    add_box(m, "holder", x=(-1, 1), y=(-1, 1), fill_kind="universe", fill=pin.uid)
    pts = [(0.1, 0, 0), (0.55, 0, 0), (0.7, 0, 0), (0.95, 0.95, 0)]
    assert materials_at(m, pts) == ["fuel", None, "water", "water"]
    assert cells_at(m, pts) == ["pin ring1", "pin ring2", "pin outside", "pin outside"]


def test_carving_from_moderator_removes_overlaps():
    m = pin_cell()
    moderator = m.find("cell", "moderator")
    add_box(m, "insert", x=(0.5, 0.6), y=(-0.1, 0.1), carve_from=moderator.uid)
    assert cells_at(m, [(0.55, 0, 0), (0.62, 0, 0)]) == ["insert", "moderator"]
    res = check_geometry(m, (0.45, -0.15, -1), (0.63, 0.15, 1), samples=20_000)
    assert res.overlaps == 0 and res.undefined == 0


def test_carving_a_cell_without_region():
    m = Model()
    world = m.add(Cell(name="world"))
    add_sphere(m, "ball", radius=1, carve_from=world.uid)
    res = check_geometry(m, (-2, -2, -2), (2, 2, 2), samples=20_000)
    assert res.overlaps == 0 and res.undefined == 0
    assert cells_at(m, [(0, 0, 0), (0, 0, 1.5)]) == ["ball", "world"]


def test_surface_names_are_unique():
    m = Model()
    add_sphere(m, "s", radius=1)
    add_sphere(m, "s", center=(5, 0, 0), radius=1)
    names = [s.name for s in m.surfaces.values()]
    assert len(set(names)) == 2
    assert cells_at(m, [(5, 0, 0)]) == ["s"]


@pytest.mark.parametrize("call", [
    lambda m: add_pin(m, "p", radii=[], fills=[("void", None)]),
    lambda m: add_pin(m, "p", radii=[0.5, 0.4], fills=[("void", None)] * 3),
    lambda m: add_pin(m, "p", radii=[0.5, 0.5], fills=[("void", None)] * 3),
    lambda m: add_pin(m, "p", radii=[0.5], fills=[("void", None)]),
    lambda m: add_pin(m, "p", radii=[0.5], fills=[("material", "nope"), ("void", None)]),
    lambda m: add_box(m, "b", x=(1, 0), y=(0, 1)),
    lambda m: add_box(m, "b", x=(0, 1), y=(0, 1), fill_kind="material", fill="nope"),
    lambda m: add_box(m, "b", x=(0, 1), y=(0, 1), carve_from="nope"),
    lambda m: add_sphere(m, "s", radius="undefined_param"),
    lambda m: add_sphere(m, "s", radius=-1),
    lambda m: add_cylinder(m, "c", axis="w"),
    lambda m: add_hex_prism(m, "h", orientation="z"),
    lambda m: add_box(m, "b", x=(0, 1), y=(0, 1), fill_kind="universe", fill=m.root),
])
def test_bad_input_raises_and_leaves_model_unchanged(call):
    m = Model()
    m.add(Universe(name="other"))
    before = io.to_dict(m)
    with pytest.raises(ValueError):
        call(m)
    assert io.to_dict(m) == before


def test_dialog_adds_sphere_undoably(qtbot):
    from montecadlo.gui.document import ModelDocument
    from montecadlo.gui.primitives_dialog import PrimitivesDialog

    doc = ModelDocument(pin_cell())
    dlg = PrimitivesDialog(doc)
    qtbot.addWidget(dlg)
    dlg.tabs.setCurrentIndex([dlg.tabs.tabText(i) for i in range(dlg.tabs.count())].index("Sphere"))
    dlg.name.setText("ball")
    dlg.carve.setCurrentIndex(dlg.carve.findText("fuel"))
    dlg._fields["sph r"].setText("-1")
    dlg.accept()
    assert dlg.error.text() and dlg.result() != dlg.DialogCode.Accepted
    assert doc.undo_stack.count() == 0

    dlg._fields["sph r"].setText("r_fuel / 2")
    dlg.accept()
    ball = doc.model.find("cell", "ball")
    assert doc.selected == ball.uid
    assert cells_at(doc.model, [(0, 0, 0.1)]) == ["ball"]
    doc.undo_stack.undo()
    with pytest.raises(KeyError):
        doc.model.find("cell", "ball")
    assert cells_at(doc.model, [(0, 0, 0.1)]) == ["fuel"]
