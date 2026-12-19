"""Offscreen widget construction, clipped actors, and obsolete worker results."""

from __future__ import annotations

import pytest

from montecadlo.core.cad_options import CADViewOptions
from montecadlo.core.model import Surface
from montecadlo.gui.viewport3d import Viewport3D
from montecadlo.templates import godiva

pytest.importorskip("pyvistaqt", reason="install montecadlo[3d] for viewport tests")
pytest.importorskip("OCP", reason="install montecadlo[3d] for CAD viewport tests")


def test_viewport_constructs_and_displays_mesh(qtbot):
    view = Viewport3D()
    qtbot.addWidget(view)
    view.set_options(CADViewOptions(bounds=((-10, -10, -10), (10, 10, 10))))
    model = godiva()
    with qtbot.waitSignal(view.rendered, timeout=60_000):
        view.set_model(model)
    assert len(view._actors) == 1
    view.set_opacity(0.35)
    actor = next(iter(view._actors.values()))
    assert actor.GetProperty().GetOpacity() == 0.35
    view.set_clipping((0, 0, 0), (1, 0, 0))
    assert actor.GetMapper().GetNumberOfClippingPlanes() == 1
    view.clear_clipping()
    assert actor.GetMapper().GetNumberOfClippingPlanes() == 0
    view.set_model(None)
    qtbot.waitUntil(lambda: len(view._actors) == 0)


def test_latest_model_wins(qtbot):
    view = Viewport3D()
    qtbot.addWidget(view)
    view.set_options(CADViewOptions(bounds=((-10, -10, -10), (10, 10, 10))))
    first = godiva()
    second = godiva()
    second.cells[next(iter(second.cells))].visible = False
    with qtbot.waitSignal(view.rendered, timeout=60_000):
        view.set_model(first)
        view.set_options(CADViewOptions(bounds=((-10, -10, -10), (10, 10, 10)),
                                        visible_only=True))
        view.set_model(second)
    assert view._actors == {}


def test_unrepresentable_surface_clears_previous_model(qtbot):
    view = Viewport3D()
    qtbot.addWidget(view)
    with qtbot.waitSignal(view.rendered, timeout=60_000):
        view.set_model(godiva())
    model = godiva()
    uid = next(iter(model.surfaces))
    model.surfaces[uid] = Surface(name="hyperboloid", uid=uid, kind="quadric",
                                  coeffs={"a": 1, "b": 1, "c": -1, "k": -1})
    with qtbot.waitSignal(view.failed, timeout=60_000) as failure:
        view.set_model(model)
    assert "hyperboloid" in failure.args[0]
    assert view._actors == {}
