"""Offscreen widget construction, clipped actors, and obsolete worker results."""

from __future__ import annotations

import pytest

from montecadlo.core.mesh import MeshOptions
from montecadlo.gui.viewport3d import Viewport3D
from montecadlo.templates import godiva

pytest.importorskip("pyvistaqt", reason="install montecadlo[3d] for viewport tests")


def test_viewport_constructs_and_displays_mesh(qtbot):
    view = Viewport3D()
    qtbot.addWidget(view)
    view.set_options(MeshOptions(bounds=((-10, -10, -10), (10, 10, 10)), resolution=1.2))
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
    view.set_options(MeshOptions(bounds=((-10, -10, -10), (10, 10, 10)), resolution=1.5))
    first = godiva()
    second = godiva()
    second.cells[next(iter(second.cells))].visible = False
    with qtbot.waitSignal(view.rendered, timeout=60_000):
        view.set_model(first)
        view.set_options(MeshOptions(bounds=((-10, -10, -10), (10, 10, 10)),
                                     resolution=1.5, visible_only=True))
        view.set_model(second)
    assert view._actors == {}
