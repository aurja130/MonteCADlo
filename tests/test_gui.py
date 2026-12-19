import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QFileDialog, QLabel, QLineEdit, QMessageBox

from montecadlo.export import EXPORTERS
from montecadlo.gui.main_window import MainWindow
from montecadlo.gui.slice_view import BACKGROUND, render_slice
from montecadlo.templates import TEMPLATES


@pytest.fixture
def window(qtbot):
    w = MainWindow(TEMPLATES["pincell"][1]())
    w.show()
    qtbot.waitExposed(w)
    yield w
    # discard edits so closing does not open the "save changes?" dialog
    w.doc.view_dirty = False
    w.doc.undo_stack.setClean()
    w.close()
    w.deleteLater()


def _center_pixel(w: MainWindow):
    v = w.view
    rgb, _ = render_slice(w.doc.model, v.geometry_, "xy", (0.0, 0.0), 0.0, 0.01, 11, 11,
                          v.options)
    return tuple(rgb[5, 5])


def _field(w: MainWindow, key: str) -> QLineEdit:
    return next(e for e in w.props.findChildren(QLineEdit) if e.property("key") == key)


def _process(qtbot):
    qtbot.wait(20)  # let deferred rebuilds run


def test_unchecking_a_material_hides_its_cells(window, qtbot):
    uo2 = window.doc.model.find("material", "UO2")
    assert _center_pixel(window) == uo2.display_color
    item = window.tree._items[uo2.uid]
    item.setCheckState(0, Qt.CheckState.Unchecked)
    _process(qtbot)
    assert not window.doc.model.materials[uo2.uid].visible
    assert _center_pixel(window) == BACKGROUND
    assert window.doc.modified


def test_property_edit_is_undoable(window, qtbot):
    fuel_or = window.doc.model.find("surface", "fuel_or")
    window.doc.select(fuel_or.uid)
    _process(qtbot)
    field = _field(window, "r")
    field.setText("0.2")
    field.editingFinished.emit()
    _process(qtbot)
    assert window.doc.model.surfaces[fuel_or.uid].coeffs["r"] == 0.2
    window.doc.undo_stack.undo()
    _process(qtbot)
    assert window.doc.model.surfaces[fuel_or.uid].coeffs["r"] == "r_fuel"


def test_invalid_region_is_reported_and_not_applied(window, qtbot):
    fuel = window.doc.model.find("cell", "fuel")
    window.doc.select(fuel.uid)
    _process(qtbot)
    field = _field(window, "Region")
    field.setText("-no_such_surface")
    field.editingFinished.emit()
    errors = [lbl.text() for lbl in window.props.findChildren(QLabel) if "no_such_surface" in lbl.text()]
    assert errors, "error message shown"
    assert window.doc.model.cells[fuel.uid].region is not None
    assert window.doc.undo_stack.count() == 0


def test_clicking_the_view_selects_the_cell(window, qtbot):
    v = window.view
    center = QPointF(v.width() / 2, v.height() / 2)
    with qtbot.waitSignal(v.picked) as sig:
        qtbot.mouseClick(v, Qt.MouseButton.LeftButton, pos=center.toPoint())
    fuel = window.doc.model.find("cell", "fuel")
    assert sig.args == [fuel.uid]
    assert window.doc.selected == fuel.uid


def test_view_renders_in_the_background_and_follows_edits(window, qtbot):
    v = window.view
    qtbot.waitUntil(lambda: v._image is not None and not v._busy, timeout=5000)
    center = v._image.pixelColor(v.width() // 2, v.height() // 2)
    uo2 = window.doc.model.find("material", "UO2")
    assert (center.red(), center.green(), center.blue()) == uo2.display_color
    window.doc.edit("recolour", lambda m: setattr(m.materials[uo2.uid], "color", (1, 2, 3)))
    qtbot.waitUntil(lambda: v._image.pixelColor(v.width() // 2, v.height() // 2).red() == 1
                    and not v._busy, timeout=5000)


def test_surface_traces_inside_nested_universes():
    """A surface of an intermediate universe is traced where that universe is placed."""
    from montecadlo.core.geometry import Geometry
    from montecadlo.core.model import (
        Cell,
        Component,
        Material,
        Model,
        Surface,
        Universe,
    )
    from montecadlo.core.region import parse_region
    from montecadlo.gui.slice_view import SURFACE, SliceOptions

    m = Model()
    mat = m.add(Material(name="m", density=1.0, components=[Component(name="H", fraction=1)]))
    m.add(Surface(name="cyl", kind="z-cylinder", coeffs={"r": 1.0}))
    leaf = m.add(Universe(name="leaf"))
    m.add(Cell(name="leaf fill", fill_kind="material", fill=mat.uid), universe=leaf.uid)
    mid = m.add(Universe(name="mid"))
    m.add(Cell(name="inner", region=parse_region("-cyl", m.surface_uid), fill_kind="universe",
               fill=leaf.uid), universe=mid.uid)
    m.add(Cell(name="outer", region=parse_region("+cyl", m.surface_uid), fill_kind="material",
               fill=mat.uid), universe=mid.uid)
    m.add(Cell(name="holder", fill_kind="universe", fill=mid.uid, translation=(1.5, 0.0, 0.0)))
    opts = SliceOptions(outlines=False, surfaces=True)
    rgb, _ = render_slice(m, Geometry(m), "xy", (0.0, 0.0), 0.0, 0.05, 101, 101, opts)
    traced = np.all(rgb == SURFACE, axis=-1)
    ys, xs = np.nonzero(traced)
    radius = np.hypot((xs - 50) * 0.05 - 1.5, (50 - ys) * 0.05)
    assert len(xs) > 50 and np.all(np.abs(radius - 1.0) < 0.1)


def test_gui_import_openmc_xml_creates_unsaved_project(window, tmp_path, qtbot):
    (tmp_path / "materials.xml").write_text(
        '<materials><material id="1" name="steel"><density value="7" units="g/cm3"/>'
        '<nuclide name="Fe56" ao="1"/></material></materials>')
    (tmp_path / "geometry.xml").write_text(
        '<geometry><surface id="1" type="sphere" coeffs="0 0 0 4" boundary="vacuum"/>'
        '<cell id="1" universe="0" region="-1" material="1"/></geometry>')
    window.import_path(tmp_path / "geometry.xml", "openmc")
    assert window.doc.path is None
    assert window.doc.model.find("material", "steel")
    qtbot.waitUntil(lambda: window.view._image is not None and not window.view._busy)


def test_gui_serpent_import_menu_opens_unsaved_model(window, tmp_path, qtbot, monkeypatch):
    source = TEMPLATES["godiva"][1]()
    result = EXPORTERS["serpent"].export(source)
    assert result.ok, result.issues
    data = result.files["input"]
    assert isinstance(data, str)
    deck = tmp_path / "input"
    deck.write_text(data, encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(deck), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: None)
    file_menu = window.menuBar().actions()[0].menu()
    assert file_menu is not None
    import_menu = next(action.menu() for action in file_menu.actions()
                       if action.text().replace("&", "") == "Import")
    assert import_menu is not None
    action = next(action for action in import_menu.actions() if "Serpent" in action.text())
    action.trigger()
    assert window.doc.path is None
    assert len(window.doc.model.materials) == len(source.materials)
    qtbot.waitUntil(lambda: window.view._image is not None and not window.view._busy)


def test_3d_tab_controls_opacity_and_clipping(window, qtbot):
    window.tabs.setCurrentIndex(1)
    panel = window._view3d
    assert panel is not None
    if panel.viewport is None:
        pytest.skip(panel.error.text())
    qtbot.waitUntil(lambda: bool(panel.viewport._actors), timeout=30_000)
    panel.opacity.setValue(40)
    assert all(actor.GetProperty().GetOpacity() == pytest.approx(0.4)
               for actor in panel.viewport._actors.values())
    panel.axis.setCurrentText("+X")
    panel.position.setValue(0.2)
    assert all(actor.GetMapper().GetNumberOfClippingPlanes() == 1
               for actor in panel.viewport._actors.values())
