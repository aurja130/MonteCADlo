import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QLabel, QLineEdit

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
