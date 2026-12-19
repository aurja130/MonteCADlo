import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor

from montecadlo.core import hexgrid
from montecadlo.gui.document import ModelDocument
from montecadlo.gui.lattice_editor import MARGIN, LatticeEditor
from montecadlo.gui.properties import PropertiesPanel
from montecadlo.templates import TEMPLATES, hex_core

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton


@pytest.fixture
def open_lattice(qtbot):
    """Properties panel showing the (only) lattice of a model."""
    def open_(model):
        doc = ModelDocument(model)
        panel = PropertiesPanel(doc)
        qtbot.addWidget(panel)
        panel.resize(420, 900)
        panel.show()
        qtbot.waitExposed(panel)
        uid = next(iter(model.lattices))
        doc.select(uid)
        return doc, panel, uid
    return open_


def _editor(panel: PropertiesPanel, qtbot) -> LatticeEditor:
    qtbot.wait(20)  # let the deferred rebuild after an edit run
    editor = panel.findChild(LatticeEditor)
    assert editor is not None
    return editor


def _select(editor: LatticeEditor, uid: str) -> None:
    editor.palette_box.setCurrentIndex(editor.palette_box.findData(uid))


def _pixel(editor: LatticeEditor, pt: QPoint) -> QColor:
    return editor.canvas.grab().toImage().pixelColor(pt)


def _rect_point(editor: LatticeEditor, ix: int, iy: int, dy: float = 0.0) -> QPoint:
    """Centre of square (ix, iy) of a square 3x3 lattice, worked out from the widget size:
    the lattice fills a centred square, row 0 at the bottom. ``dy`` shifts up, in pitches."""
    c = editor.canvas
    cell = (min(c.width(), c.height()) - 2 * MARGIN) / 3
    return QPoint(round(c.width() / 2 + (ix - 1) * cell),
                  round(c.height() / 2 - (iy - 1 + dy) * cell))


def test_painting_a_rect_position_is_one_undoable_edit(open_lattice, qtbot):
    doc, panel, uid = open_lattice(TEMPLATES["assembly3x3"][1]())
    gt = doc.model.find("universe", "guide tube").uid
    before = [list(r) for r in doc.model.lattices[uid].universes]
    ed = _editor(panel, qtbot)
    _select(ed, gt)
    qtbot.mouseClick(ed.canvas, LEFT, pos=_rect_point(ed, 0, 0))  # bottom-left square

    expected = [list(r) for r in before]
    expected[0][0] = gt
    assert doc.model.lattices[uid].universes == expected
    assert doc.undo_stack.count() == 1
    ed = _editor(panel, qtbot)
    assert ed.paint == gt, "paint universe survives the rebuild after an edit"
    assert _pixel(ed, _rect_point(ed, 0, 0, dy=-0.35)) == QColor(*doc.model.universes[gt].display_color)

    doc.undo_stack.undo()
    assert doc.model.lattices[uid].universes == before


def test_a_drag_stroke_is_one_edit_and_right_click_picks(open_lattice, qtbot):
    doc, panel, uid = open_lattice(TEMPLATES["assembly3x3"][1]())
    hole = doc.model.find("universe", "water hole").uid
    gt = doc.model.find("universe", "guide tube").uid
    ed = _editor(panel, qtbot)
    qtbot.mouseClick(ed.canvas, RIGHT, pos=_rect_point(ed, 2, 2))  # top-right: guide tube
    assert ed.paint == gt
    assert doc.undo_stack.count() == 0
    _select(ed, hole)

    qtbot.mousePress(ed.canvas, LEFT, pos=_rect_point(ed, 0, 1))
    qtbot.mouseMove(ed.canvas, _rect_point(ed, 1, 1))
    qtbot.mouseMove(ed.canvas, _rect_point(ed, 2, 1))
    qtbot.mouseRelease(ed.canvas, LEFT, pos=_rect_point(ed, 2, 1))
    assert doc.model.lattices[uid].universes[1] == [hole] * 3
    assert doc.undo_stack.count() == 1


def test_rect_resize_keeps_existing_content(open_lattice, qtbot):
    doc, panel, uid = open_lattice(TEMPLATES["assembly3x3"][1]())
    hole = doc.model.find("universe", "water hole").uid
    before = [list(r) for r in doc.model.lattices[uid].universes]
    ed = _editor(panel, qtbot)
    _select(ed, hole)
    ed.nx.setValue(4)
    assert doc.model.lattices[uid].universes == [row + [hole] for row in before]
    ed = _editor(panel, qtbot)
    ed.ny.setValue(2)  # drops the top row
    assert doc.model.lattices[uid].universes == [row + [hole] for row in before[:2]]
    ed = _editor(panel, qtbot)
    ed.ny.setValue(3)
    assert doc.model.lattices[uid].universes[2] == [hole] * 4
    assert doc.undo_stack.count() == 3


def _hex_center(orientation: str, ring: int, pos: int, num_rings: int = 4) -> tuple[float, float]:
    e1, e2 = hexgrid.basis(orientation, 1.0)
    a, b = hexgrid.ring_positions(num_rings)[ring][pos]
    x, y = a * e1 + b * e2
    return float(x), float(y)


@pytest.mark.parametrize("orientation", ["y", "x"])
def test_hex_hit_testing_matches_the_drawn_hexagons(qtbot, orientation):
    model = hex_core(orientation)
    lat = next(iter(model.lattices.values()))
    ed = LatticeEditor(model, lat, lambda fn: None)
    qtbot.addWidget(ed)
    ed.resize(400, 440)
    ed.show()
    qtbot.waitExposed(ed)
    c = ed.canvas
    # OpenMC ring order: the outermost ring starts at the top ("y") / right ("x") element
    # and runs clockwise
    first, second = {"y": ((0.0, 3.0), (0.866, 2.5)), "x": ((3.0, 0.0), (2.5, -0.866))}[orientation]
    assert c.index_at(c.to_screen(*first)) == (0, 0)
    assert c.index_at(c.to_screen(*second)) == (0, 1)
    # points near the corners (0.52 of the 0.577 circumradius) and near the flat sides (0.45
    # of 0.5) tell "y" (flat top/bottom) and "x" (flat left/right) hexagons apart
    corner, flat = ((0.52, 0.0), (0.0, 0.45)) if orientation == "y" else ((0.0, 0.52), (0.45, 0.0))
    offsets = [(0.0, 0.0), corner, (-corner[0], -corner[1]), flat, (-flat[0], -flat[1])]
    for r, ring in enumerate(hexgrid.ring_positions(4)):
        for p in range(len(ring)):
            cx, cy = _hex_center(orientation, r, p)
            for dx, dy in offsets:
                pt = c.to_screen(cx + dx, cy + dy)
                assert c.index_at(pt) == (r, p)
                assert c.polygons[(r, p)].containsPoint(pt, Qt.FillRule.OddEvenFill)


@pytest.mark.parametrize("orientation", ["y", "x"])
def test_painting_a_hex_position_changes_that_ring_entry(open_lattice, qtbot, orientation):
    doc, panel, uid = open_lattice(hex_core(orientation))
    gt = doc.model.find("universe", "guide tube").uid
    color = QColor(*doc.model.universes[gt].display_color)
    assert color != QColor(*doc.model.find("universe", "fuel pin").display_color)
    expected = [list(r) for r in doc.model.lattices[uid].rings]
    for r, p in [(0, 0), (0, 1), (0, 13), (1, 7), (2, 3), (3, 0)]:
        ed = _editor(panel, qtbot)
        _select(ed, gt)
        cx, cy = _hex_center(orientation, r, p)
        qtbot.mouseClick(ed.canvas, LEFT, pos=ed.canvas.to_screen(cx, cy).toPoint())
        expected[r][p] = gt
        assert doc.model.lattices[uid].rings == expected
        ed = _editor(panel, qtbot)
        assert _pixel(ed, ed.canvas.to_screen(cx, cy - 0.35).toPoint()) == color
    assert doc.undo_stack.count() == 6


def test_growing_a_hex_lattice_adds_rings_outside(open_lattice, qtbot):
    doc, panel, uid = open_lattice(hex_core("x"))
    hole = doc.model.find("universe", "water hole").uid
    before = [list(r) for r in doc.model.lattices[uid].rings]
    ed = _editor(panel, qtbot)
    _select(ed, hole)
    ed.rings.setValue(5)
    rings = doc.model.lattices[uid].rings
    assert rings[1:] == before
    assert rings[0] == [hole] * 24
    ed = _editor(panel, qtbot)
    ed.rings.setValue(3)
    assert doc.model.lattices[uid].rings == before[1:]
    assert doc.undo_stack.count() == 2
