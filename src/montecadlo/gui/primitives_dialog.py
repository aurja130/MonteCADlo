"""Dialog that adds a primitive (box, cylinder, sphere, hex prism, pin) as one undoable edit."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from .. import primitives
from ..core.model import FILL_KINDS, Model
from ..core.surfaces import BOUNDARY_TYPES
from .document import ModelDocument

EDIT_ERRORS = (ValueError, KeyError, ZeroDivisionError)
Builder = Callable[[Model, str], str]  # (model copy, name) -> uid of the created cell/universe


def _opt_pair(lo: QLineEdit, hi: QLineEdit) -> tuple[str, str] | None:
    """Both empty: None (unbounded); otherwise both values."""
    if not lo.text().strip() and not hi.text().strip():
        return None
    return lo.text(), hi.text()


class PrimitivesDialog(QDialog):
    def __init__(self, doc: ModelDocument, universe: str | None = None, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.setWindowTitle("Add primitive")
        m = doc.model
        self._fields: dict[str, QLineEdit] = {}

        self.name = QLineEdit()
        self.name.textEdited.connect(lambda _t: self.name.setProperty("auto", False))
        top = QFormLayout()
        top.addRow("Name", self.name)

        self.tabs = QTabWidget()
        self._builders: list[tuple[str, Builder]] = []
        self._box_tab()
        self._cylinder_tab()
        self._sphere_tab()
        self._hex_tab()
        self._pin_tab(m)

        # placement shared by the single-cell primitives
        self.common = QWidget()
        form = QFormLayout(self.common)
        form.setContentsMargins(0, 0, 0, 0)
        self.universe = QComboBox()
        for u in m.universes.values():
            self.universe.addItem(u.name, u.uid)
        self.universe.setCurrentIndex(max(0, self.universe.findData(universe or m.root)))
        self.fill_kind = QComboBox()
        self.fill_kind.addItems(list(FILL_KINDS))
        self.fill = QComboBox()
        self.carve = QComboBox()
        self.boundary = QComboBox()
        self.boundary.addItems(list(BOUNDARY_TYPES))
        form.addRow("Universe", self.universe)
        form.addRow("Fill", self.fill_kind)
        form.addRow("Fill with", self.fill)
        form.addRow("Carve from", self.carve)
        form.addRow("Boundary", self.boundary)
        self.fill_kind.currentIndexChanged.connect(self._refresh_fill)
        self.universe.currentIndexChanged.connect(self._refresh_carve)
        self._refresh_fill()
        self._refresh_carve()
        self.tabs.currentChanged.connect(self._tab_changed)

        self.error = QLabel()
        self.error.setStyleSheet("color: #e05050;")
        self.error.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.tabs)
        lay.addWidget(self.common)
        lay.addWidget(self.error)
        lay.addWidget(buttons)
        self._tab_changed(self.tabs.currentIndex())

    # -- tabs --------------------------------------------------------------------

    def _page(self, title: str, default_name: str, builder: Builder) -> QFormLayout:
        page = QWidget()
        self.tabs.addTab(page, title)
        self._builders.append((default_name, builder))
        return QFormLayout(page)

    def _expr(self, form: QFormLayout, key: str, label: str, value: str = "",
              hint: str = "") -> QLineEdit:
        w = QLineEdit(value)
        w.setPlaceholderText(hint)
        self._fields[key] = w
        form.addRow(label, w)
        return w

    def _box_tab(self) -> None:
        f = self._fields
        form = self._page("Box", "box", lambda m, name: primitives.add_box(
            m, name, (f["box x0"].text(), f["box x1"].text()),
            (f["box y0"].text(), f["box y1"].text()), _opt_pair(f["box z0"], f["box z1"]),
            **self._placement()).uid)
        for key, value in (("x0", "-1"), ("x1", "1"), ("y0", "-1"), ("y1", "1"),
                           ("z0", ""), ("z1", "")):
            self._expr(form, f"box {key}", key, value, "empty: infinite" if key[0] == "z" else "")

    def _cylinder_tab(self) -> None:
        f = self._fields
        form = self._page("Cylinder", "cylinder", lambda m, name: primitives.add_cylinder(
            m, name, self.axis.currentText(), (f["cyl u0"].text(), f["cyl v0"].text()),
            f["cyl r"].text(), _opt_pair(f["cyl lo"], f["cyl hi"]), **self._placement()).uid)
        self.axis = QComboBox()
        self.axis.addItems(list(primitives.AXES))
        self.axis.setCurrentText("z")
        form.addRow("Axis", self.axis)
        self._expr(form, "cyl u0", "Centre (1st other axis)", "0", "x for a z-cylinder")
        self._expr(form, "cyl v0", "Centre (2nd other axis)", "0", "y for a z-cylinder")
        self._expr(form, "cyl r", "Radius", "1")
        self._expr(form, "cyl lo", "Axial min", "", "empty: infinite")
        self._expr(form, "cyl hi", "Axial max", "", "empty: infinite")

    def _sphere_tab(self) -> None:
        f = self._fields
        form = self._page("Sphere", "sphere", lambda m, name: primitives.add_sphere(
            m, name, (f["sph x0"].text(), f["sph y0"].text(), f["sph z0"].text()),
            f["sph r"].text(), **self._placement()).uid)
        for key in ("x0", "y0", "z0"):
            self._expr(form, f"sph {key}", f"Centre {key[0]}", "0")
        self._expr(form, "sph r", "Radius", "1")

    def _hex_tab(self) -> None:
        f = self._fields
        form = self._page("Hex prism", "hex", lambda m, name: primitives.add_hex_prism(
            m, name, (f["hex x0"].text(), f["hex y0"].text()), f["hex f"].text(),
            self.orientation.currentData(), _opt_pair(f["hex z0"], f["hex z1"]),
            **self._placement()).uid)
        self._expr(form, "hex x0", "Centre x", "0")
        self._expr(form, "hex y0", "Centre y", "0")
        self._expr(form, "hex f", "Flat to flat", "1")
        self.orientation = QComboBox()
        self.orientation.addItem("y: flat faces ⟂ y", "y")
        self.orientation.addItem("x: flat faces ⟂ x", "x")
        form.addRow("Orientation", self.orientation)
        self._expr(form, "hex z0", "z min", "", "empty: infinite")
        self._expr(form, "hex z1", "z max", "", "empty: infinite")

    def _pin_tab(self, m: Model) -> None:
        form = self._page("Pin", "pin", self._build_pin)
        self._expr(form, "pin x0", "Centre x", "0")
        self._expr(form, "pin y0", "Centre y", "0")
        self.pin_universe = QComboBox()
        self.pin_universe.addItem("(new universe)", None)
        for u in m.universes.values():
            self.pin_universe.addItem(u.name, u.uid)
        form.addRow("Universe", self.pin_universe)
        self.rings = QTableWidget(0, 2)
        self.rings.setHorizontalHeaderLabels(["Outer radius", "Fill"])
        self.rings.horizontalHeader().setStretchLastSection(True)
        form.addRow(self.rings)
        self._add_ring_row("")  # the outside row
        self._add_ring_row("0.5", 0)
        add, remove = QPushButton("Add ring"), QPushButton("Remove ring")
        add.clicked.connect(lambda: self._add_ring_row("", self.rings.rowCount() - 1))
        remove.clicked.connect(self._remove_ring_row)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addWidget(remove)
        form.addRow(row)

    def _add_ring_row(self, radius: str, at: int | None = None) -> None:
        """Insert a ring before row ``at``; ``at`` None appends the fixed outside row."""
        row = self.rings.rowCount() if at is None else at
        self.rings.insertRow(row)
        item = QTableWidgetItem(radius)
        if at is None:
            item.setText("(outside)")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self.rings.setItem(row, 0, item)
        fill = QComboBox()
        fill.addItem("void", ("void", None))
        m = self.doc.model
        for kind, pool in (("material", m.materials), ("universe", m.universes),
                           ("lattice", m.lattices)):
            for e in pool.values():
                fill.addItem(f"{kind}: {e.name}", (kind, e.uid))
        self.rings.setCellWidget(row, 1, fill)

    def _remove_ring_row(self) -> None:
        if self.rings.rowCount() > 2:  # keep one ring and the outside row
            row = self.rings.currentRow()
            self.rings.removeRow(row if 0 <= row < self.rings.rowCount() - 1
                                 else self.rings.rowCount() - 2)

    def _ring(self, row: int) -> tuple[str, tuple[str, str | None]]:
        """(radius text, (fill kind, uid)) of a table row."""
        item, combo = self.rings.item(row, 0), self.rings.cellWidget(row, 1)
        assert item is not None and isinstance(combo, QComboBox)
        return item.text(), combo.currentData()

    def _build_pin(self, m: Model, name: str) -> str:
        rows = [self._ring(i) for i in range(self.rings.rowCount())]
        radii = [radius for radius, _ in rows[:-1]]
        fills = [fill for _, fill in rows]
        return primitives.add_pin(m, name, radii, fills,
                                  (self._fields["pin x0"].text(), self._fields["pin y0"].text()),
                                  self.pin_universe.currentData()).uid

    # -- placement ---------------------------------------------------------------

    def _placement(self) -> dict:
        return {"fill_kind": self.fill_kind.currentText(), "fill": self.fill.currentData(),
                "universe": self.universe.currentData(), "carve_from": self.carve.currentData(),
                "boundary": self.boundary.currentText()}

    def _refresh_fill(self) -> None:
        kind = self.fill_kind.currentText()
        m = self.doc.model
        self.fill.clear()
        pool = {"material": m.materials, "universe": m.universes,
                "lattice": m.lattices}.get(kind, {})
        for e in pool.values():
            self.fill.addItem(e.name, e.uid)
        self.fill.setEnabled(kind != "void")

    def _refresh_carve(self) -> None:
        m = self.doc.model
        self.carve.clear()
        self.carve.addItem("(none)", None)
        for c in m.universes[self.universe.currentData()].cells:
            self.carve.addItem(m.cells[c].name, c)

    def _tab_changed(self, index: int) -> None:
        self.common.setVisible(self.tabs.tabText(index) != "Pin")
        names = {e.name for coll in self.doc.model.collections().values() for e in coll.values()}
        base = self._builders[index][0]
        i = 1
        while f"{base}{i}" in names:
            i += 1
        if not self.name.text().strip() or self.name.property("auto"):
            self.name.setText(f"{base}{i}")
            self.name.setProperty("auto", True)

    # -- apply -------------------------------------------------------------------

    def accept(self) -> None:
        index = self.tabs.currentIndex()
        build = self._builders[index][1]
        name = self.name.text().strip()
        created: list[str] = []
        try:
            self.doc.edit(f"Add {self.tabs.tabText(index).lower()} {name}",
                          lambda m: created.append(build(m, name)))
        except EDIT_ERRORS as exc:
            self.error.setText(str(exc).strip("'\""))
            return
        self.doc.select(created[0])
        super().accept()
