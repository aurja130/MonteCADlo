"""Property editor for the selected entity. Every commit is one undoable edit."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..core.expr import Expr, ExprError, validate
from ..core.geometry import Geometry, GeometryError
from ..core.model import (
    DENSITY_UNITS,
    FILL_KINDS,
    FRACTION_TYPES,
    Cell,
    Component,
    Entity,
    Group,
    HexLattice,
    Material,
    Model,
    RectLattice,
    Surface,
    Universe,
)
from ..core.nuclides import parse_name
from ..core.region import RegionError, format_region, parse_region
from ..core.surfaces import BOUNDARY_TYPES, KINDS
from ..core.transform import move_surface
from .document import ModelDocument
from .lattice_editor import LatticeEditor
from .model_tree import PARAMETERS, SETTINGS

Commit = Callable[[Model, str], None]
EDIT_ERRORS = (ValueError, KeyError, ExprError, RegionError, GeometryError, ZeroDivisionError)


def _expr(m: Model, text: str) -> Expr:
    value = validate(text)
    m.resolver()(value)  # must evaluate with the current parameters
    return value


def _opt_expr(m: Model, text: str) -> Expr | None:
    return _expr(m, text) if text.strip() else None


def _exprs(m: Model, text: str, n: int) -> tuple[Expr, ...]:
    values = tuple(_expr(m, x) for x in text.split(",") if x.strip())
    if len(values) != n:
        raise ValueError(f"expected {n} comma-separated values")
    return values


def _text(v: Expr | None) -> str:
    return "" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))


def _verify(m: Model) -> None:
    """Everything the views and exporters need must resolve after an edit."""
    Geometry(m)
    r = m.resolver()
    for mat in m.materials.values():
        r(mat.density)
        for c in mat.components:
            r(c.fraction)


class PropertiesPanel(QScrollArea):
    def __init__(self, doc: ModelDocument):
        super().__init__()
        self.doc = doc
        self.setWidgetResizable(True)
        self._paint_universe: str | None = None  # lattice editor palette, kept across rebuilds
        self._timer = QTimer(self, singleShot=True, interval=0)
        self._timer.timeout.connect(self.rebuild)
        doc.selection_changed.connect(lambda _uid: self._timer.start())
        doc.changed.connect(self._timer.start)
        self.rebuild()

    # -- form helpers ----------------------------------------------------------

    def _commit(self, label: str, fn: Callable[[Model], None]) -> None:
        def apply(m: Model) -> None:
            fn(m)
            _verify(m)

        try:
            self.doc.edit(label, apply)
            self._error.setText("")
        except EDIT_ERRORS as exc:
            self._error.setText(str(exc).strip("'\""))

    def _line(self, label: str, value: str, commit: Commit) -> QLineEdit:
        w = QLineEdit(value)
        w.setProperty("key", label)

        def finished() -> None:
            if w.text() != value:
                self._commit(f"Edit {label.lower()}", lambda m: commit(m, w.text()))

        w.editingFinished.connect(finished)
        self._form.addRow(label, w)
        return w

    def _combo(self, label: str, options: list[str], current: str, commit: Commit,
               labels: list[str] | None = None) -> QComboBox:
        w = QComboBox()
        w.setProperty("key", label)
        for opt, text in zip(options, labels or options):
            w.addItem(text, opt)
        w.setCurrentIndex(max(0, options.index(current)) if current in options else -1)
        w.currentIndexChanged.connect(lambda i: self._commit(
            f"Edit {label.lower()}", lambda m: commit(m, w.itemData(i))))
        self._form.addRow(label, w)
        return w

    def _check(self, label: str, value: bool, commit: Callable[[Model, bool], None]) -> None:
        w = QCheckBox()
        w.setChecked(value)
        w.toggled.connect(lambda on: self._commit(f"Edit {label.lower()}",
                                                  lambda m: commit(m, on)))
        self._form.addRow(label, w)

    def _block(self, label: str, value: str, commit: Commit, hint: str) -> None:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        edit = QPlainTextEdit(value)
        edit.setPlaceholderText(hint)
        edit.setProperty("key", label)
        edit.setMinimumHeight(90)
        apply = QPushButton("Apply")
        apply.clicked.connect(lambda: self._commit(f"Edit {label.lower()}",
                                                   lambda m: commit(m, edit.toPlainText())))
        lay.addWidget(edit)
        lay.addWidget(apply)
        self._form.addRow(label, box)

    def _color(self, e: Entity) -> None:
        button = QPushButton()
        r, g, b = e.display_color
        button.setStyleSheet(f"background-color: rgb({r},{g},{b}); min-height: 18px;")

        def pick() -> None:
            c = QColorDialog.getColor(QColor(r, g, b), self)
            if c.isValid():
                self._commit("Edit colour", lambda m: setattr(
                    m.get(e.uid), "color", (c.red(), c.green(), c.blue())))

        button.clicked.connect(pick)
        self._form.addRow("Colour", button)

    # -- building --------------------------------------------------------------

    def rebuild(self) -> None:
        focus = QApplication.focusWidget()
        focus_key = focus.property("key") if focus and self.isAncestorOf(focus) else None

        page = QWidget()
        self._form = QFormLayout(page)
        self._error = QLabel()
        self._error.setStyleSheet("color: #e05050;")
        self._error.setWordWrap(True)
        m, uid = self.doc.model, self.doc.selected
        title = QLabel()
        title.setStyleSheet("font-weight: bold;")
        self._form.addRow(title)
        if uid == PARAMETERS:
            title.setText("Parameters")
            self._parameters(m)
        elif uid == SETTINGS:
            title.setText("Run settings")
            self._settings(m)
        elif uid:
            e = m.get(uid)
            title.setText(f"{m.kind_of(uid).capitalize()}: {e.name}")
            self._common(e)
            match e:
                case Surface():
                    self._surface(m, e)
                case Material():
                    self._material(e)
                case Cell():
                    self._cell(m, e)
                case HexLattice():
                    self._hex_lattice(m, e)
                case RectLattice():
                    self._lattice(m, e)
                case Universe():
                    self._form.addRow("Cells", QLabel(str(len(e.cells))))
                case Group():
                    names = "\n".join(f"{m.get(x).name} ({m.kind_of(x)})" for x in e.members)
                    self._form.addRow("Members", QLabel(names or "(empty)"))
        else:
            title.setText("Select an item in the model tree or click a cell in the view.")
            title.setWordWrap(True)
        self._form.addRow(self._error)
        self.setWidget(page)

        if focus_key:
            for w in page.findChildren(QWidget):
                if w.property("key") == focus_key:
                    w.setFocus()
                    break

    def _common(self, e: Entity) -> None:
        uid = e.uid

        def rename(m: Model, text: str) -> None:
            if not text.strip():
                raise ValueError("name cannot be empty")
            m.get(uid).name = text.strip()

        def set_id(m: Model, text: str) -> None:
            m.get(uid).id = int(text) if text.strip() else None

        self._line("Name", e.name, rename)
        if not isinstance(e, Group):
            self._line("Export ID", "" if e.id is None else str(e.id), set_id).setPlaceholderText(
                "auto")
        if isinstance(e, (Cell, Material)):
            self._color(e)

    def _surface(self, m: Model, s: Surface) -> None:
        self._form.addRow("Type", QLabel(KINDS[s.kind].label))
        for key, value in s.coeffs.items():
            def set_coeff(mm: Model, text: str, key: str = key) -> None:
                mm.surfaces[s.uid].coeffs[key] = _expr(mm, text)
            self._line(key, _text(value), set_coeff)
        self._combo("Boundary", list(BOUNDARY_TYPES), s.boundary,
                    lambda mm, v: setattr(mm.surfaces[s.uid], "boundary", v))
        users = [c.name for c in m.references(s.uid)]
        self._form.addRow("Used by", QLabel(", ".join(users) or "(unused)"))
        self._move_surface(s)

    def _move_surface(self, s: Surface) -> None:
        """Translate / rotate the surface in place (rotations turn it into a plane/quadric)."""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        shift = QLineEdit()
        shift.setPlaceholderText("translate dx, dy, dz")
        turn = QLineEdit()
        turn.setPlaceholderText("rotate about x, y, z [deg]")
        apply = QPushButton("Move surface")
        for w in (shift, turn, apply):
            lay.addWidget(w)

        def move(mm: Model) -> None:
            r = mm.resolver()
            t = [r(v) for v in _exprs(mm, shift.text(), 3)] if shift.text().strip() else [0] * 3
            a = [r(v) for v in _exprs(mm, turn.text(), 3)] if turn.text().strip() else [0] * 3
            surf = mm.surfaces[s.uid]
            values = {k: r(v) for k, v in surf.coeffs.items()}
            kind, coeffs = move_surface(surf.kind, surf.coeffs, values, t, a)
            surf.kind, surf.coeffs = kind, {p: coeffs[p] for p in KINDS[kind].params}

        apply.clicked.connect(lambda: self._commit("Move surface", move))
        self._form.addRow("Move", box)

    def _material(self, mat: Material) -> None:
        uid = mat.uid

        def get(mm: Model) -> Material:
            return mm.materials[uid]

        self._line("Density", _text(mat.density), lambda mm, t: setattr(get(mm), "density",
                                                                          _expr(mm, t)))
        self._combo("Density units", list(DENSITY_UNITS), mat.density_units,
                    lambda mm, v: setattr(get(mm), "density_units", v))
        self._combo("Fractions", list(FRACTION_TYPES), mat.fraction_type,
                    lambda mm, v: setattr(get(mm), "fraction_type", v),
                    ["atom (ao)", "weight (wo)"])

        def set_components(mm: Model, text: str) -> None:
            comps = []
            for line in text.splitlines():
                parts = line.replace(",", " ").split()
                if not parts:
                    continue
                if len(parts) != 2:
                    raise ValueError(f"expected 'name fraction', got {line!r}")
                parse_name(parts[0])
                comps.append(Component(name=parts[0], fraction=_expr(mm, parts[1])))
            if not comps:
                raise ValueError("a material needs at least one component")
            get(mm).components = comps

        self._block("Components", "\n".join(f"{c.name} {_text(c.fraction)}"
                                             for c in mat.components), set_components,
                    "U235 0.03\nU238 0.97\nO 2   (elements expand to natural isotopes)")
        self._line("Temperature [K]", _text(mat.temperature),
                   lambda mm, t: setattr(get(mm), "temperature", _opt_expr(mm, t)))
        self._line("S(α,β)", ", ".join(mat.thermal), lambda mm, t: setattr(
            get(mm), "thermal", [x.strip() for x in t.split(",") if x.strip()])
        ).setPlaceholderText("e.g. H_in_H2O")
        self._check("Depletable", mat.depletable, lambda mm, v: setattr(get(mm), "depletable", v))
        self._line("Volume [cm³]", _text(mat.volume),
                   lambda mm, t: setattr(get(mm), "volume", _opt_expr(mm, t))
                   ).setPlaceholderText("Tools > Estimate volumes")

    def _cell(self, m: Model, c: Cell) -> None:
        uid = c.uid
        names = {s.uid: s.name for s in m.surfaces.values()}

        def set_region(mm: Model, text: str) -> None:
            mm.cells[uid].region = parse_region(text, mm.surface_uid)

        self._line("Region", format_region(c.region, names.__getitem__), set_region
                   ).setPlaceholderText("e.g. -fuel_or & +clad_ir   (empty = everywhere)")
        targets = {"material": m.materials, "universe": m.universes, "lattice": m.lattices}

        def set_kind(mm: Model, kind: str) -> None:
            cell = mm.cells[uid]
            if kind == "void":
                cell.fill_kind, cell.fill = "void", None
                cell.translation = cell.rotation = None
                return
            pool = {"material": mm.materials, "universe": mm.universes,
                    "lattice": mm.lattices}[kind]
            if not pool:
                raise ValueError(f"no {kind} to fill with; create one first")
            cell.fill_kind, cell.fill = kind, next(iter(pool))
            if kind == "material":
                cell.translation = cell.rotation = None

        self._combo("Fill", list(FILL_KINDS), c.fill_kind, set_kind)
        if c.fill_kind != "void":
            pool = targets[c.fill_kind]
            self._combo(c.fill_kind.capitalize(), list(pool), c.fill or "",
                        lambda mm, v: setattr(mm.cells[uid], "fill", v),
                        [e.name for e in pool.values()])
        self._line("Temperature [K]", _text(c.temperature),
                   lambda mm, t: setattr(mm.cells[uid], "temperature", _opt_expr(mm, t)))
        if c.fill_kind in ("universe", "lattice"):
            for attr, label, hint in (("translation", "Fill translation", "dx, dy, dz"),
                                      ("rotation", "Fill rotation [deg]", "about x, y, z")):
                def set_tr(mm: Model, t: str, attr: str = attr) -> None:
                    setattr(mm.cells[uid], attr, _exprs(mm, t, 3) if t.strip() else None)
                value = getattr(c, attr)
                self._line(label, ", ".join(_text(v) for v in value) if value else "", set_tr
                           ).setPlaceholderText(hint)

        def move(mm: Model, target: str) -> None:
            mm.universe_of(uid).cells.remove(uid)
            mm.universes[target].cells.append(uid)

        self._combo("Universe", list(m.universes), m.universe_of(uid).uid, move,
                    [u.name for u in m.universes.values()])

    def _lattice(self, m: Model, lat: RectLattice) -> None:
        uid = lat.uid
        for i, axis in enumerate("xy"):
            def set_ll(mm: Model, t: str, i: int = i) -> None:
                ll = list(mm.lattices[uid].lower_left)
                ll[i] = _expr(mm, t)
                mm.lattices[uid].lower_left = (ll[0], ll[1])

            def set_pitch(mm: Model, t: str, i: int = i) -> None:
                p = list(mm.lattices[uid].pitch)
                p[i] = _expr(mm, t)
                mm.lattices[uid].pitch = (p[0], p[1])

            self._line(f"Lower left {axis}", _text(lat.lower_left[i]), set_ll)
            self._line(f"Pitch {axis}", _text(lat.pitch[i]), set_pitch)
        self._combo("Outer", ["", *m.universes], lat.outer or "",
                    lambda mm, v: setattr(mm.lattices[uid], "outer", v or None),
                    ["(none: undefined)", *(u.name for u in m.universes.values())])
        editor = LatticeEditor(m, lat, lambda fn: self._commit("Edit lattice", fn),
                               self._paint_universe)
        editor.paint_changed.connect(lambda u: setattr(self, "_paint_universe", u))
        self._form.addRow(editor)

        def set_grid(mm: Model, text: str) -> None:
            rows = [[mm.find("universe", n.strip()).uid for n in line.split(",")]
                    for line in text.splitlines() if line.strip()]
            mm.lattices[uid].universes = rows[::-1]  # text is top row first

        grid = "\n".join(", ".join(m.universes[u].name for u in row)
                         for row in reversed(lat.universes))
        self._block("Universes", grid, set_grid, "top row first; universe names separated by commas")

    def _hex_lattice(self, m: Model, lat: HexLattice) -> None:
        uid = lat.uid

        def get(mm: Model) -> HexLattice:
            hexlat = mm.lattices[uid]
            assert isinstance(hexlat, HexLattice)
            return hexlat

        for i, axis in enumerate("xy"):
            def set_center(mm: Model, t: str, i: int = i) -> None:
                c = list(get(mm).center)
                c[i] = _expr(mm, t)
                get(mm).center = (c[0], c[1])

            self._line(f"Centre {axis}", _text(lat.center[i]), set_center)
        self._line("Pitch", _text(lat.pitch), lambda mm, t: setattr(get(mm), "pitch", _expr(mm, t)))
        self._combo("Orientation", ["y", "x"], lat.orientation,
                    lambda mm, v: setattr(get(mm), "orientation", v),
                    ["y: flat faces ⟂ y", "x: flat faces ⟂ x"])
        self._combo("Outer", ["", *m.universes], lat.outer or "",
                    lambda mm, v: setattr(get(mm), "outer", v or None),
                    ["(none: undefined)", *(u.name for u in m.universes.values())])
        editor = LatticeEditor(m, lat, lambda fn: self._commit("Edit lattice", fn),
                               self._paint_universe)
        editor.paint_changed.connect(lambda u: setattr(self, "_paint_universe", u))
        self._form.addRow(editor)

        def set_rings(mm: Model, text: str) -> None:
            get(mm).rings = [[mm.find("universe", n.strip()).uid for n in line.split(",")]
                             for line in text.splitlines() if line.strip()]

        rings = "\n".join(", ".join(m.universes[u].name for u in ring) for ring in lat.rings)
        self._block("Rings", rings, set_rings,
                    "one ring per line, outermost first; each ring starts at the top (y) or "
                    "right (x) element and runs clockwise")

    def _parameters(self, m: Model) -> None:
        def set_params(mm: Model, text: str) -> None:
            params: dict[str, Expr] = {}
            for line in text.splitlines():
                if not line.strip():
                    continue
                name, sep, value = line.partition("=")
                if not sep:
                    raise ValueError(f"expected 'name = value', got {line!r}")
                params[name.strip()] = validate(value)
            mm.parameters = params

        self._block("Parameters", "\n".join(f"{k} = {_text(v)}" for k, v in m.parameters.items()),
                    set_params, "pitch = 1.26\nr_fuel = 0.325 * pitch")

    def _settings(self, m: Model) -> None:
        st = m.settings

        def set_int(attr: str) -> Commit:
            def fn(mm: Model, t: str) -> None:
                v = int(t)
                if v < 0:
                    raise ValueError(f"{attr} must be positive")
                setattr(mm.settings, attr, v)
            return fn

        def triple(n: int) -> Callable[[Model, str], tuple[Expr, ...]]:
            return lambda mm, t: _exprs(mm, t, n)

        self._line("Particles", str(st.particles), set_int("particles"))
        self._line("Batches", str(st.batches), set_int("batches"))
        self._line("Inactive", str(st.inactive), set_int("inactive"))
        self._line("Source point", ", ".join(_text(v) for v in st.source_point),
                   lambda mm, t: setattr(mm.settings, "source_point", triple(3)(mm, t)))
        box = self._line("Source box", ", ".join(_text(v) for v in st.source_box or ()),
                         lambda mm, t: setattr(mm.settings, "source_box",
                                               triple(6)(mm, t) if t.strip() else None))
        box.setPlaceholderText("x0, y0, z0, x1, y1, z1 (fissionable only); empty = point")
