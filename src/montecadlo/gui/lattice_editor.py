"""Graphical editor for the universe layout of rectangular and hexagonal lattices.

The editor works on a private copy of the layout while a stroke is in progress; a whole
stroke (press to release) or one size change is handed to ``commit`` as one model edit.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QHelpEvent,
    QIcon,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSpinBox,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..core import hexgrid
from ..core.model import HexLattice, Model, RectLattice

LatticeCommit = Callable[[Callable[[Model], None]], None]
Index = tuple[int, int]  # grid[i][j]: rect (iy, ix), hex (ring, position)
MARGIN = 6
MAX_SIZE = 99


def short_label(name: str) -> str:
    """Initials of a multi-word name, else its first three characters."""
    words = name.replace("_", " ").split()
    if len(words) > 1:
        return "".join(w[0] for w in words[:3]).upper()
    return name[:3]


def resize_rect(grid: list[list[str]], nx: int, ny: int, fill: str) -> list[list[str]]:
    """Keep the overlap; new positions get ``fill``; shrinking drops top rows/right columns."""
    rows = [row[:nx] + [fill] * (nx - len(row[:nx])) for row in grid[:ny]]
    return rows + [[fill] * nx for _ in range(ny - len(rows))]


def resize_hex(rings: list[list[str]], n: int, fill: str) -> list[list[str]]:
    """Add rings outside (filled with ``fill``) or remove outer rings; inner rings are kept."""
    new = [[fill] * hexgrid.ring_size(k) for k in range(n - 1, len(rings) - 1, -1)]
    return new + [list(r) for r in rings[max(0, len(rings) - n):]]


class LatticeCanvas(QWidget):
    """Draws every lattice position and reports mouse strokes as grid indices."""

    painted = Signal(int, int)  # position under a left-button stroke
    stroke_finished = Signal()
    picked = Signal(int, int)  # position under a right click

    def __init__(self, model: Model, grid: list[list[str]], orientation: str | None,
                 aspect: float = 1.0):
        """``orientation`` is the hex orientation, None for a rectangular lattice whose
        cells are ``aspect`` (pitch y / pitch x) times as high as wide."""
        super().__init__()
        self.model = model
        self.grid = grid
        self.orientation = orientation
        self.aspect = aspect
        self.polygons: dict[Index, QPolygonF] = {}  # screen outline of every position
        self._world: dict[Index, list[tuple[float, float]]] = {}
        self._axial: dict[tuple[int, int], Index] = {}
        self._scale, self._mid = 1.0, (0.0, 0.0)
        self._stroking = False
        self.setMouseTracking(True)
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._build()

    def sizeHint(self) -> QSize:
        return QSize(300, 300)

    # -- geometry --------------------------------------------------------------

    def _build(self) -> None:
        """World outlines (one pitch = 1, y up, hex centre at the origin) of every position."""
        self._world.clear()
        if self.orientation is None:
            h = self.aspect
            for iy, row in enumerate(self.grid):
                for ix in range(len(row)):
                    self._world[(iy, ix)] = [(ix, iy * h), (ix + 1, iy * h),
                                             (ix + 1, (iy + 1) * h), (ix, (iy + 1) * h)]
        else:
            e1, e2 = hexgrid.basis(self.orientation, 1.0)
            r = 1 / math.sqrt(3)  # circumradius for a unit flat-to-flat width
            start = 0.0 if self.orientation == "y" else 30.0
            corners = [(r * math.cos(math.radians(start + 60 * k)),
                        r * math.sin(math.radians(start + 60 * k))) for k in range(6)]
            self._axial.clear()
            for ri, ring in enumerate(hexgrid.ring_positions(len(self.grid))):
                for p, (a, b) in enumerate(ring):
                    cx, cy = a * e1 + b * e2
                    self._world[(ri, p)] = [(cx + dx, cy + dy) for dx, dy in corners]
                    self._axial[(a, b)] = (ri, p)
        self._fit()

    def _fit(self) -> None:
        pts = [pt for poly in self._world.values() for pt in poly]
        if not pts:
            self.polygons = {}
            return
        xs, ys = [x for x, _ in pts], [y for _, y in pts]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        self._scale = max(1e-6, min((self.width() - 2 * MARGIN) / w,
                                    (self.height() - 2 * MARGIN) / h))
        self._mid = ((max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2)
        self.polygons = {idx: QPolygonF([self.to_screen(x, y) for x, y in poly])
                         for idx, poly in self._world.items()}

    def to_screen(self, x: float, y: float) -> QPointF:
        """Widget coordinates of the world point (x, y) in pitch units."""
        return QPointF(self.width() / 2 + self._scale * (x - self._mid[0]),
                       self.height() / 2 - self._scale * (y - self._mid[1]))

    def index_at(self, pos: QPointF) -> Index | None:
        x = (pos.x() - self.width() / 2) / self._scale + self._mid[0]
        y = (self.height() / 2 - pos.y()) / self._scale + self._mid[1]
        if self.orientation is None:
            ix, iy = math.floor(x), math.floor(y / self.aspect)
            inside = 0 <= iy < len(self.grid) and 0 <= ix < len(self.grid[iy])
            return (iy, ix) if inside else None
        e1, e2 = hexgrid.basis(self.orientation, 1.0)
        a, b = hexgrid.nearest(np.array([x]), np.array([y]), e1, e2)
        return self._axial.get((int(a[0]), int(b[0])))

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._fit()
        super().resizeEvent(event)

    # -- drawing ---------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(40, 40, 40), 1))
        font = QFont(p.font())
        font.setPixelSize(max(1, round(0.26 * self._scale)))
        font.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
        p.setFont(font)
        show_labels = self._scale >= 16
        for (i, j), poly in self.polygons.items():
            u = self.model.universes.get(self.grid[i][j])
            color = QColor(*u.display_color) if u else QColor(128, 128, 128)
            p.setBrush(color)
            p.drawPolygon(poly)
            if show_labels and u:
                p.setPen(QColor(0, 0, 0) if color.lightness() > 120 else QColor(255, 255, 255))
                p.drawText(poly.boundingRect(), Qt.AlignmentFlag.AlignCenter, short_label(u.name))
                p.setPen(QPen(QColor(40, 40, 40), 1))
        p.end()

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip and isinstance(event, QHelpEvent):
            idx = self.index_at(QPointF(event.pos()))
            if idx is None:
                QToolTip.hideText()
            else:
                i, j = idx
                u = self.model.universes.get(self.grid[i][j])
                where = (f"(ix, iy) = ({j}, {i})" if self.orientation is None
                         else f"(ring, position) = ({i}, {j}), ring 0 = outermost")
                QToolTip.showText(event.globalPos(), f"{u.name if u else '?'}\n{where}", self)
            return True
        return super().event(event)

    # -- mouse -----------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        idx = self.index_at(event.position())
        if event.button() == Qt.MouseButton.LeftButton:
            self._stroking = True
            if idx is not None:
                self.painted.emit(*idx)
        elif event.button() == Qt.MouseButton.RightButton and idx is not None:
            self.picked.emit(*idx)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._stroking:
            idx = self.index_at(event.position())
            if idx is not None:
                self.painted.emit(*idx)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._stroking:
            self._stroking = False
            self.stroke_finished.emit()


class LatticeEditor(QWidget):
    """Universe palette, size controls and a paintable picture of one lattice.

    Left-click/drag paints the selected universe, right-click picks the universe under
    the cursor. ``commit`` receives one model edit per stroke or size change.
    """

    paint_changed = Signal(str)  # uid of the selected paint universe

    def __init__(self, model: Model, lattice: RectLattice | HexLattice, commit: LatticeCommit,
                 paint: str | None = None):
        super().__init__()
        self._uid = lattice.uid
        self._commit = commit
        self._dirty = False
        hexagonal = isinstance(lattice, HexLattice)

        self.palette_box = QComboBox()
        self.palette_box.setProperty("key", "Paint universe")
        for u in model.universes.values():
            if u.uid != model.root:
                icon = QPixmap(12, 12)
                icon.fill(QColor(*u.display_color))
                self.palette_box.addItem(QIcon(icon), u.name, u.uid)
        self.palette_box.setCurrentIndex(max(0, self.palette_box.findData(paint)))
        self.palette_box.currentIndexChanged.connect(
            lambda i: self.paint_changed.emit(self.palette_box.itemData(i)))

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Paint"))
        controls.addWidget(self.palette_box, 1)
        if hexagonal:
            grid = [list(r) for r in lattice.rings]
            self.rings = self._spin(controls, "Rings", "Lattice rings", len(grid))
            self.rings.valueChanged.connect(self._resize_hex)
            self.canvas = LatticeCanvas(model, grid, lattice.orientation)
        else:
            grid = [list(r) for r in lattice.universes]
            nx, ny = lattice.shape
            self.nx = self._spin(controls, "nx", "Lattice nx", nx)
            self.ny = self._spin(controls, "ny", "Lattice ny", ny)
            self.nx.valueChanged.connect(self._resize_rect)
            self.ny.valueChanged.connect(self._resize_rect)
            r = model.resolver()
            self.canvas = LatticeCanvas(model, grid, None,
                                        float(r(lattice.pitch[1])) / float(r(lattice.pitch[0])))
        self.canvas.painted.connect(self._paint_at)
        self.canvas.stroke_finished.connect(self._finish_stroke)
        self.canvas.picked.connect(self._pick)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(controls)
        lay.addWidget(self.canvas, 1)

    @staticmethod
    def _spin(controls: QHBoxLayout, label: str, key: str, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(1, MAX_SIZE)
        spin.setValue(value)
        spin.setKeyboardTracking(False)  # typed values apply on Enter / focus loss
        spin.setProperty("key", key)
        controls.addWidget(QLabel(label))
        controls.addWidget(spin)
        return spin

    @property
    def paint(self) -> str | None:
        return self.palette_box.currentData()

    def _paint_at(self, i: int, j: int) -> None:
        if self.paint and self.canvas.grid[i][j] != self.paint:
            self.canvas.grid[i][j] = self.paint
            self._dirty = True
            self.canvas.update()

    def _finish_stroke(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        grid, uid = [list(r) for r in self.canvas.grid], self._uid

        def apply(m: Model) -> None:
            lat = m.lattices[uid]
            if isinstance(lat, HexLattice):
                lat.rings = grid
            else:
                lat.universes = grid

        self._commit(apply)

    def _pick(self, i: int, j: int) -> None:
        index = self.palette_box.findData(self.canvas.grid[i][j])
        if index >= 0:
            self.palette_box.setCurrentIndex(index)

    def _resize_rect(self) -> None:
        nx, ny, fill, uid = self.nx.value(), self.ny.value(), self.paint, self._uid

        def apply(m: Model) -> None:
            lat = m.lattices[uid]
            assert isinstance(lat, RectLattice) and fill is not None
            lat.universes = resize_rect(lat.universes, nx, ny, fill)

        self._commit(apply)

    def _resize_hex(self, n: int) -> None:
        fill, uid = self.paint, self._uid

        def apply(m: Model) -> None:
            lat = m.lattices[uid]
            assert isinstance(lat, HexLattice) and fill is not None
            lat.rings = resize_hex(lat.rings, n, fill)

        self._commit(apply)
