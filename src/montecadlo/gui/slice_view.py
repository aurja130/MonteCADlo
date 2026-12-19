"""2D slice view: rasterized point classification with pan, zoom, pick and probe."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from PySide6.QtCore import QObject, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import QWidget

from ..core.geometry import AXES, Classification, Geometry, GeometryError, slice_points
from ..core.model import HexLattice, Model
from ..core.region import surfaces_in

BACKGROUND = (48, 50, 56)  # undefined / hidden
VOID = (236, 236, 236)
OVERLAP = (255, 0, 255)
OUTLINE = (20, 20, 20)
SURFACE = (255, 255, 255)
HIGHLIGHT = (255, 210, 0)


@dataclass
class SliceOptions:
    color_by: str = "material"  # or "cell"
    outlines: bool = True
    surfaces: bool = False
    overlaps: bool = False
    selected: str = ""


def _edges(labels: np.ndarray) -> np.ndarray:
    """Pixels whose label differs from the right or lower neighbour."""
    e = np.zeros(labels.shape, bool)
    e[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    e[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return e


def render_slice(model: Model, geo: Geometry, plane: str, center: tuple[float, float],
                 depth: float, scale: float, width: int, height: int,
                 opts: SliceOptions) -> tuple[np.ndarray, Classification]:
    """RGB image (height, width, 3) of a plane section; ``scale`` is cm per pixel."""
    pts = slice_points(plane, center, depth, width * scale, height * scale, width, height)
    hidden_cells, hidden_surfaces = model.hidden_closure()
    sel = opts.selected
    shown = [s for s in model.surfaces if s not in hidden_surfaces] if opts.surfaces else []
    if sel in model.surfaces and sel not in shown:
        shown.append(sel)
    users = _surface_users(model, shown)
    cls = geo.classify(pts, check_overlaps=opts.overlaps,
                       record=frozenset(u for us in users.values() for u in us))

    if opts.color_by == "cell":
        lut = np.array([model.cells[u].display_color for u in geo.cell_uids] + [BACKGROUND],
                       np.uint8).reshape(-1, 3)
        rgb = lut[cls.cell]  # index -1 -> last row (background)
    else:
        lut = np.array([model.materials[u].display_color for u in geo.material_uids] + [VOID],
                       np.uint8).reshape(-1, 3)
        rgb = lut[cls.material]
        rgb[cls.cell < 0] = BACKGROUND
    if hidden_cells:
        hidden_idx = [i for i, u in enumerate(geo.cell_uids) if u in hidden_cells]
        rgb[np.isin(cls.cell, hidden_idx)] = BACKGROUND
    if opts.overlaps:
        rgb[cls.overlap] = OVERLAP
    rgb = rgb.reshape(height, width, 3)
    cells = cls.cell.reshape(height, width)
    if opts.outlines:
        rgb[_edges(cells)] = OUTLINE

    if sel in model.cells or sel in model.materials:
        idx = (geo.cell_uids.index(sel) if sel in model.cells else None)
        mask = (cells == idx) if idx is not None else (
            cls.material.reshape(height, width) == geo.material_uids.index(sel))
        rgb[_edges(mask)] = HIGHLIGHT

    for s in shown:
        trace = _surface_trace(geo, cls, s, users[s], scale, height, width)
        rgb[trace] = HIGHLIGHT if s == sel else SURFACE
    return rgb, cls


def _surface_users(model: Model, surfaces: list[str]) -> dict[str, set[str]]:
    """Universes whose cells use each surface (root for unused surfaces)."""
    wanted = set(surfaces)
    users: dict[str, set[str]] = {s: set() for s in surfaces}
    for u in model.universes.values():
        for c in u.cells:
            for s in surfaces_in(model.cells[c].region):
                if s in wanted:
                    users[s].add(u.uid)
    for s in surfaces:
        users[s] = users[s] or {model.root}
    return users


def _surface_trace(geo: Geometry, cls: Classification, surface: str, universes: set[str],
                   scale: float, h: int, w: int) -> np.ndarray:
    """Pixels where the surface's sign changes, evaluated in the local coordinates of every
    universe instance that uses it. Neighbours from different instances (e.g. adjacent
    lattice elements) are not compared: their local coordinates jump by more than a pixel."""
    n = h * w
    local = np.full((n, 3), np.nan)
    for u in universes:
        level = cls.levels.get(geo.universe_uids.index(u))
        if level is not None:
            idx, x, y, z = level
            local[idx] = np.column_stack([x, y, z])
    valid = ~np.isnan(local[:, 0])
    f = np.zeros(n)
    f[valid] = geo.surface_values(surface, *local[valid].T)
    sign = np.sign(f).reshape(h, w)
    local = local.reshape(h, w, 3)
    valid = valid.reshape(h, w)
    trace = np.zeros((h, w), bool)
    for a, b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                 ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        same_instance = np.abs(local[a] - local[b]).sum(-1) < 3 * scale
        change = (sign[a] != sign[b]) & valid[a] & valid[b] & same_instance
        trace[a] |= change
    return trace


class _Delivery(QObject):
    """Carries finished renders from the worker thread back to the GUI thread."""

    done = Signal(object)


class SliceView(QWidget):
    """Renders on a worker thread; while panning/zooming it renders at half resolution."""

    probed = Signal(str)  # status text for the point under the cursor
    picked = Signal(str)  # uid of the clicked cell ("" for none)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(200, 200)
        self.model: Model | None = None
        self.geometry_: Geometry | None = None
        self.error = ""
        self.plane = "xy"
        self.center = (0.0, 0.0)
        self.depth = 0.0
        self.scale = 0.02  # cm per pixel
        self.options = SliceOptions()
        self._image: QImage | None = None
        self._press: QPointF | None = None
        self._dragged = False
        self._timer = QTimer(self, singleShot=True, interval=0)
        self._timer.timeout.connect(self._render)
        self._idle = QTimer(self, singleShot=True, interval=200)  # back to full resolution
        self._idle.timeout.connect(self.schedule)
        self._fast = False
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slice")
        self._busy = False
        self._pending = False
        self._delivery = _Delivery(self)
        self._delivery.done.connect(self._finished)

    # -- state -----------------------------------------------------------------

    def set_model(self, model: Model) -> None:
        self.model = model
        try:
            self.geometry_ = Geometry(model)
            self.error = ""
        except (GeometryError, ValueError) as exc:
            self.geometry_, self.error = None, str(exc)
        self.schedule()

    def schedule(self, fast: bool = False) -> None:
        """Request a re-render; ``fast`` (during interaction) renders at half resolution."""
        self._fast = fast
        if fast:
            self._idle.start()
        self._timer.start()

    def fit(self, half_size: float) -> None:
        self.center = (0.0, 0.0)
        self.scale = 2.2 * half_size / max(1, min(self.width(), self.height()))
        self.schedule()

    def to_world(self, pos: QPointF) -> tuple[float, float, float]:
        u = self.center[0] + (pos.x() - self.width() / 2) * self.scale
        v = self.center[1] - (pos.y() - self.height() / 2) * self.scale
        p = [0.0, 0.0, 0.0]
        a_u, a_v, a_n = AXES[self.plane]
        p[a_u], p[a_v], p[a_n] = u, v, self.depth
        return p[0], p[1], p[2]

    # -- rendering -------------------------------------------------------------

    def _render(self) -> None:
        if self.model is None or self.geometry_ is None:
            self._image = None
            self.update()
            return
        if self._busy:  # one render at a time; the latest request runs next
            self._pending = True
            return
        factor = 2 if self._fast else 1
        w, h = max(1, self.width() // factor), max(1, self.height() // factor)
        args = (self.model, self.geometry_, self.plane, self.center, self.depth,
                self.scale * factor, w, h, replace(self.options))
        self._busy = True
        future = self._pool.submit(render_slice, *args)
        future.add_done_callback(lambda f: self._delivery.done.emit((f, w, h)))

    def _finished(self, payload) -> None:
        future, w, h = payload
        self._busy = False
        try:
            rgb, _ = future.result()
        except (ValueError, ArithmeticError, KeyError) as exc:  # e.g. bad expressions
            self.error, self._image = str(exc), None
        else:
            self.error = ""
            self._rgb = np.ascontiguousarray(rgb)  # keep the buffer alive for QImage
            image = QImage(self._rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            if (w, h) != (self.width(), self.height()):
                image = image.scaled(self.width(), self.height())
            self._image = image
        self.update()
        if self._pending:
            self._pending = False
            self._timer.start()

    def resizeEvent(self, event) -> None:
        self.schedule()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(*BACKGROUND))
        if self._image is not None:
            p.drawImage(0, 0, self._image)
        p.setPen(QColor(230, 230, 230))
        if self.error:
            p.drawText(self.rect().adjusted(10, 10, -10, -10),
                       Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, self.error)
        self._draw_overlay(p)

    def _draw_overlay(self, p: QPainter) -> None:
        """Axis labels and a scale bar."""
        u_name, v_name = self.plane[0], self.plane[1]
        h = self.height()
        p.setPen(QPen(QColor(255, 255, 255), 2))
        p.drawLine(15, h - 15, 55, h - 15)
        p.drawLine(15, h - 15, 15, h - 55)
        p.drawText(60, h - 10, u_name)
        p.drawText(10, h - 60, v_name)
        target = self.scale * self.width() / 5
        nice = 10 ** np.floor(np.log10(target))
        for m in (5, 2, 1):
            if m * nice <= target:
                nice *= m
                break
        px = nice / self.scale
        x0 = self.width() - 20 - px
        p.drawLine(int(x0), h - 15, int(x0 + px), h - 15)
        p.drawText(int(x0), h - 20, f"{nice:g} cm")

    # -- interaction -----------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:
        pos = event.position()
        before = self.to_world(pos)
        self.scale *= 0.85 ** (event.angleDelta().y() / 120)
        after = self.to_world(pos)
        a_u, a_v, _ = AXES[self.plane]
        self.center = (self.center[0] + before[a_u] - after[a_u],
                       self.center[1] + before[a_v] - after[a_v])
        self.schedule(fast=True)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._press, self._dragged = event.position(), False

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._press is not None:
            d = pos - self._press
            if self._dragged or abs(d.x()) + abs(d.y()) > 3:
                self._dragged = True
                self.center = (self.center[0] - d.x() * self.scale,
                               self.center[1] + d.y() * self.scale)
                self._press = pos
                self.schedule(fast=True)
        self.probed.emit(self.describe(self.to_world(pos)))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._press is not None and not self._dragged and self.geometry_ is not None:
            path = self.geometry_.probe(self.to_world(event.position()))
            self.picked.emit(path[-1].cell or "")
        self._press = None

    def describe(self, point: tuple[float, float, float]) -> str:
        """Probe text: coordinates, universe/lattice path, cell and material."""
        text = "({:.4g}, {:.4g}, {:.4g})".format(*point)
        if self.geometry_ is None or self.model is None:
            return text
        m = self.model
        parts = []
        for step in self.geometry_.probe(point):
            if step.cell is None:
                parts.append(f"{m.universes[step.universe].name}: no cell")
                break
            cell = m.cells[step.cell]
            if step.lattice:
                lat_uid, i, j = step.lattice
                lattice = m.lattices[lat_uid]
                hexagonal = isinstance(lattice, HexLattice)
                if i < 0:
                    where = "outer" if hexagonal and lattice.outer else "outside"
                else:
                    where = f"ring {i}, pos {j}" if hexagonal else f"{i},{j}"
                parts.append(f"{cell.name} → {lattice.name}[{where}]")
            elif cell.fill_kind == "universe":
                parts.append(f"{cell.name} →")
            else:
                fill = m.materials[cell.fill].name if cell.fill_kind == "material" and cell.fill \
                    else "void"
                parts.append(f"cell {cell.name} [{fill}]")
        return f"{text}   " + " ".join(parts)
