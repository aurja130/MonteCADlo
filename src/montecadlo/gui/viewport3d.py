"""Interactive CAD-quality PyVista/VTK viewport with background OCCT meshing."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..core.cad_options import DEFAULT_CAD_VIEW_OPTIONS, CADViewOptions
from ..core.io import from_dict, to_dict
from ..core.mesh import Mesh
from ..core.model import Model


class _Delivery(QObject):
    ready = Signal(object)


class Viewport3D(QWidget):
    """Mesh on a worker; create/update all VTK objects only on the GUI thread.

    ``set_model`` snapshots the model, avoiding races with in-progress edits. A
    sequence token discards results from any model or settings superseded while a
    mesh is being generated. Geometry remains in cm, including clipping planes.
    """

    failed = Signal(str)
    rendered = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        # Importing VTK at module import time would make the core and CLI depend
        # on the optional 3D stack, even for uses that never open this widget.
        from pyvistaqt import QtInteractor

        self.plotter: Any = QtInteractor(self, auto_update=False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter)
        self.model: Model | None = None
        self.options = DEFAULT_CAD_VIEW_OPTIONS
        self.opacity = 1.0
        self._actors: dict[str, Any] = {}
        self._clip: object | None = None
        self._generation = 0
        self._busy = False
        self._pending = False
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mesh3d")
        self._delivery = _Delivery(self)
        self._delivery.ready.connect(self._finished)
        self._timer = QTimer(self, singleShot=True, interval=0)
        self._timer.timeout.connect(self._start)
        self.destroyed.connect(lambda: self._pool.shutdown(wait=False, cancel_futures=True))

    def set_model(self, model: Model | None) -> None:
        self.model = model
        self.schedule()

    def set_options(self, options: CADViewOptions) -> None:
        self.options = options
        self.schedule()

    def set_opacity(self, opacity: float) -> None:
        if not 0 <= opacity <= 1:
            raise ValueError("opacity must be between 0 and 1")
        self.opacity = opacity
        for actor in self._actors.values():
            actor.GetProperty().SetOpacity(opacity)
        self.plotter.render()

    def set_clipping(self, origin: tuple[float, float, float],
                     normal: tuple[float, float, float]) -> None:
        """Keep the halfspace pointed toward by ``normal``."""
        import vtk

        if np.linalg.norm(normal) == 0:
            raise ValueError("clipping normal must be nonzero")
        plane = vtk.vtkPlane()
        plane.SetOrigin(*origin)
        plane.SetNormal(*normal)
        self._clip = plane
        self._apply_clipping()

    def clear_clipping(self) -> None:
        self._clip = None
        self._apply_clipping()

    def _apply_clipping(self) -> None:
        for actor in self._actors.values():
            mapper = actor.GetMapper()
            mapper.RemoveAllClippingPlanes()
            if self._clip is not None:
                mapper.AddClippingPlane(self._clip)
        self.plotter.render()

    def schedule(self) -> None:
        self._generation += 1
        self._timer.start()

    def _start(self) -> None:
        if self._busy:
            self._pending = True
            return
        if self.model is None:
            self._clear()
            return
        snapshot = to_dict(self.model)
        serial = self._generation
        options = self.options
        self._busy = True
        future = self._pool.submit(_generate, snapshot, options)
        future.add_done_callback(lambda f: self._delivery.ready.emit((serial, f)))

    def _finished(self, payload: tuple[int, Future]) -> None:
        serial, future = payload
        self._busy = False
        if serial == self._generation:
            try:
                meshes, colors = future.result()
            except Exception as exc:  # noqa: BLE001 - worker failures reach the UI signal
                self._clear()
                self.failed.emit(str(exc))
            else:
                self._display(meshes, colors)
                self.rendered.emit()
        if self._pending or serial != self._generation:
            self._pending = False
            self._timer.start()

    def _clear(self) -> None:
        for actor in self._actors.values():
            self.plotter.remove_actor(actor, render=False)
        self._actors.clear()
        self.plotter.render()

    def _display(self, meshes: dict[str, Mesh], colors: dict[str, tuple[int, int, int]]) -> None:
        import pyvista as pv

        self._clear()
        for uid, mesh in meshes.items():
            faces = np.column_stack((np.full(len(mesh.triangles), 3), mesh.triangles)).ravel()
            data = pv.PolyData(mesh.vertices, faces)
            self._actors[uid] = self.plotter.add_mesh(
                data, name=uid, color=tuple(c / 255 for c in colors[uid]),
                opacity=self.opacity, smooth_shading=True, split_sharp_edges=True,
                feature_angle=40, reset_camera=False, render=False)
        self._apply_clipping()
        if self._actors:
            self.plotter.reset_camera()
        self.plotter.render()


def _generate(snapshot: dict, options: CADViewOptions
              ) -> tuple[dict[str, Mesh], dict[str, tuple[int, int, int]]]:
    # Keep the optional CAD kernel out of the 2D GUI and CLI import path.
    from ..core.cad_mesh import generate_cad_meshes

    model = from_dict(snapshot)
    meshes = generate_cad_meshes(model, options)
    source = model.materials if options.by == "material" else model.cells
    return meshes, {uid: source[uid].display_color for uid in meshes}
