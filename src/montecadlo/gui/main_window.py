"""Main window: model tree, slice view, properties, export preview."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QTabWidget,
    QToolBar,
)

from .. import __version__
from ..core import io
from ..core.geometry import check_geometry, model_extent
from ..core.model import Model
from ..export import EXPORTERS
from ..importers import IMPORTERS
from ..templates import TEMPLATES
from .document import ModelDocument
from .model_tree import ModelTree
from .preview import PreviewPanel
from .properties import PropertiesPanel
from .slice_view import SliceView
from .view3d_panel import View3DPanel
from .volumes_dialog import VolumesDialog

FILE_FILTER = "MonteCADlo project (*.mcad.json *.json)"
IMPORT_FILTERS = {
    "openmc": ("OpenMC XML", "OpenMC model/geometry (model.xml geometry.xml);;XML (*.xml)"),
    "serpent": ("Serpent 2", "Serpent input (*);;All files (*)"),
    "mcnp": ("MCNP", "MCNP input (*.mcnp *.inp *.i);;All files (*)"),
    "phits": ("PHITS", "PHITS input (*.phits *.inp);;All files (*)"),
    "gdml": ("GEANT4 GDML", "GDML (*.gdml *.xml);;All files (*)"),
}


class MainWindow(QMainWindow):
    def __init__(self, model: Model | None = None, path: Path | None = None):
        super().__init__()
        self.doc = ModelDocument()
        self.view = SliceView()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.view, "2D slice")
        self.tabs.addTab(QLabel("The 3D viewport loads when selected."), "3D")
        self._view3d: View3DPanel | None = None
        self.tabs.currentChanged.connect(self._activate_view)
        self.setCentralWidget(self.tabs)
        self.tree = ModelTree(self.doc)
        self.props = PropertiesPanel(self.doc)
        self.preview = PreviewPanel(self.doc)
        self._dock("Model", self.tree, Qt.DockWidgetArea.LeftDockWidgetArea)
        self._dock("Properties", self.props, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.preview_dock = self._dock("Export preview", self.preview,
                                       Qt.DockWidgetArea.RightDockWidgetArea)
        self._probe = QLabel()
        self.statusBar().addWidget(self._probe, 1)

        self.doc.changed.connect(self._model_changed)
        self.doc.path_changed.connect(self._update_title)
        self.doc.undo_stack.cleanChanged.connect(self._update_title)
        self.doc.selection_changed.connect(self._selection_changed)
        self.view.probed.connect(self._probe.setText)
        self.view.picked.connect(self.doc.select)

        self._build_menus()
        self._build_toolbar()
        self.resize(1400, 850)
        self.doc.load(model or TEMPLATES["pincell"][1](), path)
        self.fit()

    def _dock(self, title: str, widget, area) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        return dock

    # -- menus / toolbar ---------------------------------------------------------

    def _build_menus(self) -> None:
        file = self.menuBar().addMenu("&File")
        file.addAction("&New", QKeySequence.StandardKey.New, lambda: self._replace(Model(), None))
        templates = file.addMenu("New from &template")
        for title, factory in TEMPLATES.values():
            templates.addAction(title, lambda f=factory: self._replace(f(), None))
        file.addAction("&Open…", QKeySequence.StandardKey.Open, self.open)
        imports = file.addMenu("&Import")
        for key, (label, _) in IMPORT_FILTERS.items():
            imports.addAction(label + "…", lambda k=key: self.import_model(k))
        file.addAction("&Save", QKeySequence.StandardKey.Save, self.save)
        file.addAction("Save &as…", QKeySequence.StandardKey.SaveAs, self.save_as)
        file.addSeparator()
        export = file.addMenu("&Export")
        for key, exp in EXPORTERS.items():
            if key == "stl":
                export.addAction("STL per material…", lambda: self.export("stl"))
                export.addAction("STL per cell…", lambda: self.export("stl", stl_by="cell"))
            else:
                export.addAction(exp.label + "…", lambda k=key: self.export(k))
        file.addSeparator()
        file.addAction("&Quit", QKeySequence.StandardKey.Quit, self.close)

        edit = self.menuBar().addMenu("&Edit")
        undo = self.doc.undo_stack.createUndoAction(self, "&Undo")
        undo.setShortcut(QKeySequence.StandardKey.Undo)
        redo = self.doc.undo_stack.createRedoAction(self, "&Redo")
        redo.setShortcut(QKeySequence.StandardKey.Redo)
        edit.addAction(undo)
        edit.addAction(redo)

        view = self.menuBar().addMenu("&View")
        view.addAction("&Fit", "F", self.fit)
        view.addAction("3D viewport", lambda: self.tabs.setCurrentIndex(1))
        for dock in self.findChildren(QDockWidget):
            view.addAction(dock.toggleViewAction())

        tools = self.menuBar().addMenu("&Tools")
        tools.addAction("&Check geometry (overlaps / gaps)", self.check_geometry)
        tools.addAction("Estimate &volumes…", lambda: VolumesDialog(self.doc, self).exec())

        help_ = self.menuBar().addMenu("&Help")
        help_.addAction("&About", lambda: QMessageBox.about(
            self, "MonteCADlo", f"MonteCADlo {__version__}\n\nBuild Monte Carlo transport "
            "models and export them to OpenMC, Serpent and more.\nMIT licensed."))

    def _build_toolbar(self) -> None:
        bar = QToolBar("View")
        bar.setObjectName("view-toolbar")
        self.addToolBar(bar)
        bar.addWidget(QLabel(" Plane "))
        self.plane = QComboBox()
        self.plane.addItems(["xy", "xz", "yz"])
        self.plane.currentTextChanged.connect(self._set_plane)
        bar.addWidget(self.plane)
        self.depth_label = QLabel(" z = ")
        bar.addWidget(self.depth_label)
        self.depth = QDoubleSpinBox(decimals=4, minimum=-1e6, maximum=1e6, singleStep=0.1,
                                    suffix=" cm")
        self.depth.valueChanged.connect(self._set_depth)
        bar.addWidget(self.depth)
        bar.addSeparator()
        bar.addWidget(QLabel(" Colour by "))
        color_by = QComboBox()
        color_by.addItems(["material", "cell"])
        color_by.currentTextChanged.connect(lambda t: self._set_option("color_by", t))
        bar.addWidget(color_by)
        for label, attr, default in (("Outlines", "outlines", True), ("Surfaces", "surfaces", False),
                                     ("Overlaps", "overlaps", False)):
            box = QCheckBox(label)
            box.setChecked(default)
            box.toggled.connect(lambda on, a=attr: self._set_option(a, on))
            bar.addWidget(box)
        bar.addSeparator()
        fit = QAction("Fit", self)
        fit.triggered.connect(self.fit)
        bar.addAction(fit)

    def _set_plane(self, plane: str) -> None:
        self.view.plane = plane
        self.depth_label.setText(f" { {'xy': 'z', 'xz': 'y', 'yz': 'x'}[plane]} = ")
        self.view.schedule()

    def _set_depth(self, value: float) -> None:
        self.view.depth = value
        self.view.schedule()

    def _set_option(self, attr: str, value) -> None:
        setattr(self.view.options, attr, value)
        self.view.schedule()

    # -- document events ---------------------------------------------------------
    def _activate_view(self, index: int) -> None:
        if index != 1 or self._view3d is not None:
            return

        self._view3d = View3DPanel(self)
        placeholder = self.tabs.widget(1)
        assert placeholder is not None
        self.tabs.removeTab(1)
        self.tabs.insertTab(1, self._view3d, "3D")
        self.tabs.setCurrentIndex(1)
        placeholder.deleteLater()
        self._view3d.set_model(self.doc.model)


    def _model_changed(self) -> None:
        self.view.set_model(self.doc.model)
        if self._view3d is not None:
            self._view3d.set_model(self.doc.model)
        self._update_title()

    def _selection_changed(self, uid: str) -> None:
        self.view.options.selected = uid
        self.view.schedule()

    def _update_title(self, *_args) -> None:
        name = self.doc.path.name if self.doc.path else "unsaved"
        star = "*" if self.doc.modified else ""
        self.setWindowTitle(f"{self.doc.model.name} [{name}]{star} — MonteCADlo")

    def fit(self) -> None:
        try:
            self.view.fit(model_extent(self.doc.model))
        except ValueError:
            self.view.fit(10.0)

    # -- file operations -----------------------------------------------------------

    def _confirm_discard(self) -> bool:
        if not self.doc.modified:
            return True
        answer = QMessageBox.question(
            self, "MonteCADlo", "Save changes to the current model?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Save:
            return self.save()
        return answer == QMessageBox.StandardButton.Discard

    def _replace(self, model: Model, path: Path | None) -> None:
        if self._confirm_discard():
            self.doc.load(model, path)
            self.fit()

    def open(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Open project", "", FILE_FILTER)
        if name:
            self.open_path(Path(name))

    def open_path(self, path: Path) -> None:
        try:
            model = io.load(path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "MonteCADlo", f"Cannot open {path}:\n{exc}")
            return
        self._replace(model, path)

    def import_model(self, key: str) -> None:
        label, file_filter = IMPORT_FILTERS[key]
        name, _ = QFileDialog.getOpenFileName(self, f"Import {label}", "", file_filter)
        if name:
            self.import_path(Path(name), key)

    def import_path(self, path: Path, key: str) -> None:
        if not self._confirm_discard():
            return
        label = IMPORT_FILTERS[key][0]
        try:
            model, warnings = IMPORTERS[key](path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, f"Import {label}", f"Cannot import {path}:\n{exc}")
            return
        self.doc.load(model, None)  # imported models are new, unsaved projects
        self.fit()
        if warnings:
            QMessageBox.warning(self, f"Import {label}", "\n".join(warnings))

    def save(self) -> bool:
        if self.doc.path is None:
            return self.save_as()
        self.doc.save()
        return True

    def save_as(self) -> bool:
        name, _ = QFileDialog.getSaveFileName(self, "Save project", "model.mcad.json", FILE_FILTER)
        if not name:
            return False
        self.doc.save(Path(name))
        return True

    def export(self, key: str, *, stl_by: str = "material") -> None:
        exporter = EXPORTERS[key]
        if key == "stl":
            from ..core.mesh import MeshOptions

            result = exporter.export(self.doc.model, self.preview.profile,
                                     options=MeshOptions(by=stl_by))
        else:
            result = exporter.export(self.doc.model, self.preview.profile)
        issues = "\n".join(str(i) for i in result.issues)
        if not result.ok:
            QMessageBox.critical(self, "Export failed", f"{exporter.label}:\n\n{issues}")
            return
        directory = QFileDialog.getExistingDirectory(self, f"Export {exporter.label} to directory")
        if not directory:
            return
        written = []
        for name, contents in result.files.items():
            target = Path(directory) / name
            if isinstance(contents, bytes):
                target.write_bytes(contents)
            else:
                target.write_text(contents, encoding="utf-8")
            written.append(str(target))
        message = "Wrote:\n" + "\n".join(written) + (f"\n\nWarnings:\n{issues}" if issues else "")
        QMessageBox.information(self, "Export", message)

    def check_geometry(self) -> None:
        h = 1.05 * model_extent(self.doc.model)
        try:
            res = check_geometry(self.doc.model, (-h, -h, -h), (h, h, h), samples=200_000)
        except ValueError as exc:
            QMessageBox.critical(self, "Check geometry", str(exc))
            return
        lines = [f"Sampled {res.samples} points in a {2 * h:.4g} cm cube around the origin.",
                 f"Undefined (no cell): {res.undefined}",
                 f"In overlapping cells: {res.overlaps}"]
        lines += [f"  overlap at ({p[0]:.4g}, {p[1]:.4g}, {p[2]:.4g})" for p in res.overlap_points]
        if res.undefined:
            lines.append("Undefined points are expected outside the outer boundary.")
        QMessageBox.information(self, "Check geometry", "\n".join(lines))

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._confirm_discard():
            event.accept()
        else:
            event.ignore()
