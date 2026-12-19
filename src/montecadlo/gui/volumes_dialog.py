"""Tools > Estimate volumes: stochastic cell/material volumes and masses."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QHBoxLayout, QLabel, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from ..core.geometry import GeometryError, model_extent
from ..core.model import Model
from ..core.volumes import VolumeResult, estimate_volumes, mass_density
from .document import ModelDocument


class VolumesDialog(QDialog):
    def __init__(self, doc: ModelDocument, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Estimate volumes")
        self.doc = doc
        self.estimate: VolumeResult | None = None
        h = round(1.05 * model_extent(doc.model), 3)
        form = QFormLayout()
        self.bounds: list[QDoubleSpinBox] = []
        for axis in "xyz":
            row = QHBoxLayout()
            for value in (-h, h):
                box = QDoubleSpinBox(decimals=4, minimum=-1e7, maximum=1e7, value=value)
                self.bounds.append(box)
                row.addWidget(box)
            form.addRow(f"{axis} range [cm]", row)
        self.samples = QSpinBox(minimum=1000, maximum=100_000_000, value=1_000_000,
                                singleStep=100_000)
        form.addRow("Samples", self.samples)
        form.addRow(QLabel("For 2D models (infinite in z) use a z range of 1 cm to get "
                           "volumes per cm of height."))
        run = QPushButton("Run")
        run.clicked.connect(self.run)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Material", "Volume [cm³]", "± 1σ", "Mass [g]"])
        self.status = QLabel()
        self.store = QPushButton("Store material volumes in the model")
        self.store.setEnabled(False)
        self.store.clicked.connect(self.store_volumes)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(run)
        layout.addWidget(self.table)
        layout.addWidget(self.status)
        layout.addWidget(self.store)
        layout.addWidget(buttons)
        self.resize(620, 520)

    def run(self) -> None:
        values = [b.value() for b in self.bounds]
        lower, upper = values[0::2], values[1::2]
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.estimate = estimate_volumes(self.doc.model, lower, upper, self.samples.value())
        except (ValueError, GeometryError) as exc:
            self.status.setText(str(exc))
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self._show(self.doc.model, self.estimate)

    def _show(self, m: Model, res: VolumeResult) -> None:
        r = m.resolver()
        self.table.setRowCount(len(res.materials))
        for row, (uid, est) in enumerate(res.materials.items()):
            mat = m.materials[uid]
            cells = [mat.name, f"{est.volume:.6g}", f"{est.std:.2g}",
                     f"{est.volume * mass_density(mat, r):.6g}"]
            for col, text in enumerate(cells):
                self.table.setItem(row, col, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.status.setText(f"{res.samples} samples in {res.box_volume:.6g} cm³; "
                            f"undefined volume {res.undefined.volume:.4g} cm³")
        self.store.setEnabled(True)

    def store_volumes(self) -> None:
        if self.estimate is None:
            return
        volumes = {u: float(f"{e.volume:.6g}") for u, e in self.estimate.materials.items()
                   if e.volume > 0}

        def apply(m: Model) -> None:
            for uid, v in volumes.items():
                if uid in m.materials:
                    m.materials[uid].volume = v

        self.doc.edit("Store material volumes", apply)
        self.status.setText(f"Stored volumes for {len(volumes)} materials.")
