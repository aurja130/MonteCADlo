"""Controls for the optional 3D viewport: opacity and an axis-aligned clipping plane."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..core.model import Model
from .viewport3d import Viewport3D


class View3DPanel(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Opacity"))
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(100)
        self.opacity.setToolTip("3D material transparency")
        bar.addWidget(self.opacity, 2)
        bar.addWidget(QLabel("Clip"))
        self.axis = QComboBox()
        self.axis.addItems(["None", "+X", "−X", "+Y", "−Y", "+Z", "−Z"])
        bar.addWidget(self.axis)
        self.position = QDoubleSpinBox(decimals=3, minimum=-1e6, maximum=1e6,
                                       suffix=" cm", singleStep=1.0)
        bar.addWidget(self.position)
        layout.addLayout(bar)
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        try:
            self.viewport: Viewport3D | None = Viewport3D(self)
        except (ImportError, RuntimeError) as exc:
            self.viewport = None
            self.error.setText(f"3D viewport unavailable: {exc}. Install montecadlo[3d].")
            return
        layout.addWidget(self.viewport, 1)
        viewport = self.viewport
        self.opacity.valueChanged.connect(lambda value: viewport.set_opacity(value / 100))
        self.axis.currentTextChanged.connect(self._clip)
        self.position.valueChanged.connect(self._clip)
        self.viewport.failed.connect(self.error.setText)
        self.viewport.rendered.connect(lambda: self.error.setText(""))

    def set_model(self, model: Model) -> None:
        if self.viewport is not None:
            self.viewport.set_model(model)

    def _clip(self, *_args) -> None:
        if self.viewport is None:
            return
        axis = self.axis.currentText()
        if axis == "None":
            self.viewport.clear_clipping()
            return
        direction = 1.0 if axis[0] == "+" else -1.0
        coordinate = "XYZ".index(axis[1])
        normal = [0.0, 0.0, 0.0]
        origin = [0.0, 0.0, 0.0]
        normal[coordinate] = direction
        origin[coordinate] = self.position.value()
        self.viewport.set_clipping(tuple(origin), tuple(normal))
