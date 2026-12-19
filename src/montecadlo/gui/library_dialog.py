"""Add a material from the built-in library (PNNL-15870) or as enriched UO2."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.library import library, to_material, uo2
from ..core.model import Material
from .document import ModelDocument


class LibraryDialog(QDialog):
    def __init__(self, doc: ModelDocument, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add material from library")
        self.doc = doc
        self.tabs = QTabWidget()

        page = QWidget()
        lay = QVBoxLayout(page)
        self.search = QLineEdit(placeholderText="filter…")
        self.list = QListWidget()
        for entry in library().values():
            item = QListWidgetItem(f"{entry.name}  ({entry.density:g} g/cm³, #{entry.number})")
            item.setData(Qt.ItemDataRole.UserRole, entry.key)
            self.list.addItem(item)
        self.list.setCurrentRow(0)
        self.search.textChanged.connect(self._filter)
        self.list.itemDoubleClicked.connect(lambda _item: self.accept())
        lay.addWidget(self.search)
        lay.addWidget(self.list)
        lay.addWidget(QLabel("Source: PNNL-15870 Rev. 2 (2021), element weight fractions."))
        self.tabs.addTab(page, "Compendium")

        fuel = QWidget()
        form = QFormLayout(fuel)
        self.enrichment = QDoubleSpinBox(decimals=3, minimum=0.001, maximum=99.0, value=4.95,
                                         suffix=" wt% U-235")
        self.uo2_density = QDoubleSpinBox(decimals=3, minimum=0.1, maximum=20.0, value=10.4,
                                          suffix=" g/cm³")
        form.addRow("Enrichment", self.enrichment)
        form.addRow("Density", self.uo2_density)
        form.addRow(QLabel("U-234 and U-236 follow the ORNL/SCALE enrichment correlations."))
        self.tabs.addTab(fuel, "UO2 fuel")

        self.error = QLabel()
        self.error.setStyleSheet("color: #e05050;")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        main = QVBoxLayout(self)
        main.addWidget(self.tabs)
        main.addWidget(self.error)
        main.addWidget(buttons)
        self.resize(520, 520)

    def _filter(self, text: str) -> None:
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setHidden(text.lower() not in item.text().lower())

    def material(self) -> Material | None:
        if self.tabs.currentIndex() == 1:
            return uo2(self.enrichment.value(), self.uo2_density.value())
        item = self.list.currentItem()
        if item is None or item.isHidden():
            return None
        return to_material(library()[item.data(Qt.ItemDataRole.UserRole)])

    def accept(self) -> None:
        try:
            material = self.material()
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        if material is None:
            self.error.setText("Select a material.")
            return
        self.doc.edit(f"Add material {material.name}", lambda m: m.add(material))
        self.doc.select(material.uid)
        super().accept()
