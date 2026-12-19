"""Live preview of the exported input and its capability issues."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..export import EXPORTERS, DataProfile, all_profiles
from ..export.profiles import builtin_profiles
from .document import ModelDocument


class PreviewPanel(QWidget):
    def __init__(self, doc: ModelDocument):
        super().__init__()
        self.doc = doc
        self.code = QComboBox()
        for key, exp in EXPORTERS.items():
            self.code.addItem(exp.label, key)
        try:
            self._profiles, self._profile_error = all_profiles(), ""
        except ValueError as exc:  # broken user profile file: keep working with built-ins
            self._profiles, self._profile_error = builtin_profiles(), str(exc)
        self.data = QComboBox()
        self.data.setToolTip("Nuclear data profile used for library names (also for export)")
        for name, p in self._profiles.items():
            self.data.addItem(name, name)
            self.data.setItemData(self.data.count() - 1, p.description,
                                  Qt.ItemDataRole.ToolTipRole)
        self.text = QPlainTextEdit(readOnly=True)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.issues = QListWidget()
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.text)
        split.addWidget(self.issues)
        split.setSizes([400, 80])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        top = QHBoxLayout()
        top.addWidget(self.code, 2)
        top.addWidget(self.data, 1)
        lay.addLayout(top)
        lay.addWidget(split)
        self._timer = QTimer(self, singleShot=True, interval=150)
        self._timer.timeout.connect(self.refresh)
        doc.changed.connect(self._timer.start)
        self.code.currentIndexChanged.connect(self.refresh)
        self.data.currentIndexChanged.connect(self.refresh)
        self.refresh()

    @property
    def profile(self) -> DataProfile:
        return self._profiles[self.data.currentData()]

    def refresh(self) -> None:
        if not self.isVisible() and self.text.toPlainText():
            return
        if self.code.currentData() == "stl":
            self.text.setPlainText("Binary STL meshes are generated when you export.")
            self.issues.clear()
            self.issues.addItem("Select File → Export → STL to generate meshes.")
            return
        result = EXPORTERS[self.code.currentData()].export(self.doc.model, self.profile)
        bar = self.text.verticalScrollBar().value()
        self.text.setPlainText("\n\n".join(
            (f"# ---- {name}\n" if len(result.files) > 1 else "")
            + (text if isinstance(text, str) else f"Binary file ({len(text)} bytes)")
            for name, text in result.files.items()))
        self.text.verticalScrollBar().setValue(bar)
        self.issues.clear()
        if self._profile_error:
            self.issues.addItem(QListWidgetItem(f"error: {self._profile_error}"))
        for issue in result.issues:
            item = QListWidgetItem(str(issue))
            item.setForeground(QColor("#e05050" if issue.severity == "error" else "#d0a020"))
            self.issues.addItem(item)
        if not result.issues:
            self.issues.addItem("No issues")

    def showEvent(self, event) -> None:
        self.refresh()
