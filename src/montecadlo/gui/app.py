"""GUI entry point."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from .main_window import MainWindow


def run(path: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("MonteCADlo")
    app.setOrganizationName("MonteCADlo")
    window = MainWindow()
    if path:
        window.open_path(Path(path))
    window.show()
    return app.exec()
